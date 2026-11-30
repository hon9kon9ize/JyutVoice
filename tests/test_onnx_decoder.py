"""The flow decoder and the HiFT vocoder in ONNX Runtime (scripts/export_onnx.py, jyutvoice/utils/onnx_backend.py) against the same modules in PyTorch.

Small randomly initialised models of the real classes are exported on the fly, so no model files are needed. Exporting needs the `onnx` package."""
import importlib.util
import os
import sys

import numpy as np
import pytest
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")
pytest.importorskip("diffusers")
pytest.importorskip("conformer")
from omegaconf import DictConfig
from safetensors.torch import save_file

from jyutvoice.flow.decoder import CausalConditionalDecoder
from jyutvoice.flow.flow_matching import CausalConditionalCFM
from jyutvoice.hifigan.f0_predictor import ConvRNNF0Predictor
from jyutvoice.hifigan.generator import HiFTGenerator
from jyutvoice.utils import onnx_export
from jyutvoice.utils.onnx_backend import ONNX_FILES, OnnxHiFT, load_onnx_backend

SPK_DIM = 192
CFM_PARAMS = {"sigma_min": 1e-6, "solver": "euler", "t_scheduler": "cosine", "training_cfg_rate": 0.2, "inference_cfg_rate": 0.7, "reg_loss_type": "l1"}


def tiny_estimator() -> CausalConditionalDecoder:
    return CausalConditionalDecoder(in_channels=320, out_channels=80, channels=[32], dropout=0.0, attention_head_dim=16, n_blocks=1, num_mid_blocks=1, num_heads=2,
                                    act_fn="gelu", static_chunk_size=50, num_decoding_left_chunks=-1)  # fmt: skip


def tiny_decoder() -> CausalConditionalCFM:
    return CausalConditionalCFM(in_channels=240, n_spks=1, spk_emb_dim=80, cfm_params=DictConfig(CFM_PARAMS), estimator=tiny_estimator())


def tiny_hift() -> HiFTGenerator:
    return HiFTGenerator(
        in_channels=80, base_channels=32, nb_harmonics=8, sampling_rate=24000, nsf_alpha=0.1, nsf_sigma=0.003, nsf_voiced_threshold=10, upsample_rates=[8, 5, 3],
        upsample_kernel_sizes=[16, 11, 7], istft_params={"n_fft": 16, "hop_len": 4}, resblock_kernel_sizes=[3], resblock_dilation_sizes=[[1, 3]],
        source_resblock_kernel_sizes=[3, 3, 3], source_resblock_dilation_sizes=[[1, 3], [1, 3], [1, 3]], f0_predictor=ConvRNNF0Predictor(1, 80, 16),
    )  # fmt: skip


def seeded(build, seed: int):
    torch.manual_seed(seed)
    model = build().eval()
    with torch.no_grad():
        for p in model.parameters():  # the vocoder's own initialisation is almost zero: random weights make every part of the graph count
            p.add_(0.05 * torch.randn_like(p))
    return model


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    """A pretrained-models directory holding the tiny models' safetensors and their ONNX graphs, plus the PyTorch modules they came from."""
    directory = str(tmp_path_factory.mktemp("pretrained_models"))
    decoder = seeded(tiny_decoder, 1)
    affine = seeded(lambda: torch.nn.Linear(SPK_DIM, 80), 2)
    hift = seeded(tiny_hift, 3)
    hift.f0_predictor.classifier.bias.data.fill_(150.0)  # a voiced F0 in Hz, so that the harmonic source (not only noise) is exercised
    onnx_export.export_estimator(decoder.estimator, os.path.join(directory, ONNX_FILES["estimator"]))
    onnx_export.export_speaker_layer(affine, os.path.join(directory, ONNX_FILES["speaker"]))
    onnx_export.export_hift(hift, os.path.join(directory, ONNX_FILES["hift"]))
    return directory, decoder, affine, hift


@pytest.fixture(scope="module")
def backend(exported):
    return load_onnx_backend(exported[0], CFM_PARAMS)


def run_decoder(decoder, mu, spks, n_timesteps):
    mel, _ = decoder(mu=mu, mask=torch.ones(1, 1, mu.shape[-1]), spks=spks, cond=torch.zeros_like(mu), n_timesteps=n_timesteps, temperature=1.0, streaming=False)
    return mel


# ---- STFT / inverse STFT as convolutions -------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("samples", [480, 961, 4800])
def test_convolution_stft_equals_torch_stft(samples):
    x = torch.randn(2, samples, generator=torch.Generator().manual_seed(samples))
    window = tiny_hift().stft_window
    ref = torch.view_as_real(torch.stft(x, 16, 4, 16, window=window, return_complex=True))
    real, imag = onnx_export.ConvSTFT(16, 4, window).stft(x)
    assert torch.allclose(real, ref[..., 0], atol=1e-5) and torch.allclose(imag, ref[..., 1], atol=1e-5)


@pytest.mark.parametrize("frames", [3, 121, 1201])
def test_convolution_istft_equals_torch_istft(frames):
    g = torch.Generator().manual_seed(frames)
    magnitude, phase = torch.rand(2, 9, frames, generator=g) * 3, torch.rand(2, 9, frames, generator=g) * 6 - 3
    hift = tiny_hift()
    ref = hift._istft(magnitude, phase)
    out = onnx_export.ConvSTFT(16, 4, hift.stft_window).istft(magnitude, phase)
    assert out.shape == ref.shape
    assert torch.allclose(out, ref, atol=1e-5)


def test_convolution_istft_clips_the_magnitude_like_the_vocoder():
    magnitude, phase = torch.full((1, 9, 20), 1000.0), torch.rand(1, 9, 20, generator=torch.Generator().manual_seed(0)) * 6 - 3
    hift = tiny_hift()
    ref = hift._istft(magnitude, phase)
    assert float(ref.abs().max()) > 1  # a spectrum that does not cancel out
    assert torch.allclose(onnx_export.ConvSTFT(16, 4, hift.stft_window).istft(magnitude, phase), ref, atol=1e-3)


# ---- the source noise ---------------------------------------------------------------------------------------------------------------------------------------


def test_given_source_noise_reproduces_the_seeded_draw():
    """The vocoder draws a phase per harmonic and noise per sample; handing the same draws in must give the same source."""
    source = tiny_hift().m_source.eval()
    f0 = torch.full((1, 960, 1), 150.0)
    torch.manual_seed(7)
    drawn, _, _ = source(f0)
    torch.manual_seed(7)
    phase, noise = onnx_export.source_noise(960, 9)
    given, _, _ = source(f0, phase=phase, noise=noise)
    assert torch.equal(given, drawn)


def test_source_noise_keeps_the_fundamental_in_phase():
    phase, noise = onnx_export.source_noise(480, 9)
    assert phase.shape == (1, 9) and noise.shape == (1, 480, 9) and phase[0, 0] == 0


# ---- ONNX Runtime against PyTorch --------------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("frames", [3, 37, 300])
def test_decoder_matches_pytorch_at_lengths_other_than_the_traced_one(exported, backend, frames):
    _, decoder, _, _ = exported
    g = torch.Generator().manual_seed(frames)
    mu, spks = torch.randn(1, 80, frames, generator=g), torch.randn(1, 80, generator=g)
    ref = run_decoder(decoder, mu, spks, 4)
    out = run_decoder(backend[0], mu, spks, 4)
    assert out.shape == ref.shape and torch.allclose(out, ref, atol=1e-4)


def test_decoder_takes_the_number_of_steps_at_run_time(exported, backend):
    _, decoder, _, _ = exported
    g = torch.Generator().manual_seed(0)
    mu, spks = torch.randn(1, 80, 50, generator=g), torch.randn(1, 80, generator=g)
    assert not torch.allclose(run_decoder(backend[0], mu, spks, 2), run_decoder(backend[0], mu, spks, 6), atol=1e-3)
    assert torch.allclose(run_decoder(backend[0], mu, spks, 6), run_decoder(decoder, mu, spks, 6), atol=1e-4)


def test_speaker_layer_matches_pytorch(exported, backend):
    _, _, affine, _ = exported
    x = torch.nn.functional.normalize(torch.randn(1, SPK_DIM, generator=torch.Generator().manual_seed(5)), dim=1)
    with torch.no_grad():
        assert torch.allclose(backend[1](x), affine(x), atol=1e-6)


@pytest.mark.parametrize("frames", [1, 20, 173])
def test_vocoder_matches_pytorch_for_the_same_seed(exported, backend, frames):
    _, _, _, hift = exported
    mel = torch.randn(1, 80, frames, generator=torch.Generator().manual_seed(frames))
    torch.manual_seed(11)
    ref, _ = hift.inference(mel)
    torch.manual_seed(11)
    out, _ = backend[2].inference(mel)
    assert out.shape == ref.shape == (1, frames * 480)
    assert float(ref.abs().max()) > 0.01  # not a silent comparison
    assert torch.allclose(out, ref, atol=2e-3)


def test_vocoder_seed_changes_the_noise(backend):
    mel = torch.randn(1, 80, 20, generator=torch.Generator().manual_seed(1))
    torch.manual_seed(1)
    a, _ = backend[2].inference(mel)
    torch.manual_seed(2)
    b, _ = backend[2].inference(mel)
    assert not torch.allclose(a, b, atol=1e-4)


def test_vocoder_clamps_at_the_limit_the_caller_sets(exported):
    """The API raises `audio_limit` to level the audio from its true peak: the graph itself must not clamp."""
    hift = load_onnx_backend(exported[0], CFM_PARAMS)[2]
    mel = torch.randn(1, 80, 20, generator=torch.Generator().manual_seed(2))
    hift.audio_limit = 100.0
    torch.manual_seed(0)
    free, _ = hift.inference(mel)
    peak = float(free.abs().max())
    hift.audio_limit = peak / 2
    torch.manual_seed(0)
    clamped, _ = hift.inference(mel)
    assert float(clamped.abs().max()) == pytest.approx(peak / 2)


def test_vocoder_clamps_to_the_models_limit_by_default(exported, backend):
    assert backend[2].audio_limit == pytest.approx(0.99)


def test_the_models_own_limit_is_kept_beside_the_graph_not_in_it(tmp_path):
    hift = seeded(tiny_hift, 3)
    hift.audio_limit = 0.001  # far below what these weights produce
    path = str(tmp_path / "hift.onnx")
    onnx_export.export_hift(hift, path)
    loaded = OnnxHiFT(path)
    assert loaded.audio_limit == 0.001
    mel = torch.randn(1, 80, 20, generator=torch.Generator().manual_seed(2))
    assert float(loaded.inference(mel)[0].abs().max()) == pytest.approx(0.001)
    loaded.audio_limit = 100.0
    assert float(loaded.inference(mel)[0].abs().max()) > 0.002


def test_export_leaves_the_pytorch_model_unchanged(tmp_path):
    hift = seeded(tiny_hift, 4)
    before = {k: v.clone() for k, v in hift.state_dict().items()}
    mel = torch.randn(1, 80, 12, generator=torch.Generator().manual_seed(4))
    torch.manual_seed(4)
    wav_before, _ = hift.inference(mel)
    onnx_export.export_hift(hift, str(tmp_path / "hift.onnx"))
    torch.manual_seed(4)
    assert torch.equal(hift.inference(mel)[0], wav_before)  # it still runs, with the same weights
    assert hift.state_dict().keys() == before.keys()
    assert all(torch.equal(hift.state_dict()[k], v) for k, v in before.items())
    assert hift.audio_limit == pytest.approx(0.99)
    assert "_istft" not in vars(hift)


# ---- loading --------------------------------------------------------------------------------------------------------------------------------------------------


def test_missing_graph_says_how_to_get_it(tmp_path):
    with pytest.raises(FileNotFoundError, match=r"flow_decoder_estimator\.onnx.*scripts/export_onnx\.py.*download_models\.py --onnx-decoder"):
        load_onnx_backend(str(tmp_path), CFM_PARAMS)


def test_onnx_backend_refuses_streaming(backend):
    mu = torch.zeros(1, 80, 20)
    with pytest.raises(ValueError, match="streaming"):
        backend[0](mu=mu, mask=torch.ones(1, 1, 20), spks=torch.zeros(1, 80), cond=torch.zeros_like(mu), n_timesteps=2, streaming=True)


def test_threads_reach_every_session(exported):
    decoder, affine, hift = load_onnx_backend(exported[0], CFM_PARAMS, threads=3)
    for part in (decoder.estimator, affine, hift):
        assert part.session.get_session_options().intra_op_num_threads == 3


# ---- the command line ---------------------------------------------------------------------------------------------------------------------------------------


def load_script():
    spec = importlib.util.spec_from_file_location("export_onnx_script", os.path.join(ROOT, "scripts", "export_onnx.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def tiny_pretrained(directory):
    """flow_decoder.safetensors and hift.safetensors of the tiny models, and the yaml that builds them."""
    decoder, affine, hift = seeded(tiny_decoder, 1), seeded(lambda: torch.nn.Linear(SPK_DIM, 80), 2), seeded(tiny_hift, 3)
    state = {f"decoder.{k}": v for k, v in decoder.state_dict().items()}
    state.update({f"spk_embed_affine_layer.{k}": v for k, v in affine.state_dict().items()})
    save_file({k: v.contiguous().clone() for k, v in state.items()}, os.path.join(directory, "flow_decoder.safetensors"))
    save_file({k: v.contiguous().clone() for k, v in hift.state_dict().items()}, os.path.join(directory, "hift.safetensors"))
    return {"decoder": decoder, "hift": hift, "spk_embed_dim": SPK_DIM, "n_feats": 80}


def test_script_exports_the_three_graphs_and_checks_them(tmp_path, capsys):
    script = load_script()
    configs = tiny_pretrained(str(tmp_path))
    assert script.export_all(configs, str(tmp_path), str(tmp_path / "out"), CFM_PARAMS) is True
    for name in ONNX_FILES.values():
        assert (tmp_path / "out" / name).stat().st_size > 0
    printed = capsys.readouterr().out
    assert "flow decoder" in printed and "speaker layer" in printed and "vocoder" in printed and "FAIL" not in printed


@pytest.mark.parametrize("graph", ["flow decoder", "speaker layer", "vocoder"])
def test_script_reports_a_graph_that_differs(tmp_path, capsys, graph):
    script = load_script()
    configs = tiny_pretrained(str(tmp_path))
    assert script.export_all(configs, str(tmp_path), str(tmp_path / "out"), CFM_PARAMS, tolerances={graph: -1.0}) is False
    assert "FAIL" in capsys.readouterr().out


# ---- choosing the backend: infer.py and the API ------------------------------------------------------------------------------------------------------------

REAL_CONFIG = os.path.join(ROOT, "configs", "onnx_infer.yaml")
CPU = torch.device("cpu")


def test_the_onnx_backend_loads_with_the_shipped_sampler_settings(exported):
    from jyutvoice.utils.onnx_infer import load_decoder_and_vocoder

    decoder, affine, hift = load_decoder_and_vocoder(REAL_CONFIG, "onnx", exported[0], CPU, threads=2)
    assert type(decoder.estimator).__name__ == "OnnxEstimator" and type(hift).__name__ == "OnnxHiFT" and type(affine).__name__ == "OnnxSpeakerLayer"
    assert decoder.t_scheduler == "cosine" and decoder.inference_cfg_rate == 0.7
    assert decoder.estimator.session.get_session_options().intra_op_num_threads == 2
    g = torch.Generator().manual_seed(1)
    mu, spks = torch.randn(1, 80, 21, generator=g), torch.randn(1, 80, generator=g)
    assert torch.allclose(run_decoder(decoder, mu, spks, 3), run_decoder(exported[1], mu, spks, 3), atol=1e-4)


def test_the_onnx_backend_does_not_build_the_pytorch_networks(exported, monkeypatch):
    import jyutvoice.flow.decoder as flow_decoder
    import jyutvoice.hifigan.generator as generator
    from jyutvoice.utils.onnx_infer import load_decoder_and_vocoder

    def refuse(*args, **kwargs):
        raise AssertionError("a PyTorch network was built")

    monkeypatch.setattr(flow_decoder.CausalConditionalDecoder, "__init__", refuse)
    monkeypatch.setattr(generator.HiFTGenerator, "__init__", refuse)
    load_decoder_and_vocoder(REAL_CONFIG, "onnx", exported[0], CPU)


def test_the_torch_backend_loads_the_weights(tmp_path):
    from jyutvoice.utils.onnx_infer import load_decoder_and_vocoder

    configs = tiny_pretrained(str(tmp_path))
    config = tmp_path / "tiny.yaml"
    config.write_text(TINY_YAML)
    decoder, affine, hift = load_decoder_and_vocoder(str(config), "torch", str(tmp_path), CPU)
    for loaded, saved in ((decoder, configs["decoder"]), (hift, configs["hift"])):
        assert all(torch.equal(loaded.state_dict()[k], v) for k, v in saved.state_dict().items())
    assert not hift.training and affine.out_features == 80


def test_explicit_weight_files_replace_the_ones_in_the_directory(tmp_path):
    from jyutvoice.utils.onnx_infer import load_decoder_and_vocoder

    tiny_pretrained(str(tmp_path))
    config = tmp_path / "tiny.yaml"
    config.write_text(TINY_YAML)
    os.rename(tmp_path / "flow_decoder.safetensors", tmp_path / "d.safetensors")
    os.rename(tmp_path / "hift.safetensors", tmp_path / "v.safetensors")
    load_decoder_and_vocoder(str(config), "torch", str(tmp_path), CPU, flow_decoder_path=str(tmp_path / "d.safetensors"), hift_path=str(tmp_path / "v.safetensors"))


@pytest.mark.parametrize("backend_name, device, message", [("onnx", "cuda", "CPU"), ("tensorrt", "cpu", "torch or onnx")])
def test_backends_that_cannot_run_are_refused(exported, backend_name, device, message):
    from jyutvoice.utils.onnx_infer import load_decoder_and_vocoder

    with pytest.raises(ValueError, match=message):
        load_decoder_and_vocoder(REAL_CONFIG, backend_name, exported[0], torch.device(device))


def test_the_download_script_fetches_the_decoder_graphs_only_when_asked():
    spec = importlib.util.spec_from_file_location("download_models_script", os.path.join(ROOT, "scripts", "download_models.py"))
    download = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(download)
    graphs = {f"pretrained_models/{name}" for name in ONNX_FILES.values()}
    assert not graphs & set(download.files_to_fetch(onnx_decoder=False))
    assert graphs | set(download.files_to_fetch(onnx_decoder=False)) == set(download.files_to_fetch(onnx_decoder=True))
    assert "pretrained_models/campplus.onnx" in download.files_to_fetch(onnx_decoder=False)


TINY_YAML = """
spk_embed_dim: 192
n_feats: 80
cfm_params: !new:omegaconf.DictConfig
  content: {sigma_min: 1.0e-06, solver: euler, t_scheduler: cosine, training_cfg_rate: 0.2, inference_cfg_rate: 0.7, reg_loss_type: l1}
decoder: !new:jyutvoice.flow.flow_matching.CausalConditionalCFM
  in_channels: 240
  n_spks: 1
  spk_emb_dim: 80
  cfm_params: !ref <cfm_params>
  estimator: !new:jyutvoice.flow.decoder.CausalConditionalDecoder
    in_channels: 320
    out_channels: 80
    channels: [32]
    dropout: 0.0
    attention_head_dim: 16
    n_blocks: 1
    num_mid_blocks: 1
    num_heads: 2
    act_fn: gelu
    static_chunk_size: 50
    num_decoding_left_chunks: -1
hift: !new:jyutvoice.hifigan.generator.HiFTGenerator
  in_channels: 80
  base_channels: 32
  nb_harmonics: 8
  sampling_rate: 24000
  nsf_alpha: 0.1
  nsf_sigma: 0.003
  nsf_voiced_threshold: 10
  upsample_rates: [8, 5, 3]
  upsample_kernel_sizes: [16, 11, 7]
  istft_params: {n_fft: 16, hop_len: 4}
  resblock_kernel_sizes: [3]
  resblock_dilation_sizes: [[1, 3]]
  source_resblock_kernel_sizes: [3, 3, 3]
  source_resblock_dilation_sizes: [[1, 3], [1, 3], [1, 3]]
  f0_predictor: !new:jyutvoice.hifigan.f0_predictor.ConvRNNF0Predictor
    num_class: 1
    in_channels: 80
    cond_channels: 16
"""
