"""The CosyVoice2 flow decoder and the HiFT vocoder in ONNX Runtime (graphs written by scripts/export_onnx.py), behind the call signatures of the PyTorch modules, so that
`onnx_infer.synthesise_wave` takes either. The decoder's Euler loop, classifier-free guidance and fixed noise stay in `CausalConditionalCFM`: only its estimator is a graph."""
import os
from typing import Tuple

import numpy as np
import torch

from jyutvoice.flow.flow_matching import CausalConditionalCFM

ONNX_FILES = {"estimator": "flow_decoder_estimator.onnx", "speaker": "flow_spk_affine.onnx", "hift": "hift.onnx"}
ESTIMATOR_INPUTS = ("x", "mask", "mu", "t", "spks", "cond")


def source_noise(samples: int, harmonics: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """What the vocoder's harmonic source draws from torch's generator for `samples` of audio: a start phase per harmonic (the fundamental starts at 0) and noise
    (1, samples, harmonics). Same order and memory layout as `SineGen2.forward`, so a seed gives the PyTorch vocoder and the ONNX one the same noise."""
    phase = torch.rand(1, harmonics)
    phase[:, 0] = 0
    return phase, torch.randn_like(torch.empty(1, harmonics, samples).transpose(1, 2))


class _OnnxModule(torch.nn.Module):
    def __init__(self, path: str, threads: int = 0):
        super().__init__()
        import onnxruntime as ort

        options = ort.SessionOptions()
        if threads > 0:
            options.intra_op_num_threads = threads
        self.session = ort.InferenceSession(path, sess_options=options, providers=["CPUExecutionProvider"])

    def run(self, **inputs: torch.Tensor) -> torch.Tensor:
        feed = {name: np.ascontiguousarray(value.detach().cpu().numpy()) for name, value in inputs.items()}
        return torch.from_numpy(self.session.run(None, feed)[0])


class OnnxEstimator(_OnnxModule):
    """The flow decoder's estimator: batch of 2 (with and without conditioning), any length, one unpadded utterance (the mask is all ones)."""

    def forward(self, x, mask, mu, t, spks, cond, streaming: bool = False):
        if streaming:
            raise ValueError("the ONNX flow decoder has no streaming mode")
        return self.run(**dict(zip(ESTIMATOR_INPUTS, (x, mask, mu, t, spks, cond)))).to(x.device)


class OnnxSpeakerLayer(_OnnxModule):
    """x-vector (1, 192) -> the flow decoder's speaker conditioning (1, 80)."""

    def forward(self, spk_embed: torch.Tensor) -> torch.Tensor:
        return self.run(spk_embed=spk_embed).to(spk_embed.device)


class OnnxHiFT(_OnnxModule):
    """The HiFT vocoder. `inference` draws the source noise from torch's generator (`torch.manual_seed`) and clamps to `audio_limit`, as the PyTorch module does."""

    def __init__(self, path: str, threads: int = 0):
        super().__init__(path, threads)
        meta = self.session.get_modelmeta().custom_metadata_map
        self.samples_per_frame = int(meta["samples_per_frame"])
        self.audio_limit = float(meta["audio_limit"])
        self.harmonics = self.session.get_inputs()[1].shape[1]

    def inference(self, speech_feat: torch.Tensor):
        phase, noise = source_noise(speech_feat.shape[-1] * self.samples_per_frame, self.harmonics)
        wav = self.run(mel=speech_feat, phase=phase, noise=noise)
        return torch.clamp(wav, -self.audio_limit, self.audio_limit).to(speech_feat.device), None


def load_onnx_backend(directory: str, cfm_params, threads: int = 0) -> Tuple[torch.nn.Module, torch.nn.Module, torch.nn.Module]:
    """(flow decoder, speaker layer, vocoder) from the graphs in `directory`; `cfm_params` are the sampler settings of configs/onnx_infer.yaml."""
    from omegaconf import DictConfig

    paths = {name: os.path.join(directory, filename) for name, filename in ONNX_FILES.items()}
    for path in paths.values():
        if not os.path.exists(path):
            raise FileNotFoundError(f"{path} not found: make it from the PyTorch weights with `python scripts/export_onnx.py`, or fetch it with `python scripts/download_models.py --onnx-decoder`")
    decoder = CausalConditionalCFM(
        in_channels=240, n_spks=1, spk_emb_dim=80, cfm_params=DictConfig(dict(cfm_params)), estimator=OnnxEstimator(paths["estimator"], threads)
    ).eval()
    return decoder, OnnxSpeakerLayer(paths["speaker"], threads), OnnxHiFT(paths["hift"], threads)
