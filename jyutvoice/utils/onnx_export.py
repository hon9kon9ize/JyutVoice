"""Export of the CosyVoice2 flow decoder and the HiFT vocoder to ONNX (command line: scripts/export_onnx.py); jyutvoice/utils/onnx_backend.py runs the graphs.
Needs the `onnx` package. The PyTorch modules passed in are not changed."""
import copy
import math

import torch
import torch.nn.functional as F

from jyutvoice.utils.onnx_backend import ESTIMATOR_INPUTS, source_noise

OPSET = 17
_TRACE_FRAMES = 64  # length of the example inputs; the graphs take any length
_NO_LIMIT = 1e9  # the vocoder's clamp is left to the caller (OnnxHiFT)


class ConvSTFT(torch.nn.Module):
    """`torch.stft` and `torch.istft` (centred, one window of n_fft) written as convolutions: ONNX has no inverse STFT."""

    def __init__(self, n_fft: int, hop: int, window: torch.Tensor):
        super().__init__()
        window = window.detach().double().cpu()
        bins = n_fft // 2 + 1
        angle = 2 * math.pi * torch.arange(bins, dtype=torch.float64)[:, None] * torch.arange(n_fft, dtype=torch.float64)[None] / n_fft
        weight = torch.full((bins, 1), 2.0 / n_fft, dtype=torch.float64)
        weight[0] = weight[-1] = 1.0 / n_fft  # the DC and Nyquist bins appear once in the spectrum, the others twice
        self.register_buffer("analysis", (torch.cat([angle.cos(), -angle.sin()]) * window).float()[:, None])
        self.register_buffer("synthesis", (torch.cat([weight * angle.cos(), -weight * angle.sin()]) * window).float()[:, None])
        self.register_buffer("window_power", (window**2).float()[None, None])
        self.hop, self.bins, self.half = hop, bins, n_fft // 2

    def stft(self, x: torch.Tensor):
        """(B, samples) -> real and imaginary part, each (B, bins, frames)."""
        x = F.pad(x[:, None], (self.half, self.half), mode="reflect")
        spec = F.conv1d(x, self.analysis, stride=self.hop)
        return spec[:, : self.bins], spec[:, self.bins :]

    def istft(self, magnitude: torch.Tensor, phase: torch.Tensor) -> torch.Tensor:
        """The vocoder's `_istft`: (B, bins, frames) magnitude (clipped at 100) and phase -> (B, hop * (frames - 1))."""
        magnitude = torch.clip(magnitude, max=1e2)
        spec = torch.cat([magnitude * torch.cos(phase), magnitude * torch.sin(phase)], dim=1)
        wave = F.conv_transpose1d(spec, self.synthesis, stride=self.hop)
        power = F.conv_transpose1d(torch.ones_like(spec[:, :1]), self.window_power, stride=self.hop)
        return wave[:, 0, self.half : -self.half] / power[:, 0, self.half : -self.half]


def _plain_copy(module: torch.nn.Module) -> torch.nn.Module:
    """A copy on the CPU in eval mode. Weight normalisation stays in place (removing it from a copy also removes it from the original: they share the class); the exporter
    folds it into constant weights."""
    return copy.deepcopy(module).cpu().eval()


class _VocoderGraph(torch.nn.Module):
    """`HiFTGenerator.inference` with the source noise as inputs and the inverse STFT as convolutions."""

    def __init__(self, hift: torch.nn.Module):
        super().__init__()
        self.hift = _plain_copy(hift)
        self.stft = ConvSTFT(self.hift.istft_params["n_fft"], self.hift.istft_params["hop_len"], self.hift.stft_window)
        self.hift._stft = self.stft.stft
        self.hift._istft = self.stft.istft
        self.hift.audio_limit = _NO_LIMIT

    def forward(self, mel, phase, noise):
        hift = self.hift
        f0 = hift.f0_predictor(mel)
        source = hift.f0_upsamp(f0[:, None]).transpose(1, 2)
        source, _, _ = hift.m_source(source, phase=phase, noise=noise)
        return hift.decode(x=mel, s=source.transpose(1, 2))


def _export(module, inputs, path, input_names, output_name, dynamic_axes) -> None:
    with torch.no_grad():
        torch.onnx.export(
            module, inputs, path, input_names=list(input_names), output_names=[output_name], dynamic_axes=dynamic_axes, opset_version=OPSET, do_constant_folding=True, dynamo=False
        )


def export_estimator(estimator: torch.nn.Module, path: str) -> None:
    """The flow decoder's estimator, for a batch of 2 and any length. The graph leaves the attention mask out (one unpadded utterance: the mask is all ones)."""
    graph = _plain_copy(estimator)
    graph.unpadded_attention = True
    g = torch.Generator().manual_seed(0)
    n = lambda *shape: torch.randn(*shape, generator=g)  # noqa: E731
    T = _TRACE_FRAMES
    inputs = (n(2, 80, T), torch.ones(2, 1, T), n(2, 80, T), torch.rand(2, generator=g), n(2, 80), n(2, 80, T))
    axes = {name: {2: "frames"} for name in ("x", "mask", "mu", "cond", "estimator_out")}
    _export(graph, inputs, path, ESTIMATOR_INPUTS, "estimator_out", axes)


def export_speaker_layer(layer: torch.nn.Module, path: str) -> None:
    """The linear layer from the x-vector to the flow decoder's speaker conditioning."""
    graph = _plain_copy(layer)
    _export(graph, (torch.zeros(1, graph.in_features),), path, ["spk_embed"], "spks", {})


def export_hift(hift: torch.nn.Module, path: str) -> None:
    """The vocoder: mel (1, 80, frames), start phases (1, harmonics) and noise (1, samples, harmonics) -> waveform (1, samples), not clamped. The samples per mel frame and
    the model's clamp are written into the graph's metadata."""
    import onnx

    graph = _VocoderGraph(hift)
    mel = torch.randn(1, graph.hift.conv_pre.in_channels, _TRACE_FRAMES, generator=torch.Generator().manual_seed(0))
    per_frame = int(graph.hift.f0_upsamp.scale_factor)
    harmonics = graph.hift.nb_harmonics + 1
    with torch.random.fork_rng(devices=[]):
        phase, noise = source_noise(_TRACE_FRAMES * per_frame, harmonics)
    _export(graph, (mel, phase, noise), path, ["mel", "phase", "noise"], "wav", {"mel": {2: "frames"}, "noise": {1: "samples"}, "wav": {1: "samples"}})
    model = onnx.load(path)
    onnx.helper.set_model_props(model, {"samples_per_frame": str(per_frame), "audio_limit": repr(float(hift.audio_limit))})
    onnx.save(model, path)
