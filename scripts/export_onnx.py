#!/usr/bin/env python3
"""Export the CosyVoice2 flow decoder and the HiFT vocoder to ONNX, so that every network of JyutVoice runs in ONNX Runtime (`infer.py --backend onnx`, or
`DECODER_BACKEND=onnx` for the API). The acoustic model (onnx_models/) and the speaker model (campplus.onnx) are published as ONNX already.

    pip install onnx                              # only the export needs it
    python scripts/download_models.py             # pretrained_models/flow_decoder.safetensors and hift.safetensors
    python scripts/export_onnx.py                 # writes the three graphs next to them

Written to --output_dir (default: --pretrained_dir):

    flow_decoder_estimator.onnx   the flow decoder's estimator (the Euler loop and classifier-free guidance stay in Python); batch 2, any length
    flow_spk_affine.onnx          x-vector -> the decoder's speaker conditioning
    hift.onnx                     the vocoder; its source noise is an input, so a seed gives the same noise as in PyTorch

Each graph is then run in ONNX Runtime and compared with PyTorch at lengths other than the one it was traced on; the script fails when a difference is above its limit.
The graphs hold CosyVoice2 weights and keep their licence (Apache-2.0).
"""
import argparse
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch  # noqa: E402  (before onnxruntime, see infer.py)
from hyperpyyaml import load_hyperpyyaml  # noqa: E402

from jyutvoice.utils import onnx_export  # noqa: E402
from jyutvoice.utils.onnx_backend import ONNX_FILES, load_onnx_backend  # noqa: E402
from jyutvoice.utils.onnx_infer import load_flow_decoder, load_hift, weights_path  # noqa: E402

CHECK_FRAMES = (37, 300, 1000)  # mel frames (50 per second) of the check inputs
CHECK_STEPS = 10
# Largest accepted difference to PyTorch: mel values, conditioning values, and waveform samples (full scale 1.0). The vocoder's harmonic source adds up its phase over time and
# the two runtimes round it differently, so its difference grows with the length (measured up to 9e-3 at 1000 frames; a broken graph differs by the size of the signal).
TOLERANCES = {"flow decoder": 1e-3, "speaker layer": 1e-5, "vocoder": 3e-2}


def _report(name: str, size: str, reference: torch.Tensor, output: torch.Tensor, limits: dict) -> bool:
    if reference.shape != output.shape:
        print(f"  {name}, {size}: shape {tuple(output.shape)}, PyTorch gives {tuple(reference.shape)}  FAIL")
        return False
    difference = float((reference - output).abs().max())
    ok = difference <= limits[name]
    print(f"  {name}, {size}: largest difference {difference:.2e} (limit {limits[name]:.0e})  {'ok' if ok else 'FAIL'}")
    return ok


def export_all(configs: dict, pretrained_dir: str, output_dir: str, cfm_params, tolerances: dict = None) -> bool:
    """Write the three graphs from the weights in `pretrained_dir` and compare them with PyTorch. `configs` is configs/onnx_infer.yaml, loaded. True when all agree."""
    limits = {**TOLERANCES, **(tolerances or {})}
    decoder, affine = load_flow_decoder(configs, weights_path(pretrained_dir, "flow_decoder"), "cpu")
    hift = load_hift(configs["hift"].eval(), weights_path(pretrained_dir, "hift"))
    os.makedirs(output_dir, exist_ok=True)
    paths = {name: os.path.join(output_dir, filename) for name, filename in ONNX_FILES.items()}
    print(f"exporting to {output_dir}")
    onnx_export.export_estimator(decoder.estimator, paths["estimator"])
    onnx_export.export_speaker_layer(affine, paths["speaker"])
    onnx_export.export_hift(hift, paths["hift"])

    print("checking against PyTorch")
    onnx_decoder, onnx_affine, onnx_hift = load_onnx_backend(output_dir, cfm_params)
    g = torch.Generator().manual_seed(0)
    spk = torch.nn.functional.normalize(torch.randn(1, affine.in_features, generator=g), dim=1)
    with torch.no_grad():
        spks = affine(spk)
    ok = _report("speaker layer", "one vector", spks, onnx_affine(spk), limits)
    for frames in CHECK_FRAMES:
        mu = torch.randn(1, configs.get("n_feats", 80), frames, generator=g)
        call = dict(mu=mu, mask=torch.ones(1, 1, frames), spks=spks, cond=torch.zeros_like(mu), n_timesteps=CHECK_STEPS, temperature=1.0, streaming=False)
        mel, _ = decoder(**call)
        ok &= _report("flow decoder", f"{frames} frames", mel, onnx_decoder(**call)[0], limits)
        torch.manual_seed(frames)
        wav, _ = hift.inference(mel)
        torch.manual_seed(frames)
        ok &= _report("vocoder", f"{frames} frames", wav, onnx_hift.inference(mel)[0], limits)
    return ok


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=os.path.join(ROOT, "configs", "onnx_infer.yaml"), help="the decoder / vocoder configuration")
    ap.add_argument("--pretrained_dir", default=os.path.join(ROOT, "pretrained_models"), help="directory with flow_decoder and hift weights (.safetensors or .pt)")
    ap.add_argument("--output_dir", default=None, help="where the graphs go (default: --pretrained_dir)")
    args = ap.parse_args()
    with open(args.config) as f:
        configs = load_hyperpyyaml(f)
    if not export_all(configs, args.pretrained_dir, args.output_dir or args.pretrained_dir, configs["cfm_params"]):
        print("export finished, but a graph differs from PyTorch by more than its limit (see above)", file=sys.stderr)
        return 1
    print("done: run with `python infer.py --backend onnx ...` or DECODER_BACKEND=onnx")
    return 0


if __name__ == "__main__":
    sys.exit(main())
