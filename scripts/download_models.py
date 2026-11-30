#!/usr/bin/env python3
"""Download the JyutVoice model files from Hugging Face into ./onnx_models and ./pretrained_models (where infer.py and docker/docker-compose.yml look for them).

    python scripts/download_models.py                       # the model (about 430 MB)
    python scripts/download_models.py --onnx-decoder        # also the ONNX flow decoder and vocoder (about 370 MB more), for `--backend onnx`
    python scripts/download_models.py --revision <commit>   # a pinned revision
    python scripts/download_models.py --dest /data/jyutvoice

The files are the ones listed in the model card (https://huggingface.co/hon9kon9ize/JyutVoice); the sha256 of each is checked against `SHA256SUMS` in the repository.
The weights trained for JyutVoice are for research use only (for other purposes contact joseph.cheng@hon9kon9ize.com);
the CosyVoice2 parts are Apache-2.0. Read the model card before use.
"""
import argparse
import hashlib
import os
import sys

REPO_ID = "hon9kon9ize/JyutVoice"
FILES = [
    "onnx_models/manifest.json",
    "onnx_models/text_encoder.onnx",
    "onnx_models/flow_duration_sampler.onnx",
    "onnx_models/prosody_sampler.onnx",
    "pretrained_models/flow_decoder.safetensors",
    "pretrained_models/hift.safetensors",
    "pretrained_models/campplus.onnx",
]
ONNX_DECODER_FILES = [  # what scripts/export_onnx.py writes: the flow decoder and the vocoder as graphs
    "pretrained_models/flow_decoder_estimator.onnx",
    "pretrained_models/flow_spk_affine.onnx",
    "pretrained_models/hift.onnx",
]


def files_to_fetch(onnx_decoder: bool = False) -> list:
    return FILES + ONNX_DECODER_FILES if onnx_decoder else list(FILES)


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dest", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."), help="directory that gets onnx_models/ and pretrained_models/ (default: the repository root)")
    ap.add_argument("--repo-id", default=REPO_ID)
    ap.add_argument("--revision", default=None, help="a branch, tag or commit of the model repository (default: main)")
    ap.add_argument("--onnx-decoder", action="store_true", help="also fetch the ONNX flow decoder and vocoder (for `infer.py --backend onnx` / DECODER_BACKEND=onnx)")
    ap.add_argument("--token", default=None, help="Hugging Face token (only needed while the repository is private)")
    args = ap.parse_args()
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        print("huggingface_hub is not installed: pip install huggingface_hub", file=sys.stderr)
        return 1
    dest = os.path.abspath(args.dest)
    sums_path = hf_hub_download(args.repo_id, "SHA256SUMS", revision=args.revision, token=args.token)
    sums = {}
    with open(sums_path) as f:
        for line in f:
            if line.strip():
                digest, name = line.split(None, 1)
                sums[name.strip().lstrip("*")] = digest
    for name in files_to_fetch(args.onnx_decoder):
        path = hf_hub_download(args.repo_id, name, revision=args.revision, token=args.token, local_dir=dest)
        got = sha256(path)
        want = sums.get(name)
        if want is None:
            print(f"{name}: no checksum listed in SHA256SUMS", file=sys.stderr)
            return 1
        if got != want:
            print(f"{name}: sha256 mismatch (got {got}, expected {want}); delete the file and retry", file=sys.stderr)
            return 1
        print(f"ok  {name}")
    print(f"Model files are in {dest}/onnx_models and {dest}/pretrained_models")
    return 0


if __name__ == "__main__":
    sys.exit(main())
