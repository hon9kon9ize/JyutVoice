# Architecture

## The idea

CosyVoice2 makes speech in two stages: an autoregressive language model writes discrete speech tokens (25 Hz), and a flow-matching decoder plus the HiFT vocoder turn the tokens into
audio. The flow decoder first maps the tokens to 80-dimensional hidden states at 50 Hz (`decoder_h` in our code, `mu` inside the decoder), and then generates the mel spectrogram
conditioned on them.

JyutVoice replaces the language model with a small non-autoregressive model that predicts **`decoder_h` directly from text**, and reuses CosyVoice2's flow decoder and HiFT vocoder
unchanged (frozen). The decoder is run without a speech prompt, so neither the speech tokenizer nor the flow encoder is needed at inference.

## Inference pipeline

```
 text
  |  jyutvoice/text/text_processor.py    numbers, dates, money -> spoken Cantonese (WeTextProcessing fork), before segmentation
  |  pydips (coarse) + script_split       Chinese words; English phrases stay whole
  |  jyutvoice/text/cantonese, english    Jyutping + English ARPAbet phones, tones, word / syllable positions, language ids
  v
 token ids (blank token between all tokens)
  |  text_encoder.onnx           text encoder + speaker x-vector (CAM++ of the reference clip)
  |  flow_duration_sampler.onnx  flow matching over per-token log durations; noise 0.3 for phones, 1.0 for pauses; cumulative rounding; x length_scale
  |  prosody_sampler.onnx        ProsodyCFM: flow matching over the frame-level features, 10 steps, noise 0.5
  v
 CosyVoice2 CausalConditionalCFM (flow_decoder.safetensors, 10 Euler steps, classifier-free guidance 0.7)    speaker -> affine(x-vector), no clip prompt
  v
 HiFT vocoder (hift.safetensors) -> 24 kHz waveform  (50 mel frames per second), then edge trim and loudness levelling (api/audio.py)
```

The last two networks run in PyTorch (default) or, with `--backend onnx` / `DECODER_BACKEND=onnx`, in ONNX Runtime. `scripts/export_onnx.py` writes the graphs: the flow decoder's
estimator (the Euler loop, classifier-free guidance and fixed noise stay in `CausalConditionalCFM`), the speaker layer, and the vocoder, with its inverse STFT as a transposed
convolution and its source noise as an input, so a seed draws the same noise in both backends.

## Files

| path | what |
|---|---|
| `infer.py` | command-line synthesis (the whole pipeline in one file) |
| `jyutvoice/utils/onnx_synth.py` | the acoustic model: ONNX Runtime sessions, token -> frames, ProsodyCFM sampling |
| `jyutvoice/utils/onnx_infer.py` | text preparation, speaker embedding, flow decoder / vocoder loading (either backend), `synthesise_wave` |
| `jyutvoice/utils/onnx_backend.py` | the flow decoder, speaker layer and vocoder in ONNX Runtime |
| `jyutvoice/utils/onnx_export.py`, `scripts/export_onnx.py` | export of those three to ONNX, checked against PyTorch |
| `jyutvoice/flow`, `jyutvoice/hifigan`, `jyutvoice/transformer` | CosyVoice2's decoder and vocoder modules (architecture only; weights are downloaded) |
| `jyutvoice/text` | text normalisation, segmentation, Cantonese / English g2p, Jyutping input and output, SSML parsing |
| `jyutvoice/utils/edge_trim.py` | silences the decoder's noise-floor frames before the first and after the last sound |
| `api/` | FastAPI server with OpenAI's audio API: validation, chunking, preset and custom voices (speaker x-vectors), prompt cache, ffmpeg encoding, streaming |
| `configs/onnx_infer.yaml` | the decoder / vocoder configuration (hyperpyyaml) |
| `playground/` | web UI that proxies to the API |

## Model files (Hugging Face)

| file | what | size |
|---|---|---|
| `onnx_models/text_encoder.onnx` | text encoder (6.9 M parameters) | 28 MB |
| `onnx_models/flow_duration_sampler.onnx` | duration sampler (2.4 M) | 10 MB |
| `onnx_models/prosody_sampler.onnx` | ProsodyCFM (3.6 M) | 15 MB |
| `onnx_models/manifest.json` | graph names, step counts, token limit | |
| `pretrained_models/flow_decoder.safetensors` | CosyVoice2 flow decoder, unmodified | 286 MB |
| `pretrained_models/hift.safetensors` | CosyVoice2 HiFT vocoder, unmodified | 83 MB |
| `pretrained_models/campplus.onnx` | CAM++ speaker model, unmodified | 28 MB |
| `pretrained_models/flow_decoder_estimator.onnx` | optional: the flow decoder's estimator as ONNX | 286 MB |
| `pretrained_models/flow_spk_affine.onnx` | optional: the speaker layer as ONNX | 0.1 MB |
| `pretrained_models/hift.onnx` | optional: the vocoder as ONNX | 83 MB |

`load_flow_decoder` and the vocoder loader also accept `.pt` files (PyTorch dictionaries of tensors, loaded with `weights_only=True`) of the same names.

## Seeds and determinism

A request `seed` fixes the durations, the ProsodyCFM sampling and the vocoder's source noise. The flow decoder's own noise is a fixed buffer, so it does not change with the seed. On
the CPU with the same thread count the same text, clip, seed and settings give the same bytes.
