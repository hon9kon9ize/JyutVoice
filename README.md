<p align="center">
  <img src="assets/jyutvoice-mascot.png" alt="JyutVoice TTS mascot: a smiling round red character with a bauhinia flower on its head" width="320">
</p>

<!-- arXiv placeholder: when the report is out, change the badge text and wrap it in <a href="https://arxiv.org/abs/NUMBER"> -->
<p align="center">
  <img src="https://img.shields.io/badge/arXiv-technical%20report%20coming%20soon-b31b1b" alt="arXiv technical report: coming soon">
</p>

# JyutVoice

> **Research use only.** JyutVoice is a research project, and its trained model is released for research purposes only. For any other purpose, including commercial use, please contact [joseph.cheng@hon9kon9ize.com](mailto:joseph.cheng@hon9kon9ize.com).

Cantonese text-to-speech, with English words inside Cantonese sentences. JyutVoice turns text into the speech features of [CosyVoice2](https://github.com/FunAudioLLM/CosyVoice)'s
flow decoder without CosyVoice2's autoregressive language model: a small non-autoregressive model (text encoder, duration sampler, frame-level prosody sampler; 13 M parameters
in three ONNX graphs) predicts the features, and CosyVoice2's frozen flow decoder and HiFT vocoder render 24 kHz audio in the voice of a reference clip.

This repository is the **inference code** (command line, HTTP API, web playground, Docker). The weights are on Hugging Face: **[hon9kon9ize/JyutVoice](https://huggingface.co/hon9kon9ize/JyutVoice)**
(read the model card for the licence, the training data and the limits).

## Demo

https://github.com/user-attachments/assets/8cc2d369-ea32-4aff-b00c-ee1874c13639

**[Demo page](https://hon9kon9ize.com/JyutVoice/):** audio samples of voice cloning, Jyutping and pauses in SSML, code mixing and storytelling.

A Cantonese tongue twister read by JyutVoice (27 s): **[listen to the MP3](assets/demo-tongue-twister.mp3)**

> 我叫韓德能，喺呢條黃巷嘅巷口度有一隻狗，佢個名叫做黃汗寒狼。話說喺東方有一個叫做黃汗寒狼牛牙雅夏蝦嘅國家，呢個國家嘅人都好鍾意養狗。佢地係用黃汗寒狼焊汗糠嚟到養嘅。其中以壓乞黑國、很肯國、特突國、能單騰國、華滑挖國、心足縮學咢確國、等登燈等國嘅人最多。

## Highlights

- **Small and fast:** a 13 M-parameter acoustic model takes the place of CosyVoice2's autoregressive language model (112 M parameters for the acoustic model, flow decoder, vocoder and speaker model together).
- **Edge model, CPU only:** no GPU needed. About 450 MB of model files and 1.5-2 GB of RAM. On a 6-core desktop CPU (AMD Ryzen 5 5500, 6 threads, 10 decoder steps) it is faster than real time for sentences up to about 8 s (real-time factor typically 0.55-0.76) and about real time at 20 s (0.9-1.25).
- **Hong Kong accent.**
- **Code mixing:** English words inside Cantonese sentences.
- **SSML and Jyutping:** typed Jyutping as input, per-word pronunciation fixes (`<phoneme alphabet="jyutping">`), rate and volume (`<prosody>`), `<say-as>`, `<sub>`.
- **Pause control:** `<break time="500ms"/>` puts a silence of that length where you want it.
- **ONNX Runtime:** the acoustic model, speaker model, flow decoder and vocoder can all run in ONNX Runtime (`--backend onnx`).
- Zero-shot voice: a 3-10 s reference clip sets the speaker (CAM++ x-vector).
- Numbers, dates and money are read out in Cantonese (WeTextProcessing).
- OpenAI-compatible HTTP API: `/v1/audio/speech` (preset and custom voices, mp3 / opus / aac / flac / wav / pcm, streaming and server-sent events), custom voice endpoints, a bearer key; CPU or GPU.

## Quick start

```bash
git clone https://github.com/hon9kon9ize/JyutVoice && cd JyutVoice

# 1. Environment (Python 3.11): PyTorch, then the requirements, then the Cantonese text normaliser
pip install torch==2.6.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r api/requirements.txt
pip install https://github.com/indiejoseph/WeTextProcessing/archive/ae36e7c2781ff79373610d0158f195e25690c4b0.zip
python -m nltk.downloader cmudict averaged_perceptron_tagger_eng averaged_perceptron_tagger

# 2. The model files (about 430 MB) into ./onnx_models and ./pretrained_models
python scripts/download_models.py

# 3. Speak
python infer.py --text "我喺Zoom開會，但係個microphone有問題。" --ref_audio playground/voices/yue-low-1.wav --output output.wav
```

`pynini` (a dependency of the text normaliser) installs from wheels on Linux x86-64 and macOS; on other platforms use the Docker image. `--segmentation given` skips the
word segmenter and text normaliser when the text is already prepared (words separated by spaces).

## ONNX Runtime for the decoder and vocoder

The acoustic model and the speaker model are ONNX already. The CosyVoice2 flow decoder and the HiFT vocoder run in PyTorch by default; to run them in ONNX Runtime too (CPU), make
their graphs from the PyTorch weights, or download them:

```bash
pip install onnx && python scripts/export_onnx.py      # writes three graphs into pretrained_models/ and checks them against PyTorch
# or: python scripts/download_models.py --onnx-decoder
python infer.py --backend onnx --text "今日天氣好好。" --ref_audio playground/voices/yue-low-1.wav --output output.wav
```

For the API set `DECODER_BACKEND=onnx` (`docker/.env`). The audio matches the PyTorch backend closely for the same seed (38-42 dB signal-to-difference on our test sentences). On the CPU
above, ONNX Runtime was faster than PyTorch for clips up to 8 s and slower at 20 s, and used no less memory. PyTorch is still installed in both cases (audio features and the sampler
loop use it).

## HTTP API and playground (Docker)

```bash
python scripts/download_models.py
cp docker/.env.example docker/.env            # set API_KEY (openssl rand -hex 32)
docker compose -f docker/docker-compose.yml up -d --build                                  # CPU API on 127.0.0.1:8000
# docker compose -f docker/docker-compose.gpu.yml up -d --build                           # or the GPU one (NVIDIA container toolkit), :8002
docker compose -f playground/docker-compose.yml --env-file docker/.env up -d --build       # web UI on 127.0.0.1:8898
```

```bash
curl -sS http://127.0.0.1:8000/v1/audio/speech -H "Authorization: Bearer $API_KEY" -H "Content-Type: application/json" \
  -d '{"voice": "alloy", "input": "今日天氣好好。", "response_format": "wav", "stream": false}' -o speech.wav
```

[api/API.md](api/API.md) is the client reference (every field, Jyutping input, SSML, streaming, errors); [api/README.md](api/README.md) is for whoever runs the server.
The playground ([playground/README.md](playground/README.md)) has four CC0 Common Voice reference voices and lets you upload your own.

## How it works

![JyutVoice architecture: a rule-based text front end, a 12.9 M parameter acoustic model (text encoder, duration sampler, ProsodyCFM), then CosyVoice2's frozen flow decoder and HiFT vocoder, with a speaker vector from the reference clip](assets/architecture.png)

See [docs/architecture.md](docs/architecture.md). In short: text -> normalisation -> word segmentation (pydips) -> Jyutping / English phones -> text encoder + speaker x-vector ->
duration sampler (flow matching) -> ProsodyCFM (frame-level features) -> CosyVoice2 flow decoder (10 Euler steps) -> HiFT vocoder (both PyTorch or ONNX Runtime).

### From text to tokens

![How the sentence 陳太3點要開meeting。 is normalised, cut into words, read as Jyutping and split into phones, each with a tone, its place in the syllable and word, and a language](assets/frontend.png)

The word boundaries decide how a character is read (太 is `taai2` in the word 陳太, `taai3` "too" on its own). To see both for your own sentence:

```python
from jyutvoice.text.jyutping_output import jyutping_string, text_readings
from jyutvoice.utils.onnx_infer import prepare_text

words = prepare_text("陳太3點要開meeting。", jyutping=True)  # numbers read out, cut into words
print(" | ".join(words.split()))                          # 陳太 | 三點 | 要 | 開 | meeting | 。
print(jyutping_string(text_readings(words)))              # can4 taai2 saam1 dim2 jiu3 hoi1 meeting .
```

The same readings are available over HTTP, with no audio, from the [API](#http-api-and-playground-docker):

```bash
curl -sS http://127.0.0.1:8000/v1/text/jyutping -H "Authorization: Bearer $API_KEY" -H "Content-Type: application/json" \
  -d '{"input": "陳太3點要開meeting。"}'
```

```json
{
  "input": "陳太3點要開meeting。",
  "normalized_text": "陳太 三點 要 開 meeting 。",
  "jyutping": "can4 taai2 saam1 dim2 jiu3 hoi1 meeting .",
  "tokens": [
    {"text": "陳", "kind": "zh", "jyutping": "can4"},
    {"text": "太", "kind": "zh", "jyutping": "taai2"},
    {"text": "meeting", "kind": "en", "jyutping": null},
    {"text": ".", "kind": "mark", "jyutping": null}
  ]
}
```

`tokens` is shortened here (one entry per character, English word and mark). English words have no Jyutping, because the model reads them in English. The `jyutping` line can be sent back as `input` of `/v1/audio/speech` to say exactly that, after you edit a reading. Details: [api/API.md](api/API.md#post-v1textjyutping).

## Known limits

- **The reference clip sets pace and delivery, not only timbre.** The speaker vector of a clip carries how that clip was spoken: two clips of the same voice differ by up to about 10% in
  pace, and a flat or monotone clip gives flat speech. Choose a reference with the delivery you want. There is no separate prosody or emotion control.
- **English inside Cantonese is thin.** English words are pronounced recognisably, but their phone timing and stress are weaker than the Cantonese (for example `Zoom` can sound like "drone"); HK-style code-mixed English is
  the target, not native English.
- **No clip prompt:** the decoder is run without a speech-prompt (no speech tokenizer is needed), which keeps it light but gives lower speaker similarity than a prompted decoder.
- **Event tags** (`<laugh>`, `<throat>`) need an event library, and none is shipped (see [api/API.md](api/API.md#event-tags-laugh-throat)).
- **Responsible use.** The model clones a voice from a few seconds of audio. Use only reference recordings you have the right to use, and do not use it to impersonate people or to
  deceive.

## Tests

```bash
pip install pytest httpx onnx      # onnx: for the tests of the ONNX export, skipped without it
python -m pytest tests -q          # about 700 tests, no model files needed
```

## Citations

JyutVoice:

<!-- arXiv placeholder: when the technical report is out, replace this entry with the report's -->
```bibtex
@misc{jyutvoice2026,
  title        = {{JyutVoice}: {Cantonese} Text-to-Speech with {English} Code-Mixing},
  author       = {{hon9kon9ize}},
  howpublished = {\url{https://github.com/hon9kon9ize/JyutVoice}},
  year         = {2026}
}
```

CosyVoice 2 (flow decoder, vocoder and the features the acoustic model predicts):

```bibtex
@article{du2024cosyvoice2,
  title   = {{CosyVoice} 2: Scalable Streaming Speech Synthesis with Large Language Models},
  author  = {Du, Zhihao and Wang, Yuxuan and Chen, Qian and Shi, Xian and Lv, Xiang and Zhao, Tianyu and Gao, Zhifu and Yang, Yexin and Gao, Changfeng and Wang, Hui and Yu, Fan and Liu, Huadai and Sheng, Zhengyan and Gu, Yue and Deng, Chong and Wang, Wen and Zhang, Shiliang and Yan, Zhijie and Zhou, Jingren},
  journal = {arXiv preprint arXiv:2412.10117},
  year    = {2024}
}
```

## Licence

Code: [Apache License 2.0](LICENSE), attributions in [NOTICE](NOTICE). Weights: the weights trained for JyutVoice are for **research use only**
([licence](https://huggingface.co/hon9kon9ize/JyutVoice/blob/main/LICENSE)); for any other purpose contact [joseph.cheng@hon9kon9ize.com](mailto:joseph.cheng@hon9kon9ize.com). The CosyVoice2 flow decoder, HiFT vocoder and
CAM++ model are Apache-2.0.
