# JyutVoice TTS API reference

For people who **call** the API. (`README.md` in this folder is for whoever runs and maintains it.)

JyutVoice speaks **Cantonese with English words inside it**, in a preset voice, in a custom voice you register, or in the voice of a **reference clip you send with the request**. It runs on a CPU or a GPU. The API follows **OpenAI's audio API** (see [Compatibility](#compatibility) for where it differs): JSON over HTTP, audio back as the response body.

- [Quick start](#quick-start)
- [Authentication](#authentication)
- [`POST /v1/audio/speech`](#post-v1audiospeech): text (or Jyutping) to audio
- [Voices](#voices): preset names, custom voices, reference clips
- [Custom voices and consent](#custom-voices-and-consent): `/v1/audio/voices`, `/v1/audio/voice_consents`
- [`POST /v1/text/jyutping`](#post-v1textjyutping): text to Jyutping, no audio
- [`/v1/models`, `GET /` and `GET /health`](#v1models-get--and-get-health)
- [Input text](#input-text): what is read, Jyutping input, SSML, long text
- [Output](#output): audio formats, response headers, streaming, server-sent events, loudness, seeds
- [Errors](#errors)
- [Limits](#limits)
- [Speed](#speed)
- [Settings](#settings-server-side)
- [Compatibility](#compatibility)

In the examples `https://<your-host>` is the address of the server (`http://127.0.0.1:8000` when it runs on your machine) and `$API_KEY` is its key.

## Quick start

With the OpenAI Python SDK:

```python
from openai import OpenAI

client = OpenAI(base_url="https://<your-host>/v1", api_key="<api key>")
with client.audio.speech.with_streaming_response.create(
    model="jyutvoice", voice="alloy", input="我喺Zoom開會，仲有5蚊。"
) as response:
    response.stream_to_file("speech.mp3")
```

With curl:

```bash
curl -sS https://<your-host>/v1/audio/speech \
  -H "Authorization: Bearer $API_KEY" -H "Content-Type: application/json" \
  -d '{"model": "jyutvoice", "voice": "yue-high-1", "input": "我喺Zoom開會，仲有5蚊。", "response_format": "wav", "stream": false}' \
  -o speech.wav
```

In the voice of your own recording (a few seconds of one speaker's speech), sent with the request:

```python
import base64, requests

BASE, KEY = "https://<your-host>", "<api key>"
H = {"Authorization": f"Bearer {KEY}"}
clip = base64.b64encode(open("voice.wav", "rb").read()).decode()

r = requests.post(
    f"{BASE}/v1/audio/speech",
    headers=H,
    json={"input": "今日係2026年10月21日，我哋喺 interview room 開會。", "prompt_audio": clip, "seed": 7},
    timeout=300,
)
r.raise_for_status()
open("speech.mp3", "wb").write(r.content)

voice = r.headers["Prompt-Cache-Id"]       # next time send this instead of the clip
r = requests.post(
    f"{BASE}/v1/audio/speech",
    headers=H,
    json={"input": "第二句。", "prompt_cache_id": voice},
    timeout=300,
)
```

A long clip makes a long curl command line (the shell may refuse it): put the JSON in a file and use `-d @request.json`, or register the clip once as a [custom voice](#custom-voices-and-consent).

`python api/test_client.py --help` is a standard-library-only command-line client (`--voice` or `--ref`, every format, `--stream`).

## Authentication

Every endpoint under `/v1/` takes `Authorization: Bearer <API_KEY>`. A missing or wrong key is `401` with the code `invalid_api_key` (see [Errors](#errors)). `GET /` and `GET /health` need no key. The key is chosen by whoever runs the server; there is one key, and everyone who has it shares the custom voices.

Browsers: cross-origin calls work only for origins the server allows (`CORS_ALLOWED_ORIGINS`, off by default). Do not put the key in a web page: call the API from a server you control.

## `POST /v1/audio/speech`

JSON in, audio out. The request is OpenAI's `/v1/audio/speech`; the fields after `stream_format` are additions.

### Request body

| field | type | default | meaning |
|---|---|---|---|
| `input` | string, required | | The text to say, 1 to 5000 characters (`MAX_INPUT_CHARS`). See [Input text](#input-text). |
| `voice` | string, or `{"id": string}` | | A preset voice (`yue-high-1`, `alloy`, ...) or the id of a custom voice. See [Voices](#voices). Required unless `prompt_audio` or `prompt_cache_id` is sent, and ignored when one of them is. |
| `response_format` | `mp3` \| `opus` \| `aac` \| `flac` \| `wav` \| `pcm` | `mp3` | The audio format. See [Output](#output). |
| `speed` | number, 0.25 to 4 | 1.0 | Speaking speed relative to the model's own pace. 0.5 is half as fast. |
| `stream_format` | `audio` \| `sse` | `audio` | `sse`: server-sent events instead of audio bytes. See [Server-sent events](#server-sent-events). |
| `stream` | boolean | `true` | Send the audio as each chunk of the text is ready. `false`: one complete file. Ignored with `stream_format: "sse"`. |
| `format` | as `response_format` | | The SoulX-Podcast API's name for it; `response_format` wins when both are sent. |
| `input_type` | `auto` \| `text` \| `jyutping` \| `ssml` | `auto` | How to read `input`: `auto` reads Cantonese, English words and typed Jyutping syllables in any mix, and input with SSML elements as [SSML](#ssml-pauses-speed-volume-pronunciation); `text` never looks for syllables or SSML; `jyutping` accepts only syllables and punctuation; `ssml` reads the input as SSML even when it has none of the detected elements. |
| `prompt_audio` | string | | A reference clip, instead of `voice`: base64 of an audio file, or a `data:audio/...;base64,` URI. See [Reference clips](#reference-clips). |
| `prompt_cache_id` | string | | The `Prompt-Cache-Id` header of an earlier response, instead of sending the clip again. Not together with `prompt_audio`. |
| `seed` | integer, 0 to 2^62 | random | Sampling seed. With the same seed, text, clip and settings the audio is the same again. |
| `speed` | number, 0.25 to 4 | 1.0 | Speaking speed relative to the model's own pace. 0.5 is half as fast. |
| `flow_steps` | integer, 1 to 50 | 10 | Steps of the flow decoder. Time is linear in it; only 10 has been scored for quality. |
| `prosody` | boolean | on | Sample the decoder's input features with ProsodyCFM. `true` is an error if the server's model has none. |
| `normalize_text` | boolean | on | Read out numbers, dates, money and symbols before synthesis (`100` becomes the words, not digits). |
| `normalize_loudness` | boolean | on | Level the speech to about -20 dBFS RMS. `false` gives the vocoder's own level (varies about 12 dB with the voice, clips for some). |
| `trim_edges` | boolean | on | Silence the pad frames before the first and after the last sound of every chunk. The decoder renders them as a noise floor whose level depends on the voice (the default female voice: about 31 dB under the speech, heard as a breath at the end of a chunk and made obvious by an SSML break). `false` gives the decoder's own output. |
| `dp_temperature` | number, 0 to 2 | 0.3 | Randomness of the durations of speech sounds. |
| `prosody_temperature` | number, 0 to 2 | 0.5 | Randomness of the ProsodyCFM pitch and energy features. |
| `prosody_strength` | number, 0 to 1 | 0.75 | How much ProsodyCFM detail to keep. 0 is the encoder's phone mean (same as `prosody=false`), 0.3–0.5 keeps intonation but closer to the phones. |
| `min_e_nucleus` | integer, 0 to 6 | 0 (off) | A floor, in frames of 20 ms (before the speed), for the sampled length of the vowel in syllables with `e` before `ng` or `k` (zeng, geng, seng, ceng, leng, zek ...). The duration sampler tends to shorten that `e` until it is heard as `i`; 3 fixes about two of three such cases for the words that really have `e` (geng, zeng, leng), 4 is stronger. Costs about one frame per such syllable and makes `heng` worse. Server default: env `MIN_E_NUCLEUS`. |
| `model` | string | `jyutvoice` | Any name is accepted (there is one model); it is echoed in `X-TTS-Model`. |
| `instructions`, `language`, `prompt_text`, `temperature`, `top_k`, `top_p`, `repetition_penalty`, `pronunciation_fix`, ... | | | Accepted and ignored. The delivery follows the voice's clip, not an instruction; the front end is always Cantonese, and English words inside the text are read in English. |

### Response

`200` with the audio as the body. `Content-Type`: `audio/mpeg`, `audio/ogg` (opus), `audio/aac`, `audio/flac`, `audio/wav` or `audio/pcm`; `text/event-stream` with `stream_format: "sse"`.

| header | |
|---|---|
| `Content-Disposition` | `attachment; filename="speech.<format>"`. Not with `sse`. |
| `Prompt-Cache-Id` | The id of a reference clip's voice, to send as `prompt_cache_id` later. Only when `prompt_audio` or `prompt_cache_id` was sent. |
| `X-TTS-Model` | The `model` you sent, echoed. |
| `X-Audio-Duration` | Seconds of audio. Only with `stream: false`. |
| `X-Synthesis-Time` | Seconds the server took. Only with `stream: false`. |

### Examples

Say Jyutping you typed yourself (see [Jyutping input](#jyutping-input)):

```bash
curl -sS https://<your-host>/v1/audio/speech -H "Authorization: Bearer $API_KEY" -H "Content-Type: application/json" \
  -d '{"input": "nei5 hou2，ngo5 hai2 dou6。", "input_type": "jyutping", "voice": "yue-low-1", "seed": 3, "response_format": "wav", "stream": false}' -o hello.wav
```

Slower:

```python
requests.post(f"{BASE}/v1/audio/speech", headers=H, json={"input": "慢慢講。", "voice": "nova", "speed": 0.8})
```

## Voices

JyutVoice takes one thing from a recording: the **speaker x-vector** (the voice print). No transcript is needed and the words in the recording do not matter; what matters is that it is clear speech of one speaker. There are three ways to name a voice:

1. a **preset voice** the server has, by name, in `voice`;
2. a **custom voice** you registered, by its id, in `voice`;
3. a **reference clip** sent with the request, in `prompt_audio` (or its cache id in `prompt_cache_id`).

### Preset voices

The shipped presets are four Common Voice recordings (CC0), and OpenAI's voice names stand for them, so that a client written for OpenAI works unchanged. **They are not OpenAI's voices**, only names for these four.

| preset | pitch | also answers to |
|---|---|---|
| `yue-high-1` | higher | `alloy`, `nova`, `shimmer` |
| `yue-high-2` | higher | `coral`, `sage`, `marin` |
| `yue-low-1` | lower | `ash`, `echo`, `verse` |
| `yue-low-2` | lower | `ballad`, `fable`, `onyx`, `cedar` |

`GET /v1/audio/voices` lists what a server really has: a server can add voices of its own, and point OpenAI's names (or any other) at them (see [api/README.md](README.md#preset-voices)).

An unknown name is `400` with the code `voice_not_found`; the message lists the names there are.

### Reference clips

`prompt_audio` is the base64 of an audio file, raw or as a `data:audio/wav;base64,...` URI:

- Formats: wav, flac, ogg, mp3 and others the server's ffmpeg can decode (m4a, ...). Lossless files give exactly the voice of the wav; lossy ones work but move the x-vector a little.
- At least **0.5 s** long; only the first **30 s** are used. At most 20 MB decoded.
- A `file://` URI is accepted only for files under the server's `PROMPT_AUDIO_ROOT` (unset by default: not accepted). Send base64.

**Voice cache.** The server keeps the speaker of the last 64 clips (`PROMPT_CACHE_SIZE`): each clip is stored by content hash in `PROMPT_CACHE_DIR` (`/tmp/jyutvoice-prompts`), so ids survive process restarts. The response to a request with a clip has its id in `Prompt-Cache-Id`; later requests may send `prompt_cache_id` instead of `prompt_audio`, which saves uploading the clip and computing its x-vector. The id is derived from the clip's bytes, so the same clip always has the same id. An id the server no longer has is **`404`** (code `prompt_cache_not_found`): send the clip again. Container-local `/tmp` is lost on recreate: mount a volume on `PROMPT_CACHE_DIR` to keep it. For a voice you want to keep, register a custom voice instead.

A server that requires consent (`REQUIRE_VOICE_CONSENT=true`) refuses `prompt_audio` and `prompt_cache_id`: register the voice.

## Custom voices and consent

The endpoints follow OpenAI's custom voices. Use a voice only with the permission of the person who speaks in it.

### `POST /v1/audio/voices`

`multipart/form-data`:

| field | | |
|---|---|---|
| `name` | required | 1 to 256 characters |
| `audio_sample` | required | the recording: at least 0.5 s, the first 30 s are used, at most 10 MiB (`MAX_UPLOAD_BYTES`) |
| `consent` | optional, unless the server requires it | the id of a [consent recording](#post-v1audiovoice_consents) |
| `type` | optional | `audio_sample`, the only kind (OpenAI's `prompt` voices are not available) |

```bash
curl -sS https://<your-host>/v1/audio/voices -H "Authorization: Bearer $API_KEY" \
  -F name="My voice" -F audio_sample=@voice.wav
# {"id": "voice_3f0c...", "object": "audio.voice", "type": "audio_sample", "name": "My voice", "created_at": 1796000000}
```

Then:

```python
client.audio.speech.create(model="jyutvoice", voice={"id": "voice_3f0c..."}, input="你好。")
```

The server stores the voice's x-vector and its name, **not the recording**. At most 1000 custom voices (`MAX_CUSTOM_VOICES`).

| endpoint | answer |
|---|---|
| `GET /v1/audio/voices` | `{"object": "list", "data": [...]}`: preset voices (`"type": "preset"`, with their `aliases`) and custom voices |
| `GET /v1/audio/voices/{voice_id}` | one of them |
| `DELETE /v1/audio/voices/{voice_id}` | `{"id": ..., "object": "audio.voice.deleted", "deleted": true}`; `404` if there is no such voice, `400` for a preset |

The two `GET` endpoints are additions: OpenAI's API reference lists no way to read voices back.

### `POST /v1/audio/voice_consents`

`multipart/form-data` with `name` (1 to 256 characters), `language` (a language tag such as `zh-HK`) and `recording` (an audio file, at most 10 MiB).

```bash
curl -sS https://<your-host>/v1/audio/voice_consents -H "Authorization: Bearer $API_KEY" \
  -F name="Chan Tai Man" -F language=zh-HK -F recording=@consent.wav
# {"id": "cons_91ab...", "object": "audio.voice_consent", "name": "Chan Tai Man", "language": "zh-HK", "created_at": 1796000000}
```

**What the server checks: only that the recording is audio.** It does not check what is said in it, or that the speaker is the one in the voice's sample. It keeps the recording as a record for whoever runs the server (OpenAI, in contrast, verifies a fixed consent phrase). Pass the consent's id as `consent` when you make the voice.

| endpoint | answer |
|---|---|
| `GET /v1/audio/voice_consents?limit=20&after=cons_...` | newest first: `{"object": "list", "data": [...], "first_id", "last_id", "has_more"}`; `limit` 1 to 100 |
| `GET /v1/audio/voice_consents/{consent_id}` | one consent (not the recording) |
| `POST /v1/audio/voice_consents/{consent_id}` | JSON `{"name": "..."}`: renames it |
| `DELETE /v1/audio/voice_consents/{consent_id}` | deletes record and recording: `{"id": ..., "object": "audio.voice_consent", "deleted": true}`. Voices already made with it stay. |

## `POST /v1/text/jyutping`

Converts text to Jyutping **without making audio**: the readings are the ones the TTS would give the model (numbers and dates are read out first, the text is cut into words, which decides how polyphonic characters are read, and the colloquial corrections apply). Useful to check how a sentence will be read, and to correct a reading before speaking it.

Request body: `input` (required, up to 5000 characters) and `normalize_text` (default on). Same key and errors as the speech endpoint.

```bash
curl -sS https://<your-host>/v1/text/jyutping -H "Authorization: Bearer $API_KEY" -H "Content-Type: application/json" \
  -d '{"input": "我喺Zoom開會，仲有5蚊。"}'
```

```json
{
  "input": "我喺Zoom開會，仲有5蚊。",
  "normalized_text": "我 喺 Zoom 開 會 ， 仲 有 五蚊 。",
  "jyutping": "ngo5 hai2 Zoom hoi1 wui2 , zung6 jau5 ng5 man1 .",
  "tokens": [
    {"text": "我", "kind": "zh", "jyutping": "ngo5"},
    {"text": "Zoom", "kind": "en", "jyutping": null},
    {"text": ",", "kind": "mark", "jyutping": null}
  ]
}
```

(`tokens` is shortened here: there is one entry for every character, word and mark.)

| field | meaning |
|---|---|
| `normalized_text` | The text after number reading-out and word segmentation (words separated by spaces): what the readings were made from. |
| `tokens[].kind` | `zh`: a Chinese character, with its `jyutping`. `en`: an English word, no Jyutping (the TTS reads it in English). `jyutping`: a syllable you typed, kept as written. `mark`: punctuation. |
| `jyutping` | All tokens as one line (syllables, English words, marks, separated by spaces). **Send it back as `input` of `/v1/audio/speech` to say exactly that**, and edit it first to change a reading. |

The reading of a word can differ from what you expect (for example `我有個會` reads `會` as `wui5`, "will", although it means a meeting there). Fix it by typing the syllables you want in `input` (below).

## `/v1/models`, `GET /` and `GET /health`

- `GET /v1/models` (with the key) returns `{"object": "list", "data": [{"id": "jyutvoice", "object": "model", "created": ..., "owned_by": "hon9kon9ize"}]}`; `GET /v1/models/jyutvoice` returns that entry, any other name `404` (`model_not_found`). The speech endpoint itself accepts any `model` name.
- `GET /` (no key) returns `{"name": "JyutVoice TTS API", "version": "1.0.0", "status": "running", "docs": "/docs"}`.
- `GET /health` (no key) returns `200` with `{"status": "healthy", "model_loaded": true, "device": "cpu", "decoder_backend": "torch" (or "onnx"), "duration_model": ..., "prosody": true, "cached_prompts": <n>, "version": ...}`, and `503` with `"status": "unhealthy"` while the models are loading (about a minute after start).
- `GET /docs` is the interactive OpenAPI page; `GET /openapi.json` is the schema.

## Input text

`input` is Cantonese text with English words or phrases inside it. What happens to it:

1. **Normalisation** (`normalize_text`): numbers, dates, times, money and symbols are read out as words (`5蚊` is read `五蚊`). Not every format is covered yet; check unusual ones with `/v1/text/jyutping`.
2. **Word segmentation**, which sets the reading of characters that have more than one.
3. **Reading**: Cantonese characters get their Jyutping with the colloquial corrections (for example a surname and `太` cut as one word, `陳太`, reads `太` as `taai2`); English words are read by the English front end.
4. The model speaks the result. Punctuation (`，。？！`, commas, full stops) becomes pauses and phrasing.

### Jyutping input

You can type Jyutping where the reading matters: a **lower-case syllable followed by its tone digit 1 to 6, standing alone**, such as `nei5`, `gwok3`, `m4`. It is spoken as written and can be mixed with Chinese text and English:

```json
{"input": "我想講 nei5 hou2，同埋 go to Zoom"}
```

| `input_type` | behaviour |
|---|---|
| `auto` (default) | Syllables are recognised wherever they stand alone. Anything that is not a valid syllable stays what it was (an English word, a Chinese character). |
| `text` | Never look for syllables: `no1`, `man1`, `ok1` stay English. |
| `jyutping` | The input must be only syllables and punctuation. Any other word is a `400` that names it (for example "input_type is jyutping but 'hello' is not a Jyutping syllable..."). Use it to guard against typos. |

What counts as a syllable is a rule-based inventory of Cantonese initials, finals and tones, not a dictionary: tones 1, 3 and 6 only on syllables ending in p, t or k, and tokens that merely look like one (`mp3`, `ps5`, `wifi6`, `a4`) stay English. A syllable glued to other letters, digits or `-'/&$%` is not a syllable (`wi-fi6`, `nei5x`, `don't2`). Syllables separated only by white space form one run; the text between runs is normalised and segmented as usual, run by run, and syllables themselves are not normalised. Several syllables joined by single underscores (`e1_lan2`) are one word of several syllables: the phones of the syllables apart, but the word boundary labels (Begin..End) of a segmented word, so the prosody matches one word. Use it to pin the reading of a name or loanword (`Alan` reads English; `e1 lan2` reads two one-character words; `e1_lan2` reads one two-syllable word). Every part must be a syllable, or the span reads as before.

### SSML: pauses, speed, volume, pronunciation

`input` may be SSML, with or without a `<speak>` root. `input_type: auto` reads input that holds a `<speak>`, `<break>`, `<phoneme>`, `<prosody>`, `<say-as>` or `<sub>` element as SSML; `input_type: ssml` says so for input that has none of them (a bare `<p>…</p>`); `input_type: text` never does. A pause of one second, then half a second:

```json
{"input": "<speak>你好 <break time=\"1s\"/> 這是停頓一秒鐘後的語音。 <break time=\"500ms\"/> 這是停頓半秒鐘後的語音。</speak>"}
```

| element | what it does |
|---|---|
| `<break time="500ms"/>`, `time="1.5s"` | Silence of that length. `strength` instead of `time`: `none`, `x-weak` (0.1 s), `weak` (0.2 s), `medium` (0.4 s, also a bare `<break/>`), `strong` (0.7 s), `x-strong` (1 s). `time` wins when both are given. At most 10 s each and 60 s in all (`MAX_BREAK_SECONDS`, `MAX_TOTAL_BREAK_SECONDS`). A break at the start or the end of the document is kept. |
| `<prosody rate="slow">` | Speaking speed: `x-slow` 0.5, `slow` 0.75, `medium`, `fast` 1.25, `x-fast` 1.5 times; or `80%`, `+20%`, `-25%` or a factor such as `1.5`. Within 0.25 to 4 times. It multiplies the request's `speed`, which must stay within 0.25 to 4 together with it. |
| `<prosody volume="-6dB">` | Gain in dB (`+6dB`, `-3dB`, within 24 either way) or `x-soft` -12, `soft` -6, `medium`, `loud` +6, `x-loud` +12. Applied after the loudness levelling, and lowered rather than clipped when it would pass full scale. The levelled speech has little headroom (peaks sit around -1.7 dBFS in the voice and sentence measured), so a positive gain is mostly capped (`+6dB` measured +1.6 dB; `x-loud` the same): use negative gains to make a part quieter. |
| `<phoneme alphabet="jyutping" ph="zyu3 ji3">注意</phoneme>` | Says those syllables instead of the wrapped text. Whole Jyutping syllables only (`alphabet="cmu"`, `"pinyin"`, `"ipa"` and split initial/final forms are errors). They are read as typed [Jyutping](#jyutping-input). A `太` left on its own right after the syllables, at the end of its clause (a tag on the surname in `查太`), is read as the title, `taai2`. |
| `<sub alias="香港">HK</sub>` | Reads the alias instead of the text. |
| `<say-as interpret-as="digits">` | Every digit read on its own (`1234` is jat1 ji6 saam1 sei3). `telephone` is the same and also takes `+` (read 加), `-`, `(`, `)` and spaces. `cardinal` and `number` are the normal reading. Any other `interpret-as` (date, ordinal, characters, ...) is an error: write the date out (`2026年10月21日`) and normalisation reads it. |
| `<p>`, `<s>` | A sentence boundary: the text on either side is synthesised as separate sentences. |

Rules:

- `<prosody>` nests: rates multiply and gains add. A pause or a change of rate or volume ends a run of text; the runs are cut into sentences and chunks as usual and each is synthesised with its own rate and volume.
- Every other tag (`<emphasis>`, `<voice>`, `<lang>`, `<audio>`, `<mark>`, ...) and every other attribute (including `<prosody pitch>`, `range` and `contour`: the intonation is the model's own) is a `400` that names it, never silently ignored. `xml:lang` and the attributes of `<speak>` are ignored. DOCTYPE and entity declarations, malformed XML and elements nested more than 20 deep are a `400`.
- A pause is exact silence inserted after the audio of the text before it (or before the first audio); any pause the model itself leaves at the end of that text comes on top. Pauses do not change the speech: chunk *i* of the speech still uses `seed + i`, with or without breaks.
- It works when streaming: the silence is sent as it comes. A document with nothing to say (only breaks, or only punctuation) is a `400`.
- `POST /v1/text/jyutping` takes SSML too and gives the readings of its speech (pauses, rates and volumes have no reading).
- SoulX-Podcast's `<phoneme>` also takes `cmu` and `pinyin`; this model has no phones for them, so only `jyutping` is read.

### Event tags: `<laugh>`, `<throat>`

The text encoder knows five event tags (`laugh`, `breath`, `cough`, `throat`, `cry`), and the server can put a short recorded sound at a tag in plain text (not SSML): the text is cut at the
tag, the speech around it is made as usual, and one recorded event of that kind, chosen by the request's `seed`, is put into the features of the chunk before the tag. The recordings come
from an event library, a folder `events/` inside the model directory (`library.json` and `library.npz`, format in `jyutvoice/utils/event_library.py`).
**This release ships no event library** (the clips we use are cut from recordings of dataset speakers and are not redistributed), so every event tag is a `400` that says the server has no
sound for it, and a text of tags alone is refused in any case. To use event tags, record or license your own clips and write a library in that format.

### Long text

Text is cut at sentence ends (`。！？!?；;…`, line breaks, a full stop before a space), and sentences are packed into chunks of at most 100 characters (`MAX_CHUNK_CHARS`). Every chunk is one synthesis and one streamed piece; a chunk is cut again at word breaks if it exceeds the text encoder's token limit. A stretch of text with no word break that is still too long gives a `400` that tells you to add punctuation or spaces. Chunk *i* uses `seed + i`.

Text with nothing to read (only symbols or spaces) is a `400`.

## Output

All formats are 24 kHz mono:

| `response_format` | `Content-Type` | what |
|---|---|---|
| `mp3` (default) | `audio/mpeg` | 128 kbit/s |
| `opus` | `audio/ogg` | Opus in an Ogg container, 48 kbit/s (Opus plays back at 48 kHz) |
| `aac` | `audio/aac` | ADTS, 96 kbit/s |
| `flac` | `audio/flac` | lossless |
| `wav` | `audio/wav` | 16-bit PCM with a 44-byte header |
| `pcm` | `audio/pcm` | the same samples without a header (signed 16-bit little-endian) |

mp3, opus and aac add a few tens of milliseconds of encoder delay or padding; `wav`, `pcm` and `flac` are sample-exact and the fastest to start.

- **Loudness**: unless `normalize_loudness=false`, the speech is levelled to about -20 dBFS RMS with **one gain per request**, taken from its first chunk, so chunks keep their level relative to each other; the gain is lowered if a chunk would pass 0.99.
- **Chunk edges**: unless `trim_edges=false`, the frames of the pad and punctuation tokens before the first and after the last sound are silenced (30 ms fade out, 10 ms fade in) when they are more than 15 dB under the chunk's loudest frame; the frames of every phone, however quiet, and the natural decay of the last sound are kept. The silenced frames stay in the audio, so a chunk keeps its length: the pause after it is the model's own pad (random, up to about 0.4 s), now silent, plus any `<break>`. The loudness gain is taken from the trimmed chunk, so for a voice whose noise floor used to count as speech (the default female voice) the output is about 0.9 dB quieter than before the trim.
- **Seeds**: `seed` fixes the durations, the ProsodyCFM sampling and the vocoder noise. The flow decoder's own noise is a fixed buffer, so it does not change with the seed. The same seed, text, clip and settings give the same audio on the same server (and the streamed audio equals the non-streamed one). Without `seed` every request differs a little.
- **Pace**: the model's own pace is set server-side (`LENGTH_SCALE`, default 1.15); `speed` is relative to it.

### Streaming

The response is streamed by default, as OpenAI's is: each piece of the text is sent as soon as it is synthesised, so playback can start after the first chunk (about 5 s of waiting for a 100-character chunk on the reference CPU setup, far less on a GPU; a smaller `MAX_CHUNK_CHARS` on the server starts earlier). `stream: false` waits for all of it and returns one complete file. Notes:

- Streamed responses have no `X-Audio-Duration` or `X-Synthesis-Time`.
- A streamed **wav** starts with a header whose length fields are placeholders (`0xFFFFFFFF`), as is usual for chunked audio, and a streamed flac does not state its length. Most players accept both; strict readers do not. To **save a file**, send `stream: false`; to **play as it arrives**, `pcm` is the simplest:

```python
import wave, requests

r = requests.post(f"{BASE}/v1/audio/speech", headers=H, stream=True, timeout=300,
                  json={"input": long_text, "voice": "alloy", "response_format": "pcm"})
r.raise_for_status()
with wave.open("long.wav", "wb") as w:
    w.setnchannels(1); w.setsampwidth(2); w.setframerate(24000)
    rest = b""
    for piece in r.iter_content(chunk_size=None):   # play or forward each piece as it arrives
        data = rest + piece
        cut = len(data) - len(data) % 2              # whole 16-bit samples only
        w.writeframes(data[:cut])
        rest = data[cut:]                            # a half sample waits for the next piece
```

(The network may split the audio anywhere, also in the middle of a 16-bit sample, which is why the example holds an odd trailing byte back.)

- Errors in the request itself (key, clip, text, unknown voice) are found before the first byte and are proper status codes. An error **while** synthesising, after the stream has started, cannot change the status (it is already `200`): with audio streaming the server logs it and the stream simply **ends early, with no error marker** (a clip shorter than the text implies is the only sign). Use server-sent events, or `stream: false`, if you need to know.

### Server-sent events

`stream_format: "sse"` answers with `Content-Type: text/event-stream`. Every event is one `data:` line of JSON:

```
data: {"type": "speech.audio.delta", "audio": "<base64 audio in the response_format>"}

data: {"type": "speech.audio.delta", "audio": "..."}

data: {"type": "speech.audio.done", "usage": {"input_tokens": 12, "output_tokens": 150, "total_tokens": 162}}
```

Decode the `audio` of every `delta` and concatenate the bytes. There is no `[DONE]` line: `speech.audio.done` is the last event. If synthesis fails the last event is `{"type": "error", "error": {...}}` (the body of [Errors](#errors)) and there is no `done`. `usage` is counted by this server: `input_tokens` is the number of characters of `input`, `output_tokens` the number of 20 ms frames of audio.

## Errors

Errors have OpenAI's shape:

```json
{"error": {"message": "unknown voice 'bob'. Preset voices: ...", "type": "invalid_request_error", "param": "voice", "code": "voice_not_found"}}
```

`type` is `invalid_request_error` (4xx) or `server_error` (5xx). `param` names the field at fault and `code` is a stable reason; either may be `null`. Read the message: it says what to change.

| status | `code` | when |
|---|---|---|
| `400` | `voice_not_found`, `consent_not_found`, `voice_limit_reached` or `null` | The request cannot be served: a field fails validation (wrong type, out of range, an empty `input`, a format that is not listed; `param` names it); no voice, or an unknown one; `prompt_audio` is not valid base64 or not decodable audio, is empty, under 0.5 s, or over the size limit; both `prompt_audio` and `prompt_cache_id`; `input` over the limit or with nothing to read; `input_type: jyutping` with a word that is not a syllable; SSML that is malformed or uses a tag, attribute or value that is not supported; a stretch of text too long for the model with no word break; `prosody: true` on a model exported without it. |
| `401` | `invalid_api_key` | Missing or wrong API key. |
| `404` | `prompt_cache_not_found`, `voice_not_found`, `consent_not_found`, `model_not_found` or `null` | The cached clip, voice, consent, model or route does not exist. |
| `413` | `request_too_large`, `file_too_large` | The request body is over 40 MB (`MAX_REQUEST_BYTES`), or an uploaded recording over 10 MiB (`MAX_UPLOAD_BYTES`). |
| `500` | `null` | Anything else; the message is in the body and in the server log. |
| `503` | | `/health` only: models not loaded yet (the body is the health report). |

## Limits

| limit | value | setting |
|---|---|---|
| Text | 5000 characters per request | `MAX_INPUT_CHARS` |
| Characters per synthesis chunk | 100 | `MAX_CHUNK_CHARS` |
| SSML `<break>` | 10 s each, 60 s per request | `MAX_BREAK_SECONDS`, `MAX_TOTAL_BREAK_SECONDS` |
| Reference clip, voice sample | 0.5 to 30 s used, 20 MB decoded | `PROMPT_MIN_SECONDS`, `PROMPT_MAX_SECONDS`, `MAX_PROMPT_BYTES` |
| Uploaded voice sample or consent recording | 10 MiB | `MAX_UPLOAD_BYTES` |
| Custom voices | 1000 | `MAX_CUSTOM_VOICES` |
| Request body | 40 MB | `MAX_REQUEST_BYTES` |
| Cached voices | 64 | `PROMPT_CACHE_SIZE` |
| Concurrency | one synthesis at a time | |

**Concurrency**: the server synthesises one request at a time. A second request waits for the first (its latency includes the wait); `/health` stays responsive. There is no queue limit or `429`, so for many callers put a queue in front or run more instances.

## Speed

Measured on a 12-thread desktop CPU with 6 PyTorch threads, shared with other work (the numbers move with the sentence and the load):

- Real-time factor 0.75 to 1.15 at the default 10 flow steps: a 6.5 s sentence takes roughly 5 to 7.5 s to make, and 0.45 at 5 steps (`flow_steps: 5`, which has not been scored for quality). These figures were taken before the flow decoder's attention mask was left out; that change gives the same audio bit for bit and makes the decoder 1.1 to 1.2 times faster.
- The flow decoder takes about 80% of the time and the vocoder 15 to 20%; the text front end takes about 10 ms and the acoustic ONNX models a few tens of ms per sentence.
- The cost grows faster than the length of one chunk (attention), which is one reason text is cut into chunks of at most 100 characters.

What helps a client:

- **Stream** (the default) with `response_format: "pcm"` for anything longer than a sentence, so playback starts after the first chunk.
- Name a **preset or custom voice**, or send **`prompt_cache_id`** after the first request of a clip.
- Keep each request to what you will play next rather than a whole document; a failed or abandoned request still ties up the server until it finishes.
- `flow_steps` is a linear speed dial, but quality was only measured at 10: on a CPU one step is about 8% of a sentence's synthesis time, and the vocoder takes 15 to 20% on top.

## Settings (server-side)

These are environment variables of whoever runs the server; they decide the defaults and limits above. The ones a caller most often asks about:

| variable | default | meaning |
|---|---|---|
| `FLOW_STEPS` | 10 | default `flow_steps` of the `cfm` decoder |
| `LENGTH_SCALE` | 1.15 | the model's own pace (`speed` is relative to it) |
| `DP_TEMPERATURE`, `PROSODY_TEMPERATURE` | 0.3, 0.5 | defaults of the two temperatures |
| `TEXT_NORMALIZE` | true | default `normalize_text` |
| `NORMALIZE_LOUDNESS`, `OUTPUT_LEVEL_DBFS` | true, -20 | levelling |
| `TRIM_EDGES` | true | default `trim_edges` |
| `MAX_INPUT_CHARS`, `MAX_CHUNK_CHARS` | 5000, 100 | text limits |
| `MAX_BREAK_SECONDS`, `MAX_TOTAL_BREAK_SECONDS` | 10, 60 | longest SSML `<break>`, and all breaks of a request |
| `TORCH_NUM_THREADS`, `ONNX_NUM_THREADS` | 0 (all cores), 2 | CPU threads |
| `API_KEY`, `REQUIRE_API_KEY` | | the key; the server refuses to start without a real one unless `REQUIRE_API_KEY=false` |
| `CORS_ALLOWED_ORIGINS` | empty (off) | comma-separated origins allowed to call from a browser; exposed headers are `Prompt-Cache-Id`, `X-Audio-Duration`, `X-TTS-Model` |
| `PROMPT_AUDIO_ROOT` | unset | folder from which `file://` clips are accepted |
| `VOICES_DIRS` | `playground/voices,playground/voices.local` | folders of preset voices, comma-separated; a later one wins |
| `VOICE_STORE_DIR` | `voice_store` | where custom voices and consent recordings are kept |
| `REQUIRE_VOICE_CONSENT` | false | a custom voice needs a consent recording, and reference clips in requests are refused |
| `MAX_CUSTOM_VOICES`, `MAX_UPLOAD_BYTES` | 1000, 10485760 | limits of custom voices |
| `WARMUP` | true | synthesise once at start |

The complete list with defaults is in `config.py` (this folder); `docker/.env.example` has the ones docker compose passes on.

## Compatibility

### OpenAI

The OpenAI SDKs work with `base_url="https://<your-host>/v1"` for `audio.speech` and `models`. The same as OpenAI: the path and the Bearer key; `model`, `input`, `voice` (a name or `{"id": ...}`), `response_format` (all six, mp3 by default), `speed`, `stream_format`; streaming by default; the error body; the custom voice and consent endpoints.

Different:

- **The voices.** OpenAI's names stand for this server's four preset recordings (two higher, two lower); they do not sound like OpenAI's voices. The model speaks Cantonese with English words, whatever the voice.
- `instructions` is accepted and **ignored**; `model` is not checked.
- `input` may be 5000 characters (OpenAI: 4096).
- Custom voices are made from a recording only (no `type: "prompt"`). Consent is optional unless the server requires it, and a consent recording is stored but **not verified**. `GET /v1/audio/voices` is an addition.
- The `usage` of server-sent events counts characters and 20 ms audio frames, not model tokens.
- Audio is 24 kHz mono.
- Only speech: no transcription, translation or realtime endpoints.

Additions of this server (OpenAI clients can ignore them): `input_type`, `prompt_audio`, `prompt_cache_id`, `stream`, `format`, `seed`, `flow_steps`, `prosody` and the other fields of the [request table](#request-body), `/v1/text/jyutping`, and Cantonese [SSML](#ssml-pauses-speed-volume-pronunciation).

### SoulX-Podcast

The request fields of the SoulX-Podcast API are accepted (`prompt_audio`, `prompt_cache_id`, `format`, `stream`, the Bearer key, `Prompt-Cache-Id`), with these differences: the default format is **mp3**, so send `format: "wav"` or `"pcm"` if you need those; `prompt_text` and the sampling fields are ignored; and the multi-speaker, voice-conversion and task-queue endpoints do not exist here. SoulX-Podcast's SSML (`<phoneme>` inside an optional `<speak>`) is read here with the same syntax, for the `jyutping` alphabet only, and extended with `<break>`, `<prosody>`, `<sub>`, `<say-as>`, `<p>` and `<s>`; `pronunciation_fix` is accepted and ignored.
