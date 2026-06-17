# Supertonic 3 TTS Docker Service

FastAPI wrapper for [`Supertone/supertonic-3`](https://huggingface.co/Supertone/supertonic-3) — a
lightning-fast, on-device, multilingual text-to-speech model running natively on ONNX Runtime.

The container downloads the model **once** into a named Docker volume on first boot and reuses it on
every later start, so there is no repeated download.

## Run

```bash
docker compose up --build
```

The first boot downloads the supertonic-3 ONNX modules (~400 MB) into the `supertonic-models` volume
and runs a short synthesis self-test (logs duration and realtime factor). Subsequent boots detect the
ONNX modules already present in the volume and skip the download entirely.

Open the built-in tester at **http://localhost:8088/**, or check health:

```bash
curl http://localhost:8088/health
curl http://localhost:8088/ready
```

## Synthesize

```bash
# Plain curl -> WAV file
curl -X POST http://localhost:8088/v1/speech \
  -H "Content-Type: application/json" \
  -d '{"text":"Hello from Supertonic three.","voice":"F2","language":"en"}' \
  --output hello.wav

# Helper script (no extra deps)
python examples/synthesize.py "Hello from Supertonic three." --voice F2 --out hello.wav

# Batch-run the bundled English + Hindi test phrases into results/
python examples/sample_phrases.py            # add --lang hi or --lang en to filter

# OpenAI-compatible client
pip install -r examples/requirements.txt
python examples/openai_client.py "Drop-in OpenAI speech." --voice M1 --out openai.wav
```

## Endpoints

| Method | Path | Description |
| ------ | ---- | ----------- |
| `GET`  | `/` | Browser tester UI |
| `GET`  | `/health` | Liveness probe |
| `GET`  | `/ready` | Readiness + model info (sample rate, voices, formats, defaults) |
| `GET`  | `/v1/voices` | Built-in (`M1`–`M5`, `F1`–`F5`) and custom voices |
| `GET`  | `/v1/languages` | 31 supported language codes |
| `GET`  | `/v1/expression-tags` | Inline non-verbal / emotion tags |
| `POST` | `/v1/speech` | Synthesize audio (full parameter control) |
| `POST` | `/v1/audio/speech` | OpenAI Audio Speech API compatible alias |

### `POST /v1/speech`

```json
{
  "text": "Text to speak",
  "voice": "M4",
  "language": "en",
  "speed": 1.05,
  "total_steps": 8,
  "silence_duration": 0.3,
  "format": "wav"
}
```

Returns the raw audio bytes (`Content-Type` per format). Synthesis metadata is returned in response
headers: `X-Sample-Rate`, `X-Audio-Seconds`, `X-Wall-Seconds`, `X-RTF`, `X-Voice`, `X-Language`.

- **voice** — `M1`–`M5`, `F1`–`F5`, or a custom voice (see below).
- **language** — any of the 31 ISO codes from `GET /v1/languages` (`na` = unknown/fallback).
- **speed** — `0.5`–`2.0` (higher = faster).
- **total_steps** — diffusion denoising steps; more = higher quality, slower (default `8`).
- **format** — `wav` (native 44.1 kHz / 16-bit), `mp3`, `flac`, `opus`, `ogg`, or `pcm` (raw little-endian int16).

## Expression tags (laughter & emotion)

Supertonic-3 has no "emotion" parameter — non-verbal sounds and emotional cues are **inline tags
written directly inside `text`**. Embed the literal tag and it reaches the model unchanged:

```bash
curl -X POST http://localhost:8088/v1/speech \
  -H "Content-Type: application/json" \
  -d '{"text":"<laugh> <laugh> That was not what I expected. <laugh> <laugh>","voice":"F2"}' \
  --output laugh.wav
```

The 10 supported tags (also served by `GET /v1/expression-tags`, and clickable in the web tester):

| Tag | Tag | Tag | Tag | Tag |
| --- | --- | --- | --- | --- |
| `<laugh>` | `<breath>` | `<sigh>` | `<surprise>` | `<scream>` |
| `<throatclear>` | `<sad>` | `<angry>` | `<cough>` | `<yawn>` |

Recognition is best-effort — the tagged training data is mostly Korean / English / Japanese:

- `<laugh>` is by far the most reliable; `<angry>` and `<yawn>` are recognised poorly.
- Place a tag at the **start or end of a sentence**, and **repeat it 2–3×** if it gets ignored.
- The model may sometimes read a tag aloud or skip it instead of vocalizing it.
- For consistent emotional *tone* (vs. one-off sounds), prefer a different **voice** or a **custom
  voice** (see below) whose reference clip already carries the mood you want.

> Source: Supertonic-3 model card, [HF discussion #6](https://huggingface.co/Supertone/supertonic-3/discussions/6),
> and [GitHub issue #155](https://github.com/supertone-inc/supertonic/issues/155).

## Custom voices

Drop [Supertonic Voice Builder](https://huggingface.co/Supertone/supertonic-3) style files named
`<name>.json` into the `voices` directory inside the volume (`/models/voices`, set by `VOICES_DIR`).
They appear in `GET /v1/voices` and can be selected by `<name>`. To copy one into the running volume:

```bash
docker compose cp my_voice.json supertonic:/models/voices/my_voice.json
```

## Config

Edit [`config.yaml`](config.yaml) for model, voices directory, threading, and synthesis defaults.
Environment variables override every value:

```text
MODEL_NAME            # supertonic-3 (pinned; do not use supertonic / supertonic-2)
MODEL_DIR            # /models/supertonic-3  (snapshot location inside the volume)
VOICES_DIR           # /models/voices        (custom voice-style .json files)
INTRA_OP_THREADS     # onnxruntime intra-op threads (default: auto)
INTER_OP_THREADS     # onnxruntime inter-op threads (default: auto)
DEFAULT_VOICE        # M4
DEFAULT_LANGUAGE     # en
DEFAULT_SPEED        # 1.05
DEFAULT_TOTAL_STEPS  # 8
DEFAULT_FORMAT       # wav
STARTUP_SELF_TEST    # true
CONFIG_PATH          # /app/config.yaml
```

## GPU

The default image is CPU-only. For NVIDIA GPUs, swap `onnxruntime` for `onnxruntime-gpu` in
[`requirements.txt`](requirements.txt), set `SUPERTONIC_ONNX_PROVIDERS=CUDAExecutionProvider,CPUExecutionProvider`,
and add a `deploy.resources.reservations.devices` GPU reservation in `docker-compose.yml`.

## How model persistence works

`MODEL_DIR` pins the supertonic-3 snapshot to `/models/supertonic-3`, which lives on the
`supertonic-models` volume. On load, supertonic checks for the four ONNX modules
(`text_encoder`, `duration_predictor`, `vector_estimator`, `vocoder`) in that directory — if they are
present, the Hugging Face download is skipped. The volume outlives container restarts and rebuilds, so
the model is fetched exactly once.
