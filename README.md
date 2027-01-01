---
title: Practice Coach
emoji: 🎻
colorFrom: blue
colorTo: gray
sdk: gradio
sdk_version: 6.34.0
python_version: "3.12"
app_file: app.py
pinned: false
models:
  - MIT/ast-finetuned-audioset-10-10-0.4593
---

# Practice Coach

Film yourself playing an instrument. The app listens to the sound, watches your hands and posture, shows
what to improve and when it happened, then picks courses and builds a practice week from your results.

## Run it

You need Python 3.12 and ffmpeg. On Linux, also install `libegl1` and `libgles2`.

```bash
python -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
```

```bash
python app.py
```

The first automatic instrument detection downloads about 350 MB from Hugging Face.

## Put it on Hugging Face Spaces

Every push to `main` uploads the app to the Space through `.github/workflows/deploy-space.yml`. It needs a GitHub
Actions secret called `HF_TOKEN` that can write to the Space.

To upload to another Space by hand, sign in with `hf auth login`, then run:

```bash
hf upload YOUR_NAME/practice-coach . --repo-type space
```

The app runs on ZeroGPU. Only instrument detection uses the GPU, for a few seconds per video, and only when the
player doesn't choose an instrument. If a visitor has no GPU quota left, it runs on the CPU instead. ZeroGPU
supports specific Python and PyTorch versions, so check its documentation before raising either.

To turn on the written coach and the question box, add a secret called `HF_TOKEN` in the Space's settings. Use a
token that can call Inference Providers. On a public Space, every visitor uses that token's quota.

## The models

| Job | Model | Where it runs |
|---|---|---|
| Recognise the instrument | Audio Spectrogram Transformer (`LISTENER_MODEL`) | In the app |
| Write down the notes | Spotify Basic Pitch, ONNX | In the app |
| Track body and hands | MediaPipe Pose and Hand Landmarker | In the app |
| Explain results, answer questions | `openai/gpt-oss-20b` (`COACH_MODEL`) | Hugging Face Inference Providers |

The video never goes to the coach model. It gets only the text measurements and the player's question. Without
`HF_TOKEN` the app writes a simple summary itself.

## What is measured

- **Sound:** rhythm accuracy, tempo drift, tuning, evenness, dynamic range and tone steadiness. Add a MIDI file
  to check notes too.
- **Picture:** shoulder level, shoulder and neck tension, wrist angle, and finger curve for keyboards.
- **Both:** moments where the sound slipped while the hands or shoulders were tense.

Scores come from thresholds in `analyzer/instruments.py` and `analyzer/report.py`. They are practice heuristics
that have not been validated with teachers, so tune them with real players. Angles come from one camera and are
approximate. This is not medical advice.

## Change it

- Look and layout of the results: `ui.py`
- Courses: `data/courses.json`
- Instruments and thresholds: `analyzer/instruments.py`
- How courses are chosen: `analyzer/coach.py`

```bash
pip install pytest && pytest
```

The bundled Basic Pitch and MediaPipe models are Apache-2.0.
