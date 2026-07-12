---
title: VQwen QFormer Sludge Detector
emoji: 🥴
colorFrom: pink
colorTo: purple
sdk: gradio
sdk_version: 6.12.0
app_file: app.py
pinned: false
license: apache-2.0
models:
  - alpharomercoma/vqwen-qformer-tiktok-v2
  - openai/whisper-large-v3-turbo
  - openai/whisper-base
short_description: Detect TikTok-style "sludge" videos (multi-pane brain-rot)
---

# 🥴 VQwen-QFormer Sludge Detector

Gradio UI around [`alpharomercoma/vqwen-qformer-tiktok-v2`](https://huggingface.co/alpharomercoma/vqwen-qformer-tiktok-v2) — a tri-modal classifier built on EVA-CLIP-G/14 + Q-Former + Linear projector (frozen in stage 2) + Qwen3-4B (LoRA merged), with a Whisper transcript of the clip's audio concatenated into the prompt at inference time. Fine-tuned to identify TikTok-style **sludge**: videos stacking multiple unrelated feeds at once (the "brain-rot" layout).

## How it works

1. Upload a short video.
2. The audio is extracted with `ffmpeg` and transcribed by Whisper (`openai/whisper-large-v3-turbo` on ZeroGPU, `openai/whisper-base` on CPU).
3. One to three frames are sampled uniformly across the clip.
4. Each frame is passed to the model with the prompt `Audio transcript: <text>\n<image>\nIs this sludge content? Answer yes or no.` and the model emits a yes/no.
5. A majority vote across frames produces the final verdict.
6. Optional deep analysis adds per-frame **layout** and **description** outputs (each grounded in the audio transcript).

## Running on ZeroGPU

This Space is built for **ZeroGPU**: an NVIDIA RTX Pro 6000 (Blackwell) slice is requested on demand for each request and released when the run finishes. End-to-end is typically **~15-40s per video**, plus a short GPU queue.

How it uses ZeroGPU:

- The heavy entrypoint `analyze` is wrapped in **`@spaces.GPU`** with a per-request `duration` estimate (short jobs keep higher queue priority; deep / multi-frame runs get more head-room).
- Model weights load in `bfloat16` and are placed on `cuda` **at import time** — ZeroGPU's CUDA-emulation mode makes this work in the main process, and startup placement is the efficient path.
- Whisper is **lazy-loaded** on the first `Analyze` click (inside the GPU call, so a real GPU is available) to keep Space cold-start under HF's health-check budget.
- `do_sample=False`, `max_new_tokens=6` for the classification prompt; one frame per run by default.
- The audio transcript is truncated char-by-char to 600 characters — same as the training-time truncation in the canonical pipeline.

**Setup:** in the Space **Settings**, select **ZeroGPU** hardware (requires an HF PRO / Team / Enterprise plan). The code also runs unchanged on CPU — `@spaces.GPU` becomes a no-op and Whisper falls back to `whisper-base` — so local development needs no changes.

## Matching training-time ASR

The v2 model was trained on transcripts produced by Whisper-V3-Turbo (809M params, ~1.5 GB). On ZeroGPU this Space now uses that same model (`openai/whisper-large-v3-turbo`), so inference transcripts match training conditions. On plain CPU it falls back to the much smaller `whisper-base` (74M) to keep latency tolerable; for music-heavy or non-speech audio the smaller model is more prone to hallucinated repetition, which can dent prediction quality — another reason to run on ZeroGPU.
