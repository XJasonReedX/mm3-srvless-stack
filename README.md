# mm3-srvless-stack — MM3 on serverless (boot-copy pattern)

Serverless arm for MiniMax Music 3, mirroring the two proven patterns:
- **Pod arm:** `ghcr.io/xjasonreedx/mm3-stack:v1` (G1 smoke PASSED 2026-12-17)
- **This serverless arm:** direct diffusers handler (no ComfyUI), weights
  boot-copied from the network volume at worker start (nothing baked — same
  license discipline as comfy-serverless-audio-stack v8).

## Layout
- `Dockerfile` — python:3.11-slim + the exact verified pins from mm3-stack:v1
  (torch 2.15.0+cu132, diffusers `ef7ba9b21e62`, transformers 5.24.1) + `runpod`.
- `handler.py` — renders one job: caption + lyrics + duration + seed →
  wav written to `AUDIO_OFFLOAD_DIR` (network volume), returns a small path
  entry + md5 (bypasses the 10/20 MB payload caps).
- Model on the global volume: `mm3/` (same volume as YuE2 ckpts).

## Deploy
1. Push to GitHub → GH Actions builds free → image `ghcr.io/xjasonreedx/mm3-srvless-stack:v1`
2. Create serverless endpoint with the image, mount global volume
   `cmxpc6tee000007jqaqhr7mw8`, env: `AUDIO_OFFLOAD_DIR=/runpod-volume/outputs`,
   max-workers 2, scales to zero.
3. G1 smoke: one short take (~30 s duration), verify md5 + duration, stop.
   Traps: stale-worker recycling after any image swap (scale 0 then 1);
   watch the planner phase — flat ~77 W for minutes is NORMAL.
