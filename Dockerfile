# MM3 serverless stack v1: direct diffusers handler (NO ComfyUI) + volume
# boot-copy of the MM3 weights (nothing MM3 is baked — license-safe).
# Pins copied from the VERIFIED pod image ghcr.io/xjasonreedx/mm3-stack:v1
# (third G1 smoke passed 2026-12-17; the diffusers pin ef7ba9b21e62 is the
# fix for the 'NoneType has no dtype' crash — do not "upgrade" it blindly).
FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends git curl \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir torch==2.15.0+cu132 \
    --index-url https://download.pytorch.org/whl/cu132

RUN pip install --no-cache-dir \
    https://github.com/huggingface/diffusers/archive/ef7ba9b21e62.zip

RUN pip install --no-cache-dir transformers==5.24.1 accelerate soundfile numpy runpod

# import smoke inside the build (no GPU here; CUDA verified in handler _load)
RUN python -c "import torch, diffusers, transformers, runpod, soundfile, numpy; \
print('MM3_SRVLESS_STACK_OK', torch.__version__, diffusers.__version__, transformers.__version__)"

COPY handler.py /handler.py

CMD ["python", "-u", "/handler.py"]
