"""MM3 serverless handler — direct diffusers render, no ComfyUI.

Pattern mirrors the proven pod chain (mm3_retest_driver.py RENDER_SCRIPT,
verified 2026-12-17 on pod 1mvktykmvebpl7) and the serverless offload rule
from comfy-serverless-audio-stack v7/v8: outputs go to AUDIO_OFFLOAD_DIR
(network volume) and the job returns a small path entry — never inline audio
(the 10/20 MB payload caps).

Job input:
  caption        str  (Structured Caption, 3 headings, 250-450 words)
  lyrics         str  (official tag set only)
  audio_duration float (UPPER BOUND; model stops when lyrics run out)
  seed           int
  filename       str  (optional, base name for the output file)
Returns: {"audio_file": "/runpod-volume/outputs/<name>.wav",
          "md5": ..., "duration_s": ..., "wall_s": ...}
"""
import hashlib
import os
import time

import numpy as np
import runpod
import soundfile as sf
import torch

OFFLOAD_DIR = os.environ.get("AUDIO_OFFLOAD_DIR", "/runpod-volume/outputs")
# Boot-copy: model weights stay on the network volume (license-safe; nothing
# MM3 is baked into this image). Copy to container disk once per cold worker
# so weight reads hit local NVMe. Marker file = copy already done.
SRC = os.environ.get("MM3_MODEL_SRC", "/runpod-volume/mm3")
DST = os.environ.get("MM3_MODEL_DST", "/root/mm3")

_state = {"pipe": None, "sr": None}


def _boot_copy():
    if os.path.isdir(DST) and os.path.exists(os.path.join(DST, ".bootcopy_done")):
        return "already present"
    if not os.path.isdir(SRC):
        return f"WARNING: {SRC} not found — volume unmounted? (render will fail)"
    import shutil

    t0 = time.time()
    shutil.copytree(SRC, DST, dirs_exist_ok=True)
    open(os.path.join(DST, ".bootcopy_done"), "w").write("ok\n")
    return f"copied {SRC} -> {DST} in {time.time() - t0:.0f}s"


def _load():
    if _state["pipe"] is not None:
        return
    from diffusers import ComponentsManager, ModularPipeline

    manager = ComponentsManager()
    manager.enable_auto_cpu_offload(device="cuda")
    pipe = ModularPipeline.from_pretrained(DST, components_manager=manager)
    pipe.load_components(dtype=torch.bfloat16)
    # auto-offload streams weights per layer: device receipts = CUDA matmul,
    # NOT parameter placement (the pod lesson — placement assert falsely
    # reports 'cpu')
    a = torch.ones(512, 512, device="cuda")
    assert float((a @ a).sum()) == 512**3, "CUDA matmul wrong"
    _state["pipe"] = pipe
    _state["sr"] = int(pipe.sampling_rate)


def handler(job):
    t_all = time.time()
    inp = job.get("input") or {}
    for field in ("caption", "lyrics", "audio_duration", "seed"):
        if field not in inp:
            return {"error": f"missing input field: {field}"}
    copy_msg = _boot_copy()
    t0 = time.time()
    _load()
    load_s = time.time() - t0

    pipe, sr = _state["pipe"], _state["sr"]
    seed = int(inp["seed"])
    t1 = time.time()
    audio = pipe(
        prompt=inp["caption"],
        lyrics=inp["lyrics"],
        audio_duration=float(inp["audio_duration"]),
        generator=torch.Generator("cuda").manual_seed(seed),
        output="audios",
    )[0]
    arr = audio if isinstance(audio, np.ndarray) else audio.detach().float().cpu().numpy()
    if arr.ndim == 3:
        arr = arr[0]
    if arr.shape[0] < arr.shape[-1]:
        arr = arr.T

    os.makedirs(OFFLOAD_DIR, exist_ok=True)
    name = inp.get("filename") or f"mm3_srv_s{seed}_{int(time.time())}"
    out = os.path.join(OFFLOAD_DIR, f"{name}.wav")
    sf.write(out, arr, sr)
    md5 = hashlib.md5(open(out, "rb").read()).hexdigest()
    result = {
        "audio_file": out,
        "md5": md5,
        "duration_s": round(arr.shape[0] / sr, 1),
        "sample_rate": sr,
        "wall_s": round(time.time() - t1, 1),
        "load_s": round(load_s, 1),
        "boot_copy": copy_msg,
        "total_s": round(time.time() - t_all, 1),
    }
    print("MM3_HANDLER_DONE", result, flush=True)
    return result


runpod.serverless.start({"handler": handler})
