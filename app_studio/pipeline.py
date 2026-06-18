"""Unified open-source studio (PRD Appendix C): prompt -> image -> video, free T4.

Stage 1 (text->image): FLUX.1-schnell (Apache-2.0) makes a high-quality still.
Stage 2 (image->video): CogVideoX-5b-I2V animates it. Optional clip-chaining
extends toward ~30s by feeding each clip's last frame into the next (open + T4,
with some identity drift over the duration — native open clips are ~6s).

Stages load on demand and the previous stage is freed before the next, so the
12B image model and the 5B video model never sit in T4 memory at once.
"""

from __future__ import annotations

import os

# Animation backend: "cogvideox" (chain ~6s chunks) or "framepack" (smooth long
# video in one pass, no chaining drift — PRD Appendix C upgrade path).
VIDEO_BACKEND = os.environ.get("VIDEO_BACKEND", "cogvideox")

NUM_INFERENCE_STEPS = 50
NUM_FRAMES = 49            # ~6s at 8fps per chunk
GUIDANCE_SCALE = 6.0
FPS = 8
FLUX_ID = "black-forest-labs/FLUX.1-schnell"
COG_ID = "THUDM/CogVideoX-5b-I2V"

_state: dict = {}


def _free():
    import gc
    import torch
    _state.clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def text_to_image(prompt: str, seed: int = 0):
    """FLUX.1-schnell prompt -> PIL image (frees any prior stage first)."""
    import torch
    from diffusers import FluxPipeline

    _free()
    pipe = FluxPipeline.from_pretrained(FLUX_ID, torch_dtype=torch.bfloat16)
    pipe.enable_sequential_cpu_offload()
    pipe.vae.enable_tiling(); pipe.vae.enable_slicing()
    img = pipe(prompt, guidance_scale=0.0, num_inference_steps=4,
               max_sequence_length=256, width=1024, height=1024,
               generator=torch.Generator("cpu").manual_seed(seed)).images[0]
    _free()
    return img


def _cog():
    import torch
    from diffusers import CogVideoXImageToVideoPipeline
    if "cog" not in _state:
        pipe = CogVideoXImageToVideoPipeline.from_pretrained(COG_ID, torch_dtype=torch.bfloat16)
        pipe.enable_sequential_cpu_offload()
        pipe.vae.enable_tiling(); pipe.vae.enable_slicing()
        _state["cog"] = pipe
    return _state["cog"]


def animate(image, prompt: str = "", chunks: int = 1, seconds: int | None = None,
            out_path: str = "out.mp4") -> str:
    """Animate a PIL image into video.

    backend "framepack": one smooth long pass (no chaining drift).
    backend "cogvideox": chain ~6s chunks; if `seconds` is given, trim to it exactly.
    """
    if VIDEO_BACKEND == "framepack":
        import framepack
        _free()
        return framepack.generate(image, prompt, seconds=seconds or 10, out_path=out_path)

    import torch
    from diffusers.utils import export_to_video

    pipe = _cog()
    frames: list = []
    cur = image.convert("RGB").resize((720, 480))
    for _ in range(max(1, chunks)):
        out = pipe(image=cur, prompt=prompt or "",
                   num_inference_steps=NUM_INFERENCE_STEPS, num_frames=NUM_FRAMES,
                   guidance_scale=GUIDANCE_SCALE,
                   generator=torch.Generator().manual_seed(0)).frames[0]
        frames.extend(out if not frames else out[1:])   # avoid duplicate seam frame
        cur = out[-1]                                    # chain: last frame -> next start
    if seconds is not None:
        frames = frames[: seconds * FPS]                 # trim to exact target duration
    export_to_video(frames, out_path, fps=FPS)
    _free()
    return out_path


def chunks_for_seconds(seconds: int) -> int:
    """How many CogVideoX chunks to chain so the result is >= the target duration.
    Chunk 1 = NUM_FRAMES frames; each subsequent adds NUM_FRAMES-1 (seam deduped)."""
    import math
    need = seconds * FPS
    return max(1, 1 + math.ceil(max(0, need - NUM_FRAMES) / (NUM_FRAMES - 1)))


def prompt_to_video(prompt: str, seconds: int = 10, out_path: str = "out.mp4"):
    """Full pipeline: prompt -> image -> video. Returns (image, video_path)."""
    img = text_to_image(prompt)
    video = animate(img, prompt, chunks=chunks_for_seconds(seconds), seconds=seconds,
                    out_path=out_path)
    return img, video
