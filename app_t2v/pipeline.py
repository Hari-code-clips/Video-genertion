"""CogVideoX-5b text->video pipeline (PRD Appendix B).

Wraps pretrained `THUDM/CogVideoX-5b` via diffusers with the same T4-fitting
recipe as Appendix A. Free-form prompt -> video; all knobs fixed internally.
"""

from __future__ import annotations

from functools import lru_cache

MODEL_ID = "THUDM/CogVideoX-5b"
NUM_INFERENCE_STEPS = 50
NUM_FRAMES = 49
GUIDANCE_SCALE = 6.0
FPS = 8


@lru_cache(maxsize=1)
def load_pipeline():
    import torch
    from diffusers import CogVideoXPipeline

    pipe = CogVideoXPipeline.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16)
    pipe.enable_sequential_cpu_offload()
    pipe.vae.enable_tiling()
    pipe.vae.enable_slicing()
    return pipe


def generate(prompt: str, out_path: str = "out.mp4") -> str:
    """Free-form prompt -> video file path."""
    import torch
    from diffusers.utils import export_to_video

    pipe = load_pipeline()
    frames = pipe(
        prompt=prompt,
        num_inference_steps=NUM_INFERENCE_STEPS,
        num_frames=NUM_FRAMES,
        guidance_scale=GUIDANCE_SCALE,
        generator=torch.Generator().manual_seed(0),
    ).frames[0]
    export_to_video(frames, out_path, fps=FPS)
    return out_path
