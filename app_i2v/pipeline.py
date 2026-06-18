"""CogVideoX-5b image->video pipeline (PRD Appendix A).

Wraps the pretrained `THUDM/CogVideoX-5b-I2V` via diffusers with the T4-fitting
recipe: bf16 + sequential CPU offload + VAE tiling/slicing. All technical
parameters are fixed here and never surfaced in the UI.
"""

from __future__ import annotations

from functools import lru_cache

# Fixed, sensible defaults — deliberately not exposed in the UI (PRD hard req).
MODEL_ID = "THUDM/CogVideoX-5b-I2V"
NUM_INFERENCE_STEPS = 50
NUM_FRAMES = 49
GUIDANCE_SCALE = 6.0
FPS = 8


@lru_cache(maxsize=1)
def load_pipeline():
    import torch
    from diffusers import CogVideoXImageToVideoPipeline

    pipe = CogVideoXImageToVideoPipeline.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16)
    pipe.enable_sequential_cpu_offload()    # brings the 5B model onto a 16 GB T4
    pipe.vae.enable_tiling()
    pipe.vae.enable_slicing()
    return pipe


def generate(image, prompt: str = "", out_path: str = "out.mp4") -> str:
    """Animate `image` (PIL) with an optional prompt. Returns a video file path."""
    import torch
    from diffusers.utils import export_to_video

    pipe = load_pipeline()
    image = image.convert("RGB")
    frames = pipe(
        image=image,
        prompt=prompt or "",
        num_inference_steps=NUM_INFERENCE_STEPS,
        num_frames=NUM_FRAMES,
        guidance_scale=GUIDANCE_SCALE,
        generator=torch.Generator().manual_seed(0),
    ).frames[0]
    export_to_video(frames, out_path, fps=FPS)
    return out_path
