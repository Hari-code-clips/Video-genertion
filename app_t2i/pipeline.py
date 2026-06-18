"""Open-source text->image pipeline (PRD Appendix C).

Default: FLUX.1-schnell (black-forest-labs) — Apache-2.0, top open-source quality,
4-step. Runs on a free 16 GB T4 via sequential CPU offload. Set MODEL='sdxl' for a
lighter, faster T4 alternative (Stable Diffusion XL, OpenRAIL++).

All technical parameters are fixed here and never surfaced in the UI.
"""

from __future__ import annotations

import os
from functools import lru_cache

MODEL = os.environ.get("T2I_MODEL", "flux")     # "flux" | "sdxl"

# Fixed defaults — deliberately not exposed in the UI.
FLUX_ID = "black-forest-labs/FLUX.1-schnell"
FLUX_STEPS = 4
SDXL_ID = "stabilityai/stable-diffusion-xl-base-1.0"
SDXL_STEPS = 30
WIDTH = HEIGHT = 1024


@lru_cache(maxsize=1)
def load_pipeline():
    import torch

    if MODEL == "sdxl":
        from diffusers import StableDiffusionXLPipeline
        pipe = StableDiffusionXLPipeline.from_pretrained(
            SDXL_ID, torch_dtype=torch.float16, variant="fp16", use_safetensors=True
        )
        pipe.enable_model_cpu_offload()
        return pipe

    from diffusers import FluxPipeline
    pipe = FluxPipeline.from_pretrained(FLUX_ID, torch_dtype=torch.bfloat16)
    pipe.enable_sequential_cpu_offload()         # streams layers -> fits 16 GB T4
    pipe.vae.enable_tiling()
    pipe.vae.enable_slicing()
    return pipe


def generate(prompt: str, seed: int = 0):
    """Prompt -> PIL image."""
    import torch

    pipe = load_pipeline()
    g = torch.Generator("cpu").manual_seed(seed)
    if MODEL == "sdxl":
        return pipe(prompt, num_inference_steps=SDXL_STEPS, width=WIDTH, height=HEIGHT,
                    generator=g).images[0]
    return pipe(prompt, guidance_scale=0.0, num_inference_steps=FLUX_STEPS,
                max_sequence_length=256, width=WIDTH, height=HEIGHT, generator=g).images[0]
