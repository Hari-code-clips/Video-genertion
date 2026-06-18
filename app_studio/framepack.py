"""FramePack backend for smooth long image->video (PRD Appendix C upgrade path).

FramePack (lllyasviel, HunyuanVideo backbone) generates long video in a single
coherent pass on low VRAM (~6 GB+), avoiding the identity drift of clip-chaining.
Used as the studio's animation stage when VIDEO_BACKEND=framepack.

All technical parameters are fixed here and never surfaced in the UI.
"""

from __future__ import annotations

from functools import lru_cache

TRANSFORMER_ID = "lllyasviel/FramePackI2V_HY"
BASE_ID = "hunyuanvideo-community/HunyuanVideo"
REDUX_ID = "lllyasviel/flux_redux_bfl"          # SigLIP image encoder for FramePack

NUM_INFERENCE_STEPS = 25
GUIDANCE_SCALE = 10.0
FPS = 30                                         # HunyuanVideo native frame rate


@lru_cache(maxsize=1)
def load_pipeline():
    import torch
    from diffusers import (
        HunyuanVideoFramepackPipeline,
        HunyuanVideoFramepackTransformer3DModel,
    )
    from transformers import SiglipImageProcessor, SiglipVisionModel

    transformer = HunyuanVideoFramepackTransformer3DModel.from_pretrained(
        TRANSFORMER_ID, torch_dtype=torch.bfloat16
    )
    feature_extractor = SiglipImageProcessor.from_pretrained(REDUX_ID, subfolder="feature_extractor")
    image_encoder = SiglipVisionModel.from_pretrained(
        REDUX_ID, subfolder="image_encoder", torch_dtype=torch.float16
    )
    pipe = HunyuanVideoFramepackPipeline.from_pretrained(
        BASE_ID, transformer=transformer, feature_extractor=feature_extractor,
        image_encoder=image_encoder, torch_dtype=torch.float16,
    )
    # low-VRAM recipe — fits a 16 GB T4 (and FramePack targets ~6 GB+)
    pipe.enable_sequential_cpu_offload()
    pipe.vae.enable_tiling()
    return pipe


def _round_frames(seconds: int) -> int:
    """FramePack frame count: 4k+1, at least 1 second."""
    n = max(FPS, seconds * FPS)
    return ((n - 1) // 4) * 4 + 1


def generate(image, prompt: str = "", seconds: int = 10, out_path: str = "out.mp4") -> str:
    """Smooth long image->video. Returns a video file path (~`seconds` long)."""
    import torch
    from diffusers.utils import export_to_video

    pipe = load_pipeline()
    image = image.convert("RGB").resize((640, 640))
    frames = pipe(
        image=image,
        prompt=prompt or "",
        height=640, width=640,
        num_frames=_round_frames(seconds),
        num_inference_steps=NUM_INFERENCE_STEPS,
        guidance_scale=GUIDANCE_SCALE,
        sampling_type="inverted_anti_drifting",   # FramePack's drift-resistant schedule
        generator=torch.Generator().manual_seed(0),
    ).frames[0]
    export_to_video(frames, out_path, fps=FPS)
    return out_path
