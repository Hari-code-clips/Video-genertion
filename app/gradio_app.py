"""Gradio demo for the from-scratch VideoDiT (PRD §8 Phase 3).

Modes in one UI: pick a digit (class->video), type a templated prompt
(text->video), and/or supply a start image (image->video) — combinable. Output
is an animated GIF plus the still frames.

    python app/gradio_app.py --config config/small.yaml --ckpt runs/small/latest.pt

Honest scope: prompts use the closed templated grammar (a digit + a compass
direction, e.g. "a seven moving up-left"), not free-form prose.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import gradio as gr  # noqa: E402

from src.sample import VideoDiTSampler  # noqa: E402
from src.utils.config import load_config  # noqa: E402
from src.utils.viz import save_clip_grid, save_gif  # noqa: E402


# --- restrained theme (Hallmark: deliberate tokens, one cool accent) --------
def make_theme() -> "gr.Theme":
    return gr.themes.Soft(
        primary_hue=gr.themes.colors.indigo,
        neutral_hue=gr.themes.colors.slate,
        font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"],
        font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "monospace"],
    ).set(
        body_background_fill="#fbfbfc",
        block_radius="6px",
        button_primary_background_fill="*primary_600",
        button_primary_background_fill_hover="*primary_700",
    )


EXAMPLE_PROMPTS = [
    "a three moving up",
    "a seven moving quickly up-left",
    "an eight moving slowly right, bouncing",
    "a zero moving down-right",
]


def build_demo(sampler: VideoDiTSampler) -> "gr.Blocks":
    has_text = sampler.text_enc is not None
    has_frame = sampler.cfg.model.get("use_frame_cond", True)

    def generate(digit, prompt, start_image, w_class, w_text, w_frame, steps, seed):
        digit_val = None if digit in (None, "—") else int(digit)
        prompt_val = prompt.strip() if (prompt and has_text) else None
        start = None
        if start_image is not None and has_frame:
            import numpy as np
            import torch.nn.functional as F
            img = np.asarray(start_image).astype("float32")
            if img.ndim == 3:
                img = img.mean(-1)
            H = sampler.cfg.data.resolution
            t = torch.from_numpy(img)[None, None] / 255.0
            t = F.interpolate(t, size=(H, H), mode="bilinear", align_corners=False)
            start = t[0, 0] * 2 - 1

        clip = sampler.generate_video(
            digit=digit_val, prompt=prompt_val, start_frame=start,
            w_class=w_class, w_text=w_text, w_frame=w_frame,
            steps=int(steps), seed=int(seed),
        )
        gif_path = Path(tempfile.mkdtemp()) / "out.gif"
        png_path = gif_path.with_suffix(".png")
        save_gif(clip, gif_path)
        save_clip_grid(clip[None], png_path)
        return str(gif_path), str(png_path)

    with gr.Blocks(theme=make_theme(), title="VideoDiT — Moving MNIST") as demo:
        gr.Markdown(
            "# VideoDiT\n"
            "A from-scratch video diffusion transformer trained on Moving MNIST. "
            "Pick a digit, type a templated prompt, or hand it a start frame — and watch it move."
        )
        with gr.Row():
            with gr.Column(scale=2):
                digit = gr.Dropdown(
                    ["—"] + [str(i) for i in range(10)], value="—", label="Digit (class)",
                    info="Steer by class label, or leave blank and let the prompt carry it.",
                )
                prompt = gr.Textbox(
                    label="Prompt", placeholder="a seven moving up-left",
                    info="Closed grammar: a digit + a compass direction (+ slow/quick, bouncing).",
                    visible=has_text,
                )
                if has_text:
                    gr.Examples(EXAMPLE_PROMPTS, inputs=prompt, label="Try")
                start_image = gr.Image(
                    label="Start frame (optional)", type="numpy", image_mode="L",
                    height=160, visible=has_frame,
                )
                run = gr.Button("Generate", variant="primary")
                with gr.Accordion("Advanced", open=False):
                    w_class = gr.Slider(0, 6, value=2.0, step=0.5, label="Class guidance")
                    w_text = gr.Slider(0, 8, value=4.0, step=0.5, label="Text guidance", visible=has_text)
                    w_frame = gr.Slider(0, 6, value=2.0, step=0.5, label="Frame guidance", visible=has_frame)
                    steps = gr.Slider(20, 250, value=sampler.cfg.diffusion.sampler_steps,
                                      step=10, label="Sampler steps")
                    seed = gr.Number(value=0, label="Seed", precision=0)
            with gr.Column(scale=3):
                out_gif = gr.Image(label="Generated clip", height=280)
                out_grid = gr.Image(label="Frames", height=160)

        run.click(
            generate,
            [digit, prompt, start_image, w_class, w_text, w_frame, steps, seed],
            [out_gif, out_grid],
        )
    return demo


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config)
    sampler = VideoDiTSampler(cfg, args.ckpt)
    build_demo(sampler).launch(share=args.share)


if __name__ == "__main__":
    main()
