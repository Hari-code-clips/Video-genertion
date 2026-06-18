"""Image->video demo (PRD Appendix A). Hard UI rule: only an image upload + an
optional prompt + Generate -> video. No steps/guidance/seed/fps/resolution knobs.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import gradio as gr

from pipeline import generate


def make_theme():
    return gr.themes.Soft(
        primary_hue=gr.themes.colors.indigo,
        neutral_hue=gr.themes.colors.slate,
        font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"],
    ).set(body_background_fill="#fbfbfc", block_radius="6px")


def run(image, prompt):
    if image is None:
        raise gr.Error("Upload an image to animate.")
    out = str(Path(tempfile.mkdtemp()) / "out.mp4")
    return generate(image, prompt or "", out)


with gr.Blocks(theme=make_theme(), title="Image → Video") as demo:
    gr.Markdown("# Image → Video\nUpload an image. Add a prompt if you like. Get a short clip.")
    with gr.Row():
        with gr.Column():
            image = gr.Image(label="Image", type="pil", height=320)
            prompt = gr.Textbox(label="Prompt (optional)", placeholder="describe the motion…")
            run_btn = gr.Button("Generate", variant="primary")
        video = gr.Video(label="Result", height=360)
    run_btn.click(run, [image, prompt], video)


if __name__ == "__main__":
    demo.launch()
