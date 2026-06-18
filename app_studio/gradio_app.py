"""Studio demo (PRD Appendix C): prompt -> image -> video, or animate your own image.

UI stays minimal per the companion-app rule: a prompt, an optional image upload, a
length choice, and Generate. No model/step/guidance knobs.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import gradio as gr

from pipeline import animate, chunks_for_seconds, prompt_to_video, text_to_image


def make_theme():
    return gr.themes.Soft(
        primary_hue=gr.themes.colors.indigo,
        neutral_hue=gr.themes.colors.slate,
        font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"],
    ).set(body_background_fill="#fbfbfc", block_radius="6px")


def run(prompt, image, length):
    out = str(Path(tempfile.mkdtemp()) / "out.mp4")
    seconds = {"~6s": 6, "~10s": 10, "~20s": 20, "~30s": 30}[length]
    if image is not None:
        return image, animate(image.convert("RGB"), prompt or "",
                              chunks=chunks_for_seconds(seconds), seconds=seconds, out_path=out)
    if not prompt or not prompt.strip():
        raise gr.Error("Type a prompt, or upload an image to animate.")
    return prompt_to_video(prompt.strip(), seconds=seconds, out_path=out)


with gr.Blocks(theme=make_theme(), title="Studio — Prompt → Image → Video") as demo:
    gr.Markdown(
        "# Studio\nType a prompt and get an image *and* a video — or upload your own "
        "image to animate. Longer clips are stitched from shorter ones."
    )
    with gr.Row():
        with gr.Column():
            prompt = gr.Textbox(label="Prompt", lines=2,
                                placeholder="a paper boat drifting down a rain-soaked street…")
            image_in = gr.Image(label="Or animate your image (optional)", type="pil", height=200)
            length = gr.Radio(["~6s", "~10s", "~20s", "~30s"],
                              value="~10s", label="Length")
            run_btn = gr.Button("Generate", variant="primary")
        with gr.Column():
            image_out = gr.Image(label="Keyframe", height=260)
            video_out = gr.Video(label="Video", height=300)
    run_btn.click(run, [prompt, image_in, length], [image_out, video_out])


if __name__ == "__main__":
    demo.launch()
