"""Text->video demo (PRD Appendix B). Hard UI rule: only a prompt box + Generate
-> video. No steps/guidance/seed/fps/resolution knobs."""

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


def run(prompt):
    if not prompt or not prompt.strip():
        raise gr.Error("Type a prompt to generate a video.")
    out = str(Path(tempfile.mkdtemp()) / "out.mp4")
    return generate(prompt.strip(), out)


with gr.Blocks(theme=make_theme(), title="Text → Video") as demo:
    gr.Markdown("# Text → Video\nDescribe a scene. Get a short clip.")
    with gr.Row():
        with gr.Column():
            prompt = gr.Textbox(label="Prompt", lines=3,
                                placeholder="a panda surfing a wave at sunset…")
            run_btn = gr.Button("Generate", variant="primary")
        video = gr.Video(label="Result", height=360)
    run_btn.click(run, prompt, video)


if __name__ == "__main__":
    demo.launch()
