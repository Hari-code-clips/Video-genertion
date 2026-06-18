"""Text->image demo (PRD Appendix C). UI: only a prompt box + Generate -> image."""

from __future__ import annotations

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
        raise gr.Error("Type a prompt to generate an image.")
    return generate(prompt.strip())


with gr.Blocks(theme=make_theme(), title="Text → Image") as demo:
    gr.Markdown("# Text → Image\nDescribe something. Get an image.")
    with gr.Row():
        with gr.Column():
            prompt = gr.Textbox(label="Prompt", lines=3,
                                placeholder="a lighthouse at dusk, soft fog, painterly…")
            run_btn = gr.Button("Generate", variant="primary")
        image = gr.Image(label="Result", height=420)
    run_btn.click(run, prompt, image)


if __name__ == "__main__":
    demo.launch()
