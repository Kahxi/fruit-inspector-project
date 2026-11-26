"""Gradio web app - Fruit Inspector (Task 3).

    python app.py        ->  http://127.0.0.1:7860

The manager uploads a photo and either types a request ("is this apple rotten?",
"denoise this", "how far is it?") or picks a mode. ``inspector.route_intent`` decides which
tool to run; results (visualisations + numbers) are shown on the right.
"""

import cv2
import gradio as gr
import inspector as I

MODES = ["Auto (from my request)"] + [
    I.LABELS[k] for k in ("classify", "measure", "edges", "filter", "frequency", "features", "calibrate", "inspect")
]


def _read(path):
    return None if path is None else cv2.imread(path)


def run(text, mode, image_path, image2_path, calib_paths):
    img, img2 = _read(image_path), _read(image2_path)
    calib = [cv2.imread(p if isinstance(p, str) else p.name, cv2.IMREAD_GRAYSCALE) for p in (calib_paths or [])]
    gallery, md, tool = I.handle_request(text, mode, img, img2, [c for c in calib if c is not None])
    return gallery, md, f"Tool executed: {I.LABELS[tool]}"


with gr.Blocks(title="Fruit Inspector") as demo:
    gr.Markdown(
        "# Fruit Inspector - visual inspection assistant\nUpload a photo, then type what you need "
        "(e.g. *is this fruit rotten?*, *remove noise*, *show edges*, *match features*, "
        "*calibrate my camera*) or choose a mode."
    )
    with gr.Row():
        with gr.Column(scale=1):
            img = gr.Image(type="filepath", label="Photo to inspect")
            text = gr.Textbox(label="Your request", placeholder="e.g. Is this banana still good?")
            mode = gr.Dropdown(MODES, value=MODES[0], label="Mode")
            with gr.Accordion("Optional inputs", open=False):
                img2 = gr.Image(type="filepath", label="Second view (feature matching)")
                calib = gr.File(
                    file_count="multiple",
                    file_types=["image"],
                    label="Checkerboard photos (9x6 inner corners, >=3). Empty = demo set",
                )
            btn = gr.Button("Run", variant="primary")
        with gr.Column(scale=2):
            status = gr.Markdown()
            out_md = gr.Markdown()
            gallery = gr.Gallery(label="Visual results", columns=3, height="auto")
    btn.click(run, [text, mode, img, img2, calib], [gallery, out_md, status])
    text.submit(run, [text, mode, img, img2, calib], [gallery, out_md, status])

if __name__ == "__main__":
    demo.launch()
