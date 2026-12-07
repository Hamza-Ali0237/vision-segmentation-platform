"""
Local demo: upload a chest X-ray, see the predicted lung mask.

Usage:
    pip install -r requirements.txt -r requirements-demo.txt
    python demo/app.py --checkpoint outputs/models/best_unet.pth
"""

import argparse
import sys
from pathlib import Path

import gradio as gr
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from inference.inference import IMAGE_SIZE, predict_fn  # noqa: E402
from src.scripts.protocols import load_checkpoint, resolve_device  # noqa: E402
from src.scripts.visualize import overlay  # noqa: E402

DISCLAIMER = (
    "**Research demo only. Not a medical device and not a clinical tool.** "
    "Do not use it for diagnosis or any medical decision. "
    "The model outlines lungs; it does not detect tuberculosis or any other disease."
)


def build_demo(model):
    def segment(image):
        if image is None:
            return None, None
        image = image.convert("RGB")
        image.thumbnail((1024, 1024))
        mask = predict_fn(image, model)["mask"].astype(np.uint8) * 255
        mask = Image.fromarray(mask).resize(image.size, Image.NEAREST)
        return mask, overlay(image, np.array(mask) > 0)

    return gr.Interface(
        fn=segment,
        inputs=gr.Image(type="pil", label="Chest X-ray"),
        outputs=[gr.Image(label="Predicted lung mask"), gr.Image(label="Overlay")],
        title="Lung segmentation on chest X-rays",
        description=DISCLAIMER,
        flagging_mode="never",
        analytics_enabled=False,
    )


def main():
    parser = argparse.ArgumentParser(description="Gradio demo")
    parser.add_argument("--checkpoint", required=True, help="checkpoint written by train.py")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    model, state = load_checkpoint(args.checkpoint, "cpu")
    if state["config"]["data"]["image_size"] != IMAGE_SIZE:
        raise SystemExit(f"set IMAGE_SIZE={state['config']['data']['image_size']} for this checkpoint")
    model.to(resolve_device(args.device, state["arch"]))
    build_demo(model).launch(server_port=args.port)


if __name__ == "__main__":
    main()
