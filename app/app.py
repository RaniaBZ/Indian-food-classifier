"""Gradio demo: upload a photo of an Indian dish, get the top 3 guesses.

    CKPT=runs/finetune/best.pt python app/app.py
Says "not sure" when the top probability is below the threshold instead of guessing.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import gradio as gr  # noqa: E402

from foodclf.predict import load_checkpoint, predict_probs, top_k  # noqa: E402

CKPT = os.environ.get("CKPT", "model/best.pt")
THRESHOLD = float(os.environ.get("THRESHOLD", "0.6"))
model, NAMES = load_checkpoint(CKPT)


def classify(image):
    if image is None:
        return {}, ""
    res = top_k(predict_probs(model, [image])[0], NAMES, k=3, threshold=THRESHOLD)
    scores = {t["dish"]: t["probability"] for t in res["top"]}
    note = "" if res["confident"] else f"Not sure (top probability below {THRESHOLD:.0%}). Try a closer, well-lit photo."
    return scores, note


demo = gr.Interface(
    classify,
    gr.Image(type="pil", label="Photo of a dish"),
    [gr.Label(num_top_classes=3, label="Top guesses"), gr.Markdown()],
    title="Indian food classifier",
    description=f"Fine-tuned image model for {len(NAMES)} dishes: " + ", ".join(NAMES) + ". Anything else will get a wrong answer, so check the confidence.",
)

if __name__ == "__main__":
    demo.launch()
