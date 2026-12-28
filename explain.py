#!/usr/bin/env python3
"""Explain one chest X-ray prediction with Grad-CAM.

Usage:
    python explain.py path/to/xray.jpg
    python explain.py path/to/xray.jpg --out overlay.png --json explanation.json

Prints a structured plain-language explanation (prediction, confidence,
where the model focused, limitations) and saves a side-by-side image:
the radiograph next to its Grad-CAM overlay for the predicted class.

Requires models/head.npz, produced by train.py (model weights are
gitignored, so run train.py first on a fresh clone).

This is a research/education model, not a diagnostic device. Its output
must never be used to decide whether someone has pneumonia.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
from PIL import Image, ImageDraw

from src.data import CLASSES
from src.model import (
    GradCAM,
    binary_head_to_two_logits,
    build_backbone,
    cam_focus_summary,
)

ROOT = os.path.dirname(os.path.abspath(__file__))
HEAD_PATH = os.path.join(ROOT, "models", "head.npz")

LIMITATIONS = [
    "Not a diagnosis: this model was trained for research and education "
    "only and has had no clinical validation or regulatory approval.",
    "It was trained on paediatric chest X-rays (children aged 1-5) from a "
    "single hospital in Guangzhou, China. Performance on adults, other "
    "hospitals, scanners or populations is unproven.",
    "It only ever chooses between 'normal' and 'pneumonia'. Shown another "
    "condition (tuberculosis, COVID-19, a tumour, a rotated or non-chest "
    "image), it will still pick one of the two, possibly confidently.",
    "The Grad-CAM heatmap shows which regions most increased the model's "
    "score. It is a sanity check on where the model looked, not proof that "
    "it reasoned like a clinician, and it can highlight shortcut cues "
    "(image borders, markers, positioning) instead of lung findings.",
    "The stated confidence is the model's own probability estimate. The "
    "model is known to be overconfident on some images, including some it "
    "gets wrong, so a high percentage is not a guarantee.",
    "The training data carries no official patient identifiers; evaluation "
    "grouped images by a filename-derived patient proxy, which cannot "
    "catch a child appearing under two different numbers, so reported "
    "test metrics may still be somewhat optimistic.",
]


def load_head(path=HEAD_PATH):
    if not os.path.exists(path):
        sys.exit(
            f"Model head not found at {path}.\n"
            "Run `python train.py` first (it trains the head and writes "
            "models/head.npz; weights are gitignored)."
        )
    z = np.load(path)
    # Fold the feature scaler into the head so Grad-CAM sees the exact
    # classifier: logit = w.((f-mu)/sigma)+b = (w/sigma).f + (b - sum(w*mu/sigma))
    w = z["coef"] / z["scaler_scale"]
    b = float(z["intercept"][0]
              - np.sum(z["coef"] * z["scaler_mean"] / z["scaler_scale"]))
    threshold = float(z["threshold"][0]) if "threshold" in z else 0.5
    return w, b, threshold


def overlay_image(image: Image.Image, cam: np.ndarray) -> Image.Image:
    """Side-by-side radiograph | Grad-CAM overlay, with labels."""
    base = image.convert("RGB")
    heat = Image.fromarray(_jet(cam)).resize(base.size, Image.BILINEAR)
    blended = Image.blend(base, heat, alpha=0.45)
    label_h = 28
    canvas = Image.new("RGB", (base.width * 2 + 8, base.height + label_h),
                       "white")
    canvas.paste(base, (0, label_h))
    canvas.paste(blended, (base.width + 8, label_h))
    draw = ImageDraw.Draw(canvas)
    draw.text((6, 8), "Chest X-ray (as supplied)", fill="black")
    draw.text((base.width + 14, 8),
              "Grad-CAM overlay (warm = stronger influence on prediction)",
              fill="black")
    return canvas


def _jet(cam: np.ndarray) -> np.ndarray:
    """Small jet-colormap lookup so explain.py needs no matplotlib."""
    x = np.clip(cam, 0, 1)
    r = np.clip(1.5 - np.abs(4 * x - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * x - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * x - 1), 0, 1)
    return (np.stack([r, g, b], axis=-1) * 255).astype(np.uint8)


def explain(image_path: str, out_path: str | None = None) -> dict:
    image = Image.open(image_path).convert("L")
    w, b, threshold = load_head()
    weight2, bias2 = binary_head_to_two_logits(w, b)
    cam = GradCAM(build_backbone(), weight2, bias2)
    probs, cam_map, used = cam(image)
    p_pneumonia = float(probs[1])
    predicted = CLASSES[1] if p_pneumonia >= threshold else CLASSES[0]
    confidence = p_pneumonia if predicted == "pneumonia" else 1 - p_pneumonia
    focus = cam_focus_summary(cam_map)

    if out_path is None:
        stem = os.path.splitext(os.path.basename(image_path))[0]
        out_path = os.path.join(os.getcwd(), f"{stem}_gradcam.png")
    overlay_image(image, cam_map).save(out_path)

    left, centre, right = focus["mass_left_centre_right"]
    upper, middle, lower = focus["mass_upper_middle_lower"]
    focus_text = (
        f"The model's attention peaked in the {focus['peak_region']} region "
        f"of the image. Across the image, saliency mass split "
        f"left {left:.0%} / centre {centre:.0%} / right {right:.0%} and "
        f"upper {upper:.0%} / middle {middle:.0%} / lower {lower:.0%}."
    )
    if focus["peak_near_border"]:
        focus_text += (
            " The peak sits near the image border, which is a warning sign: "
            "the model may be reacting to edges, markers or positioning "
            "rather than lung tissue."
        )
    else:
        focus_text += (
            " The peak is not at the image border, which is mildly "
            "reassuring, but only a clinician reviewing the overlay against "
            "the actual lung fields could judge whether the highlighted "
            "region is clinically meaningful."
        )

    result = {
        "image": image_path,
        "prediction": predicted,
        "p_pneumonia": p_pneumonia,
        "p_normal": float(probs[0]),
        "confidence_in_prediction": float(confidence),
        "decision_threshold_on_p_pneumonia": threshold,
        "gradcam_overlay_saved_to": out_path,
        "where_the_model_focused": focus,
        "explanation": {
            "prediction": (
                f"The model classified this radiograph as '{predicted}' "
                f"(p(pneumonia) = {p_pneumonia:.3f}, "
                f"p(normal) = {float(probs[0]):.3f}, threshold "
                f"{threshold:.2f})."
            ),
            "confidence": (
                f"Model confidence in this prediction: "
                f"{confidence:.1%}. Treat this as the model's own estimate, "
                "not a calibrated probability of disease."
            ),
            "where_the_model_focused": focus_text,
            "limitations": LIMITATIONS,
            "not_a_diagnosis": (
                "This output is not a diagnosis and must not be used for "
                "medical decisions. Anyone with symptoms or concerns about "
                "a chest X-ray should seek assessment from a qualified "
                "clinician."
            ),
        },
    }
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("image", help="path to a chest X-ray image (jpg/png)")
    ap.add_argument("--out", default=None,
                    help="where to save the Grad-CAM overlay image "
                         "(default: <image>_gradcam.png in the current "
                         "directory)")
    ap.add_argument("--json", default=None,
                    help="also write the structured explanation to this "
                         "JSON file")
    args = ap.parse_args()

    result = explain(args.image, out_path=args.out)
    e = result["explanation"]
    print("=" * 72)
    print("Chest X-ray pneumonia classifier — explanation")
    print("=" * 72)
    print(f"\nPrediction\n  {e['prediction']}")
    print(f"\nConfidence\n  {e['confidence']}")
    print(f"\nWhere the model focused\n  {e['where_the_model_focused']}")
    print(f"\nGrad-CAM overlay saved to\n  {result['gradcam_overlay_saved_to']}")
    print("\nLimitations")
    for item in e["limitations"]:
        print(f"  - {item}")
    print(f"\nNot a diagnosis\n  {e['not_a_diagnosis']}")
    if args.json:
        with open(args.json, "w") as f:
            json.dump(result, f, indent=2)
        print(f"\nStructured explanation written to {args.json}")


if __name__ == "__main__":
    main()
