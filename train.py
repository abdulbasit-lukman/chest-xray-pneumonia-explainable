#!/usr/bin/env python3
"""Train/evaluate the chest X-ray normal-vs-pneumonia classifier.

Usage:
    python train.py                 # full run (uses cached features if present)
    python train.py --smoke         # tiny subset, verifies the pipeline end-to-end
    python train.py --no-cache      # recompute MobileNetV2 features

Outputs: results/metrics.json, figures/*.svg, models/head.npz (gitignored;
explain.py needs it). Raw data is NOT redistributed; download instructions
are in README.md.

Design in one paragraph: frozen ImageNet-pretrained MobileNetV2 features +
logistic-regression head with balanced class weights (pneumonia outnumbers
normal roughly 3:1, and I do not want accuracy bought by under-calling the
minority class). Headline split is 70/15/15 grouped by a filename-derived
patient proxy (no official patient IDs exist; see src/data.py), with a
naive random image split reported alongside to size the leakage effect. Headline metrics use threshold
0.5 on the held-out test split; a validation-chosen Youden threshold is
reported secondarily. Grad-CAM examples include a false negative and a
false positive, and CAM focus is summarised over the whole test split
(peak location, border peaks) rather than only eyeballed on good examples.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from collections import Counter

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.data import (
    CLASSES,
    decode_image,
    grouped_split,
    load_records,
    random_split,
    summarise,
)
from src.evaluate import (
    compute_metrics,
    fig_confusion_matrix,
    fig_example_xrays,
    fig_gradcam,
    fig_metric_comparison,
    fig_roc,
    fig_split_comparison,
    youden_threshold,
)
from src.model import (
    GradCAM,
    binary_head_to_two_logits,
    build_backbone,
    cam_focus_summary,
    extract_features,
)

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, "data")
CACHE = os.path.join(DATA_DIR, "features_cache.npz")
SEED = 42


def get_features(net, records, use_cache=True):
    """MobileNetV2 features (+ flipped copies) for all records, cached.

    The cache is keyed by a hash of the ordered content hashes, so a changed
    dataset can never silently reuse stale features.
    """
    key = hashlib.sha256(
        "".join(r["sha256"] for r in records).encode()).hexdigest()
    if use_cache and os.path.exists(CACHE):
        z = np.load(CACHE)
        if str(z["cache_key"]) == key:
            print("Using cached features:", CACHE)
            return z["feats"], z["feats_flip"]

    def extract(flip):
        chunks = []
        t0 = time.time()
        for i in range(0, len(records), 256):
            images = [decode_image(r) for r in records[i:i + 256]]
            chunks.append(extract_features(net, images, flip=flip))
            print(f"  features{' (flipped)' if flip else ''}: "
                  f"{min(i + 256, len(records)):,}/{len(records):,} "
                  f"({time.time() - t0:.0f}s)", flush=True)
        return np.concatenate(chunks)

    feats = extract(flip=False)
    feats_flip = extract(flip=True)
    if use_cache:  # smoke runs must not overwrite the full-run cache
        np.savez_compressed(CACHE, feats=feats, feats_flip=feats_flip,
                            cache_key=key)
    return feats, feats_flip


def train_head(X_train, y_train):
    scaler = StandardScaler().fit(X_train)
    clf = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced")
    clf.fit(scaler.transform(X_train), y_train)
    return scaler, clf


def save_head(scaler, clf, path, extra):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(
        path,
        scaler_mean=scaler.mean_,
        scaler_scale=scaler.scale_,
        coef=clf.coef_[0],
        intercept=np.array([clf.intercept_[0]]),
        classes=np.array(CLASSES),
        **extra,
    )
    print("Wrote", path)


def run(smoke=False, use_cache=True):
    records, audit = load_records(DATA_DIR)
    print("Mirror audit:", json.dumps(audit, indent=1))
    if smoke:
        records = [r for c in range(2)
                   for r in [x for x in records if x["label"] == c][:120]]
        use_cache = False
    index_of = {r["id"]: i for i, r in enumerate(records)}
    labels = np.array([r["label"] for r in records])

    splits = grouped_split(records, seed=SEED)
    print("Pooled dataset:", summarise(records))
    for name in ("train", "val", "test"):
        print(name, summarise(splits[name]))

    net = build_backbone()
    feats, feats_flip = get_features(net, records, use_cache=use_cache)

    def XY(split_records, augment=False):
        idx = [index_of[r["id"]] for r in split_records]
        X, y = feats[idx], labels[idx]
        if augment:  # horizontal-flip augmentation, training split only
            X = np.concatenate([X, feats_flip[idx]])
            y = np.concatenate([y, y])
        return X, y

    X_train, y_train = XY(splits["train"], augment=True)
    scaler, clf = train_head(X_train, y_train)

    results = {
        "dataset": {
            **summarise(records),
            "mirror_audit": audit,
            "note": "Pooled from the mirror's train/valid/test zips, exact "
                    "duplicates removed, then re-split here grouped by a "
                    "filename-derived patient proxy (personNNNN / IM-NNNN). "
                    "No official patient IDs: a proxy group may merge two "
                    "children, and a child under two numbers would not be "
                    "caught. See src/data.py.",
        },
        "splits": {},
        "model": {
            "backbone": "MobileNetV2 (ImageNet-pretrained, frozen), "
                        "224x224 input",
            "head": "Logistic regression (C=1.0, class_weight=balanced) on "
                    "standardised 1280-d pooled features",
            "augmentation": "Horizontal flip (training split only, via "
                            "flipped features)",
            "split": "70/15/15 grouped by filename-derived patient proxy, "
                     "zero proxy-group overlap (no official patient IDs)",
            "seed": SEED,
            "smoke_run": smoke,
        },
    }
    probs = {}
    for name in ("val", "test"):
        X, y = XY(splits[name])
        probs[name] = clf.predict_proba(scaler.transform(X))[:, 1]
        results["splits"][name] = {
            **summarise(splits[name]),
            "metrics_threshold_0.5": compute_metrics(y, probs[name], 0.5),
        }
        print(name, json.dumps(
            results["splits"][name]["metrics_threshold_0.5"], indent=1))
    results["splits"]["train"] = summarise(splits["train"])

    # Secondary analysis: threshold chosen on validation (Youden's J),
    # applied unchanged to test. Headline numbers stay at 0.5.
    y_val = labels[[index_of[r["id"]] for r in splits["val"]]]
    y_test = labels[[index_of[r["id"]] for r in splits["test"]]]
    thr = youden_threshold(y_val, probs["val"])
    results["youden_threshold_from_validation"] = {
        "threshold": thr,
        "validation_metrics": compute_metrics(y_val, probs["val"], thr),
        "test_metrics": compute_metrics(y_test, probs["test"], thr),
        "note": "Secondary analysis only; threshold selected on validation, "
                "never on test.",
    }
    print("Youden threshold (from validation):", thr)
    print("test at Youden threshold:",
          json.dumps(results["youden_threshold_from_validation"]
                     ["test_metrics"], indent=1))

    # Trivial baseline: always predict the majority class (pneumonia).
    results["majority_class_baseline_test"] = {
        "predicted_class": "pneumonia",
        "accuracy": float(np.mean(y_test == 1)),
        "sensitivity": 1.0,
        "specificity": 0.0,
    }
    # Confidence behaviour on test (overconfidence check).
    conf = np.maximum(probs["test"], 1 - probs["test"])
    correct = (probs["test"] >= 0.5).astype(int) == y_test
    results["test_confidence"] = {
        "mean_confidence_correct": float(conf[correct].mean()),
        "mean_confidence_wrong": float(conf[~correct].mean()),
        "fraction_predictions_confidence_above_0.99":
            float(np.mean(conf > 0.99)),
        "fraction_wrong_predictions_confidence_above_0.99":
            float(np.mean(conf[~correct] > 0.99)) if (~correct).any() else 0.0,
    }

    # --- Leakage comparison: naive random image-level split, same protocol ---
    r_splits = random_split(records, seed=SEED)
    rX_train, ry_train = XY(r_splits["train"], augment=True)
    r_scaler, r_clf = train_head(rX_train, ry_train)
    rX_test, ry_test = XY(r_splits["test"])
    r_prob = r_clf.predict_proba(r_scaler.transform(rX_test))[:, 1]
    # How much of the random test set shares a proxy group with its train set?
    r_train_groups = {r["group"] for r in r_splits["train"]}
    leaked = [r for r in r_splits["test"] if r["group"] in r_train_groups]
    results["random_split_test"] = {
        **summarise(r_splits["test"]),
        "metrics_threshold_0.5": compute_metrics(ry_test, r_prob, 0.5),
        "test_images_sharing_proxy_group_with_train": len(leaked),
        "test_images_sharing_proxy_group_with_train_fraction":
            len(leaked) / len(r_splits["test"]),
        "note": "Naive image-level split: images sharing a filename "
                "patient-proxy group appear in train and test (leakage). "
                "Shown only to quantify the leakage effect; the grouped "
                "split is the headline.",
    }
    print("random-split test:",
          json.dumps(results["random_split_test"], indent=1))

    head_path = os.path.join(
        ROOT, "models", "head_smoke.npz" if smoke else "head.npz")
    save_head(scaler, clf, head_path,
              {"threshold": np.array([0.5]),
               "youden_threshold_validation": np.array([thr])})

    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    out_json = os.path.join(ROOT, "results",
                            "metrics_smoke.json" if smoke else "metrics.json")
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print("Wrote", out_json)
    if smoke:
        return results

    # --- Figures ---
    os.makedirs(os.path.join(ROOT, "figures"), exist_ok=True)
    test_m = results["splits"]["test"]["metrics_threshold_0.5"]
    val_m = results["splits"]["val"]["metrics_threshold_0.5"]
    fig_confusion_matrix(test_m, os.path.join(
        ROOT, "figures", "confusion_matrix.svg"),
        "Test set, threshold 0.5 (held-out proxy groups)")
    fig_roc(y_test, probs["test"], os.path.join(
        ROOT, "figures", "roc_curve.svg"),
        "ROC — held-out test set")
    fig_metric_comparison(val_m, test_m, os.path.join(
        ROOT, "figures", "metric_comparison.svg"))
    fig_split_comparison(
        test_m, results["random_split_test"]["metrics_threshold_0.5"],
        os.path.join(ROOT, "figures", "split_comparison.svg"))

    test_records = splits["test"]
    examples = []
    for cls in (0, 1):
        picked = [r for r in test_records if r["label"] == cls][:3]
        for r in picked:
            examples.append((decode_image(r), f"True: {CLASSES[cls]}"))
    fig_example_xrays(examples, os.path.join(
        ROOT, "figures", "example_xrays.svg"))

    # --- Grad-CAM against the exact evaluated classifier ---
    # Fold the scaler into the head: logit = w.((f-mu)/sigma)+b
    #                                 = (w/sigma).f + (b - sum(w*mu/sigma))
    w = clf.coef_[0] / scaler.scale_
    b = float(clf.intercept_[0]
              - np.sum(clf.coef_[0] * scaler.mean_ / scaler.scale_))
    weight2, bias2 = binary_head_to_two_logits(w, b)
    cam = GradCAM(net, weight2, bias2)

    p = probs["test"]
    y_pred = (p >= 0.5).astype(int)

    def pick(mask, key):
        idx = [i for i in range(len(test_records)) if mask(i)]
        return key(idx) if idx else None

    # Correct examples at moderate-high confidence (not the saturated
    # p~1.00 cases), plus the most confident false negative / false positive.
    picks_spec = [
        ("Pneumonia, correct",
         pick(lambda i: y_test[i] == 1 and y_pred[i] == 1,
              lambda idx: min(idx, key=lambda i: abs(p[i] - 0.90)))),
        ("Normal, correct",
         pick(lambda i: y_test[i] == 0 and y_pred[i] == 0,
              lambda idx: min(idx, key=lambda i: abs(p[i] - 0.10)))),
        ("False negative: pneumonia read as normal",
         pick(lambda i: y_test[i] == 1 and y_pred[i] == 0,
              lambda idx: min(idx, key=lambda i: p[i]))),
        ("False positive: normal read as pneumonia",
         pick(lambda i: y_test[i] == 0 and y_pred[i] == 1,
              lambda idx: max(idx, key=lambda i: p[i]))),
    ]
    cam_examples, picks = [], []
    for caption, i in picks_spec:
        if i is None:
            continue
        img = decode_image(test_records[i])
        probs2, cam_map, used = cam(img)
        cam_examples.append(
            (img, cam_map,
             f"{caption}\np(pneumonia)={probs2[1]:.2f}"))
        picks.append({
            "caption": caption,
            "image_id": test_records[i]["id"],
            "true_class": CLASSES[y_test[i]],
            "predicted_class": CLASSES[used],
            "p_pneumonia": float(probs2[1]),
            "cam_focus": cam_focus_summary(cam_map),
        })
    fig_gradcam(cam_examples, os.path.join(
        ROOT, "figures", "gradcam_examples.svg"))
    results["gradcam_examples"] = picks

    # --- Where does the CAM focus across the whole test split? ---
    # No expert masks exist for this dataset, so this is a descriptive
    # sanity check (peak region, border peaks), not a localisation score.
    t0 = time.time()
    focus_rows = []
    for r, yt, yp in zip(test_records, y_test, y_pred):
        _, cam_map, _ = cam(decode_image(r))
        s = cam_focus_summary(cam_map)
        s["true_class"] = CLASSES[yt]
        s["predicted_class"] = CLASSES[yp]
        focus_rows.append(s)

    def aggregate(rows):
        if not rows:
            return {"images": 0}
        return {
            "images": len(rows),
            "peak_near_border_rate":
                float(np.mean([r["peak_near_border"] for r in rows])),
            "peak_region_counts":
                dict(Counter(r["peak_region"] for r in rows).most_common()),
            "mean_mass_left_centre_right": [
                float(np.mean([r["mass_left_centre_right"][k] for r in rows]))
                for k in range(3)],
            "mean_mass_upper_middle_lower": [
                float(np.mean([r["mass_upper_middle_lower"][k]
                               for r in rows])) for k in range(3)],
        }

    results["gradcam_focus_test"] = {
        "all": aggregate(focus_rows),
        "true_pneumonia": aggregate(
            [r for r in focus_rows if r["true_class"] == "pneumonia"]),
        "true_normal": aggregate(
            [r for r in focus_rows if r["true_class"] == "normal"]),
        "correct": aggregate(
            [r for r in focus_rows
             if r["true_class"] == r["predicted_class"]]),
        "wrong": aggregate(
            [r for r in focus_rows
             if r["true_class"] != r["predicted_class"]]),
        "note": "Grad-CAM for the predicted class on every test image. "
                "Descriptive only: this dataset has no expert masks, so "
                "focus location cannot be scored against ground truth. "
                "Peak near the border would suggest shortcut cues "
                "(markers, collimation edges, text).",
    }
    print("Grad-CAM focus (test):",
          json.dumps(results["gradcam_focus_test"], indent=1),
          f"({time.time() - t0:.0f}s)")

    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print("Figures written to figures/")
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true",
                    help="tiny subset pipeline check")
    ap.add_argument("--no-cache", action="store_true",
                    help="recompute features")
    args = ap.parse_args()
    run(smoke=args.smoke, use_cache=not args.no_cache)
