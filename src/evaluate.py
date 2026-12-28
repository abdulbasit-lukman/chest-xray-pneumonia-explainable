"""Binary classification metrics and SVG figures.

Pneumonia is the positive class throughout: sensitivity is the share of
true pneumonia radiographs caught, specificity the share of true normal
radiographs left alone. In a screening-style setting a false negative
(missed pneumonia) and a false positive (false alarm) are very different
errors, so both are reported explicitly rather than folded into accuracy.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    roc_auc_score,
    roc_curve,
)


def compute_metrics(y_true, p_pneumonia, threshold=0.5) -> dict:
    """Metrics at a fixed decision threshold on p(pneumonia)."""
    y_true = np.asarray(y_true)
    p = np.asarray(p_pneumonia)
    y_pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "sensitivity_recall_pneumonia": float(tp / (tp + fn)) if tp + fn else 0.0,
        "specificity_recall_normal": float(tn / (tn + fp)) if tn + fp else 0.0,
        "precision_pneumonia": float(
            precision_score(y_true, y_pred, zero_division=0)),
        "f1_pneumonia": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, p)),
        "brier_score": float(brier_score_loss(y_true, p)),
        "confusion_matrix": {
            "labels": ["normal", "pneumonia"],
            "matrix_rows_true_cols_pred": [[int(tn), int(fp)],
                                           [int(fn), int(tp)]],
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        },
        "support": {"normal": int(tn + fp), "pneumonia": int(tp + fn)},
    }


def youden_threshold(y_true, p_pneumonia) -> float:
    """Threshold maximising sensitivity + specificity - 1 (Youden's J).

    Chosen on the validation set only, then applied to the test set as a
    secondary analysis; the headline numbers use the plain 0.5 threshold.
    """
    fpr, tpr, thresholds = roc_curve(y_true, p_pneumonia)
    j = tpr - fpr
    return float(thresholds[int(np.argmax(j))])


def fig_confusion_matrix(metrics, path, title):
    cm = np.array(metrics["confusion_matrix"]["matrix_rows_true_cols_pred"])
    labels = metrics["confusion_matrix"]["labels"]
    fig, ax = plt.subplots(figsize=(4.6, 3.9))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            share = cm[i, j] / cm[i].sum() if cm[i].sum() else 0
            ax.text(j, i, f"{cm[i, j]:,}\n({share:.1%} of true {labels[i]})",
                    ha="center", va="center", fontsize=10,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks(range(2), [f"Pred. {c}" for c in labels], fontsize=9)
    ax.set_yticks(range(2), [f"True {c}" for c in labels], fontsize=9)
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, format="svg")
    plt.close(fig)


def fig_roc(y_true, p_pneumonia, path, title):
    fpr, tpr, _ = roc_curve(y_true, p_pneumonia)
    auc = roc_auc_score(y_true, p_pneumonia)
    fig, ax = plt.subplots(figsize=(4.6, 3.9))
    ax.plot(fpr, tpr, label=f"Pneumonia vs normal (AUC = {auc:.3f})")
    ax.plot([0, 1], [0, 1], "--", color="grey", label="Chance")
    ax.set_xlabel("False positive rate (1 - specificity)")
    ax.set_ylabel("True positive rate (sensitivity)")
    ax.set_title(title, fontsize=10)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, format="svg")
    plt.close(fig)


def fig_metric_comparison(val_metrics, test_metrics, path):
    labels = ["Accuracy", "Sensitivity", "Specificity", "Precision",
              "F1", "ROC-AUC"]
    keys = ["accuracy", "sensitivity_recall_pneumonia",
            "specificity_recall_normal", "precision_pneumonia",
            "f1_pneumonia", "roc_auc"]
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(6.4, 3.9))
    ax.bar(x - 0.2, [val_metrics[k] for k in keys], 0.4, label="Validation")
    ax.bar(x + 0.2, [test_metrics[k] for k in keys], 0.4, label="Test (held out)")
    ax.set_xticks(x, labels, fontsize=8)
    lo = min(min(val_metrics[k], test_metrics[k]) for k in keys)
    ax.set_ylim(max(0.0, lo - 0.08), 1.0)
    ax.set_ylabel("Score (threshold 0.5; AUC is threshold-free)")
    ax.set_title("Validation vs held-out test metrics", fontsize=10)
    ax.legend(fontsize=8)
    for bars in ax.containers:
        ax.bar_label(bars, fmt="%.3f", fontsize=7, padding=1)
    fig.tight_layout()
    fig.savefig(path, format="svg")
    plt.close(fig)


def fig_example_xrays(examples, path):
    """examples: list of (PIL image, caption), grouped normal then pneumonia."""
    n = len(examples)
    fig, axes = plt.subplots(1, n, figsize=(2.3 * n, 2.6))
    axes = np.atleast_1d(axes)
    for ax, (img, caption) in zip(axes, examples):
        ax.imshow(img, cmap="gray")
        ax.set_title(caption, fontsize=8)
        ax.axis("off")
    fig.suptitle("Example radiographs from the test split "
                 "(paediatric, ages 1-5; resized by the mirror)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, format="svg")
    plt.close(fig)


def fig_gradcam(examples, path):
    """examples: list of (PIL image, cam array, caption).

    Top row: the radiograph. Bottom row: Grad-CAM overlay for the predicted
    class. Mistakes are included on purpose: a saliency figure with only
    correct, confident examples would overstate how trustworthy the maps are.
    """
    n = len(examples)
    fig, axes = plt.subplots(2, n, figsize=(2.3 * n, 4.6))
    axes = np.atleast_2d(axes)
    for j, (img, cam, caption) in enumerate(examples):
        axes[0, j].imshow(img, cmap="gray")
        axes[0, j].set_title(caption, fontsize=7.5)
        axes[0, j].axis("off")
        axes[1, j].imshow(img, cmap="gray")
        axes[1, j].imshow(cam, cmap="jet", alpha=0.45, vmin=0, vmax=1)
        axes[1, j].axis("off")
    axes[0, 0].set_ylabel("Radiograph", fontsize=9)
    axes[1, 0].set_ylabel("Grad-CAM", fontsize=9)
    fig.suptitle("Grad-CAM saliency for the predicted class (test split)",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(path, format="svg")
    plt.close(fig)


def fig_split_comparison(grouped_metrics, random_metrics, path):
    labels = ["Accuracy", "Sensitivity", "Specificity", "F1", "ROC-AUC"]
    keys = ["accuracy", "sensitivity_recall_pneumonia",
            "specificity_recall_normal", "f1_pneumonia", "roc_auc"]
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(6.4, 3.9))
    ax.bar(x - 0.2, [grouped_metrics[k] for k in keys], 0.4,
           label="Grouped by filename patient proxy (headline)")
    ax.bar(x + 0.2, [random_metrics[k] for k in keys], 0.4,
           label="Random image split (leaky, comparison)")
    ax.set_xticks(x, labels, fontsize=8)
    lo = min(min(grouped_metrics[k], random_metrics[k]) for k in keys)
    ax.set_ylim(max(0.0, lo - 0.08), 1.0)
    ax.set_ylabel("Score (threshold 0.5; AUC is threshold-free)")
    ax.set_title("Leakage check: grouped vs random split (test set)",
                 fontsize=10)
    ax.legend(fontsize=8)
    for bars in ax.containers:
        ax.bar_label(bars, fmt="%.3f", fontsize=7, padding=1)
    fig.tight_layout()
    fig.savefig(path, format="svg")
    plt.close(fig)
