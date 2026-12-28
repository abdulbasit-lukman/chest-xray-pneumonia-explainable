# Chest X-Ray Pneumonia Classification with Explainability

**Question:** Can a lightweight transfer-learning model distinguish normal
from pneumonia chest X-rays in young children — how well does it do on
children it has never seen, and can it show *where* it looked for each
individual prediction?

This project pairs a classifier with an explanation tool. `train.py`
trains and evaluates the model; `explain.py` takes any single radiograph
and returns the prediction, the model's confidence, a Grad-CAM overlay
image, and a structured plain-language explanation including limitations.
Methodologically, the headline evaluation groups images by a
filename-derived patient proxy so no group appears on both sides of the
split (the release has no official patient IDs — see Dataset), and a naive
random image split is reported alongside to size the leakage effect.
Grad-CAM examples include a false negative and a false positive, not just
correct cases.

> **Not a diagnostic device.** This is a research and education model
> trained on paediatric radiographs (ages 1–5) from a single hospital. It
> has had no clinical validation and must never be used to decide whether
> someone has pneumonia. `explain.py` repeats this on every run.

## Headline results (held-out proxy groups)

Test set: 869 images from 411 filename-proxy groups never seen in training
(236 normal, 633 pneumonia), threshold 0.5.

| Metric | Grouped split (headline) | Random image split (leaky, for comparison) |
|---|---|---|
| Accuracy | **0.953** | 0.948 |
| Balanced accuracy | **0.952** | 0.943 |
| Sensitivity (pneumonia caught) | **0.954** | 0.954 |
| Specificity (normal left alone) | **0.949** | 0.932 |
| Precision (pneumonia) | **0.981** | 0.974 |
| F1 (pneumonia) | **0.967** | 0.964 |
| ROC-AUC | **0.989** | 0.986 |
| Brier score (lower is better) | **0.039** | 0.045 |

Confusion matrix (grouped test): TN 224 · FP 12 · FN 29 · TP 604 — the
model misses 29 of 633 pneumonia images (4.6%) and false-alarms on 12 of
236 normal images (5.1%). Validation set (876 images, 413 different proxy
groups): accuracy 0.952, sensitivity 0.966, specificity 0.916, ROC-AUC
0.982. Full numbers in [`results/metrics.json`](results/metrics.json).

Two baselines keep these numbers honest. Always predicting pneumonia —
the majority class — already scores 0.728 accuracy on this test split,
with sensitivity 1.000 and specificity 0.000: accuracy alone would hide
a useless model, which is why sensitivity and specificity lead here.
And the probabilities are overconfident: 89% of test predictions are made
with >99% confidence, mean confidence on the 41 wrong predictions is
0.866, and 39% of the wrong predictions are >99% confident. The
confidence `explain.py` prints is the model's own estimate, not a
calibrated probability of disease.

**Threshold choice is a clinical trade-off, not a tuning detail.** The
headline uses 0.5, fixed in advance. A threshold chosen on the validation
set alone (Youden's J) comes out at 0.926 — the probabilities are that
saturated — and applied unchanged to the test set it gives sensitivity
0.927 and specificity 0.970 (FN 46, FP 7): 17 more missed pneumonia
cases to avoid 5 false alarms. Whether that trade is worth it depends on
the clinical setting, which is exactly why the threshold is reported
explicitly instead of buried.

**Reading the leakage comparison honestly:** in the random image split,
66% of test images share a filename-proxy group with a training image —
plausibly the same child on both sides — yet its scores are *not* higher
than the grouped split (accuracy 0.948 vs 0.953, AUC 0.986 vs 0.989).
The two test sets differ in composition, so this comparison is indicative,
not perfectly controlled, and a single split cannot prove leakage is
harmless here. What it does show is that the grouped headline numbers are
not propped up by an obviously easier test set, and that with a frozen
pretrained backbone the leakage effect on this task is small relative to
split-to-split noise. The grouped numbers remain the ones that estimate
performance on a new child.

![Example X-rays](figures/example_xrays.svg)
![Split comparison](figures/split_comparison.svg)
![Confusion matrix](figures/confusion_matrix.svg)
![ROC curve](figures/roc_curve.svg)
![Metric comparison](figures/metric_comparison.svg)

## Explainability: Grad-CAM and `explain.py`

Grad-CAM examples below are from the held-out test split: a correct
pneumonia (p = 0.90) and correct normal (p(pneumonia) = 0.10) at
moderate confidence — not the saturated p ≈ 1.00 cases — plus the most
confident false negative (pneumonia read as normal, p(pneumonia) ≈ 0)
and false positive (normal read as pneumonia, p ≈ 1.00). Both mistakes
are made with essentially total confidence, which is the overconfidence
problem above in its sharpest form.

Because this dataset has no expert masks, I cannot score the heatmaps
against ground truth. Instead I summarised focus over all 869 test
images, and the pattern is a useful sanity check with an uncomfortable
edge:

- For true pneumonia images, saliency mass sits mostly in the left and
  right thirds of the image (38% / 26% / 35% left/centre/right) — the
  lung fields. For true normal images it concentrates in the centre
  third (27% / 43% / 29%), and 83% of normal-image CAM peaks fall in the
  centre column (upper-centre or lower-centre). Part of that is
  mathematical — with a binary head, the normal-class CAM is the mirror
  of the pneumonia one, so "evidence against pneumonia" pooling in the
  mediastinum/spine region is partly built in — and only a paediatric
  radiologist could say whether the highlighted regions are clinically
  meaningful.
- **27.6% of test CAM peaks sit near the image border** (within 8% of an
  edge), at similar rates for correct (27.5%) and wrong (29.3%)
  predictions. That is high enough to suspect shortcut cues — collimation
  edges, markers, positioning, background — contribute to some decisions,
  even though the aggregate mass is mostly in the lung fields for
  pneumonia. A model can score 0.95 and still partly look at the wrong
  things; this is why the focus summary is reported next to the metrics,
  and why `explain.py` flags border peaks explicitly.

Each map is normalised to its own maximum, so colours compare within an
image, not across images.

![Grad-CAM examples](figures/gradcam_examples.svg)

```bash
python explain.py path/to/xray.jpg            # overlay + explanation
python explain.py path/to/xray.jpg --out overlay.png --json explanation.json
```

## Dataset

Kermany et al. paediatric chest X-ray collection: anterior-posterior
radiographs of children aged 1–5 from Guangzhou Women and Children's
Medical Center, graded by two expert physicians (evaluation images checked
by a third). Pneumonia images include bacterial and viral cases, merged
into one class here.

- Original release: Mendeley Data, doi:10.17632/rscbjbr9sj.2
  (https://data.mendeley.com/datasets/rscbjbr9sj/2); a v3 also exists
  (doi:10.17632/rscbjbr9sj.3).
- Source paper: Kermany et al. 2018, *Cell* 172(5):1122–1131,
  doi:10.1016/j.cell.2018.02.010.
- Download used here (no account needed):
  https://huggingface.co/datasets/keremberke/chest-xray-classification
  (`data/train.zip`, `data/valid.zip`, `data/test.zip`). This mirror
  traces the images to the Mendeley release via Kaggle/Roboflow, had
  already re-split them (4,077 / 1,165 / 582) and resized every image to
  640×640 by stretching. I pool all three zips, remove exact duplicates
  (none found), and make my own split: **5,824 images — 1,579 normal,
  4,245 pneumonia**.
- **Licence: CC BY 4.0**, as stated in the mirror's README and on the
  original Mendeley release. Raw data is **not redistributed** in this
  repo (`data/` is gitignored); download it from the link above and cite
  Kermany et al.

**Patient leakage caveat.** There is no official patient ID column.
Filenames retain the original numbering (`person1234_bacteria_5678`,
`IM-0115-0001`, `NORMAL2-IM-0115-0001`), assigned per folder in the
original layout, and the mirror lost the original folder provenance. I
therefore group conservatively by filename number alone (2,789 proxy
groups, up to 31 images each) and keep groups whole in one partition:
two children sharing a number get merged into one group, which only makes
the split stricter, but a child appearing under two numbers — or under
both the `IM-` and `person` schemes — would not be caught. This is a
grouped split by patient proxy, not a verified patient-level split, and
the test metrics may still be somewhat optimistic.

## Method

1. **Grouped split (seed 42)**, 70/15/15 by image count, groups shuffled
   within class and assigned whole: train 4,079 images / 1,965 groups ·
   validation 876 / 413 · test 869 / 411. Zero proxy-group and zero
   content-hash overlap, asserted in code.
2. **Model:** MobileNetV2 pretrained on ImageNet, backbone frozen,
   224×224 input, 1280-d pooled features → logistic regression
   (standardised features, C=1.0, `class_weight="balanced"` because
   pneumonia outnumbers normal ~2.7:1). MobileNetV2 (~3.5M parameters)
   keeps the pipeline trainable on CPU.
3. **Augmentation:** horizontal flips of training images only (via flipped
   feature extraction). No augmentation touches validation/test.
4. **Threshold:** headline metrics at 0.5, fixed in advance. A secondary
   threshold is chosen on validation only (Youden's J) and applied
   unchanged to test.
5. **Leakage comparison:** identical protocol retrained on a naive random
   stratified image-level 70/15/15 split, clearly labelled.
6. **Explainability:** Grad-CAM on the final convolutional block against
   the exact evaluated classifier (scaler folded into the head weights),
   for the predicted class. Focus is summarised over the whole test set
   (peak region, border-peak rate) and shown for correct pneumonia,
   correct normal, the most confident false negative and the most
   confident false positive. `explain.py` packages this per image.

## Limitations

- **Not a diagnostic device** (see the note at the top). No clinical
  validation, calibration study or regulatory approval.
- **Children aged 1–5, one hospital in Guangzhou, AP views.** Performance
  on adults, Nigerian scanners/hospitals, other protocols or populations
  is unproven; external/local validation is the key next step.
- **Only two classes.** Tuberculosis, COVID-19, tumours, rotated films or
  non-chest images still get forced into normal or pneumonia, possibly
  confidently.
- **Patient proxy, not patient IDs** (above): residual same-child leakage
  cannot be ruled out.
- **Mirror preprocessing:** images were stretched to 640×640 before I
  received them, then downsampled to 224×224 here; fine detail is lost.
- **No expert masks**, so Grad-CAM focus can only be described, not scored
  against ground truth. The binary head also makes the normal-class CAM
  the mathematical mirror of the pneumonia-class CAM.
- **Frozen backbone, single split:** fine-tuning would likely raise
  accuracy; grouped cross-validation is the natural robustness check.
- **Overconfident probabilities:** 39% of wrong test predictions are
  >99% confident; no calibration beyond the Brier score and confidence
  summary.

## Reproduce

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
mkdir -p data
for f in train valid test; do
  curl -L --retry 5 -C - -o data/$f.zip \
    https://huggingface.co/datasets/keremberke/chest-xray-classification/resolve/main/data/$f.zip
done
.venv/bin/python train.py --smoke   # tiny subset, verifies the pipeline
.venv/bin/python train.py           # full run; features cached in data/
.venv/bin/python explain.py path/to/xray.jpg
```

Compute note: the full run here was CPU-only and took ~28 minutes
wall-clock on a shared VM (MobileNetV2 feature extraction for 5,824
images plus flipped copies dominated; the Grad-CAM pass over 869 test
images took ~1 minute). With the feature cache present, a rerun takes
~80 seconds and reproduces `results/metrics.json` exactly (verified;
seed 42, and the cache is keyed by a hash of the image contents, so
stale features cannot be reused silently). Model weights (`models/head.npz`) and raw
data are gitignored; `explain.py` needs `train.py` to have been run once.

## Key takeaways

- Sensitivity and specificity, not accuracy, are the numbers that carry
  clinical meaning under class imbalance: a model that always says
  "pneumonia" scores 0.728 accuracy here and helps no one.
- Grouping by a filename-derived patient proxy is imperfect but far
  better than pretending images are independent: it keeps plausibly
  same-child images on one side of the split, and stating exactly what
  the proxy cannot catch is part of the result.
- Explainability has to include the failures. The most confident false
  negative and false positive here are both ~100% confident, and over a
  quarter of CAM peaks sit near the image border — findings a
  correct-examples-only heatmap figure would never show.
- Transfer learning makes a medical-imaging baseline feasible on CPU with
  no GPU, at a deliberate accuracy trade-off versus fine-tuning, and a
  linear head makes Grad-CAM explain the exact classifier evaluated.

Design notes: [`NOTES.md`](NOTES.md).

## Possible next steps

Verified patient IDs from the Mendeley v3 release and a true patient-level
split; grouped cross-validation; fine-tuning with proper augmentation;
calibration; Grad-CAM reviewed by a paediatric radiologist; bacterial vs
viral pneumonia as separate classes; and external validation on scans
from a different hospital — ideally a Nigerian cohort — before any claim
beyond this dataset.
