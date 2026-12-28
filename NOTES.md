# Design notes

## The one-sentence version
I trained a lightweight image classifier to distinguish normal from
pneumonia chest X-rays in young children, evaluated it on images grouped
so that no filename-derived patient proxy appears on both sides of the
split, and built an `explain.py` that shows, for any single radiograph,
the prediction, the model's confidence, and a Grad-CAM heatmap of where
it looked — with the limitations stated next to every output.

## Why the split is grouped, and why I call it a "proxy"
Children in this dataset contributed multiple radiographs (the largest
filename group has 31 images). If images are split randomly, pictures of
the same child land in both training and test sets, and the model can
partly memorise a child's anatomy, positioning and scanner appearance
instead of learning pneumonia. Test scores then flatter the model.

The release has no official patient ID column. What it does have is
filenames that retain the original numbering: `person1234_bacteria_5678`
for pneumonia and `IM-0115-0001` (sometimes `NORMAL2-IM-0115-0001`) for
normal. In the original layout those numbers were assigned per folder, so
the same number in two original folders can be two different children,
while one child's images within a folder share a number. The Hugging Face
mirror I downloaded had already re-split the images and lost the original
folder provenance.

So I group conservatively by the filename number alone and keep every
group whole in one partition (zero group overlap, asserted in code).
Merging two children who happen to share a number into one group is
harmless — it only makes the split stricter. What this cannot catch is a
child appearing under two different numbers, or under both schemes (a
normal `IM-` image and a pneumonia `person` image). That is why the
README says "grouped by filename-derived patient proxy" and never claims
a verified patient-level split. I also run the naive random image split
with the identical protocol and report both, so the size of the leakage
effect is visible rather than hidden. Exact-duplicate files were checked
by SHA-256 and none were found in this mirror.

## Why MobileNetV2 + logistic regression
- MobileNetV2 is a small convolutional network (~3.5M parameters) designed
  for phones. It keeps the whole pipeline trainable on CPU with no GPU,
  which makes the project reproducible for anyone, including me.
- It was pretrained on ImageNet (1.2M everyday photos). Transfer learning:
  early layers already detect edges and textures, so with ~4,100 training
  images I only train a logistic-regression head on its 1280 pooled
  features. Less overfitting, and the head is a linear score I can fold
  back into Grad-CAM exactly, so the heatmap explains the classifier that
  was actually evaluated.
- `class_weight="balanced"` because pneumonia images outnumber normal
  roughly 2.7:1. Without it, the head can buy accuracy by over-calling
  pneumonia — and specificity (leaving healthy children alone) is exactly
  what I want to watch. A trivial "always pneumonia" baseline already
  scores ~73% accuracy on the test split with 0% specificity, which is
  why accuracy is never reported on its own here.
- Horizontal-flip augmentation on the training split only (via flipped
  feature extraction). A flipped chest X-ray is anatomically mirrored —
  the heart appears on the wrong side — so this teaches the model some
  left/right invariance at the cost of anatomical realism. For a
  normal-vs-pneumonia texture task I accept that trade-off; it would not
  be acceptable for, say, detecting situs inversus.
- Trade-off: freezing the backbone leaves accuracy on the table versus
  fine-tuning. That is future work; this is the honest lightweight
  baseline, and its gap to fine-tuned results in the literature is
  expected, not a bug.

## Why these metrics, and why threshold 0.5 is the headline
- Sensitivity (of the true pneumonia images, how many are caught) and
  specificity (of the true normal images, how many are left alone) are
  the clinically legible pair. A false negative — missed pneumonia in a
  small child — and a false positive — a false alarm that could trigger
  unnecessary antibiotics or referral — are different harms, and the
  confusion matrix shows both counts.
- Precision and F1 summarise the pneumonia class under imbalance;
  ROC-AUC summarises ranking quality across all thresholds; the Brier
  score gives a first check on probability quality.
- Headline numbers use the plain 0.5 threshold, chosen before looking at
  the test set. As a secondary analysis I also pick a threshold on the
  validation set (Youden's J: sensitivity + specificity − 1) and apply it
  unchanged to the test set. Picking the threshold on the test set itself
  would be a quiet form of cheating, so I do not do it.
- Confidence is reported honestly: the fraction of predictions made with
  >99% confidence, including among the wrong ones. A model that is
  confidently wrong is more dangerous than one that is hesitantly wrong,
  and `explain.py` says so next to every confidence figure.

## Grad-CAM — what it does and does not prove
Grad-CAM highlights the regions that most increased the predicted class
score. `explain.py` turns that into a structured plain-language
explanation: the prediction, the confidence, where the attention peaked
(which third of the image, left/centre/right and upper/middle/lower,
and whether the peak sits near the border — a warning sign for shortcut
cues like markers, collimation edges or text), the limitations, and a
not-a-diagnosis note. The overlay image is saved next to the original so
a human can judge whether the highlighted region is actually lung.

Three honest caveats about the maps in this project:

1. There are no expert masks or bounding boxes in this dataset, so unlike
   a masked dataset I cannot score the heatmaps against ground truth. I
   summarise focus descriptively over the whole test set (peak region,
   border-peak rate, correct vs wrong) and show examples including a
   false negative and a false positive — but "the peak is in the middle
   of the image" is a sanity check, not proof of clinical reasoning.
2. The head is binary, so the normal-class CAM is mathematically the
   mirror of the pneumonia-class CAM. A "normal" heatmap shows where
   evidence *against* pneumonia concentrated; it is not an independent
   explanation.
3. Each map is normalised to its own maximum for display, so colours are
   comparable within an image, not across images. A deep-red blob does
   not mean the same absolute evidence in two different radiographs.

Saliency can look plausible for the wrong reasons: pneumonia correlates
with image brightness, contrast, positioning and acquisition details in
any single-hospital collection. A paediatric radiologist would need to
judge whether the model uses lung opacification or shortcuts.

## Limitations to state before anyone asks
1. **Not a diagnostic device.** No clinical validation, no calibration
   study, no regulatory approval. Research and education only, and
   `explain.py` repeats that on every run.
2. **Children aged 1–5, one hospital in Guangzhou, anterior-posterior
   views.** Performance on adults, Nigerian hospitals, other scanners,
   protocols or populations is unproven — local external validation is
   the key next step, not a bigger model.
3. **Only two classes.** Shown tuberculosis, COVID-19, a tumour, a
   rotated film or a non-chest image, the model still picks normal or
   pneumonia, possibly confidently.
4. **Patient proxy, not patient IDs** (above). Residual same-child
   leakage cannot be ruled out, so test metrics may be somewhat
   optimistic.
5. **The mirror resized images to 640×640 by stretching**, distorting
   aspect ratio, and I downsample further to 224×224. Fine detail a
   radiologist would use is discarded.
6. **Frozen backbone, single split.** Fine-tuning and grouped
   cross-validation are the natural robustness checks.
7. **Overconfident probabilities;** no calibration analysis beyond the
   Brier score and confidence summary.

## Likely questions and short answers
- "Why is your accuracy lower than papers reporting 95–99%?" — Those
  usually fine-tune large networks, often split by image (leaking
  children across splits), and sometimes report on the small official
  test folder. My random-split comparison shows the inflation on this
  exact protocol; the grouped number estimates performance on a new
  child, with a frozen phone-sized backbone.
- "Can it tell if my child has pneumonia?" — No. It is a research model
  trained on one hospital's images of 1–5-year-olds, with no clinical
  validation. That is the first limitation in the README and in every
  `explain.py` output.
- "Why not use the official train/test folders?" — The mirror I could
  download without an account had already re-split and resized the
  images, so the original folders were not recoverable from it. Pooling
  and re-splitting by filename proxy is the honest option with this
  source, and it gives a larger test set than the official 624.
- "What would make this stronger?" — Verified patient IDs (the Mendeley
  v3 release renames files with randomised patient IDs), grouped
  cross-validation, fine-tuning with proper augmentation, calibration,
  Grad-CAM reviewed by a paediatric radiologist, and external validation
  on scans from a different hospital — a Nigerian cohort would be the
  meaningful test for the setting I care about.
