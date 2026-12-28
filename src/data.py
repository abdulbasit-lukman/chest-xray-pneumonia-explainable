"""Dataset loading and splitting for the chest X-ray pneumonia data.

Source: the Kermany et al. paediatric chest X-ray collection (Guangzhou
Women and Children's Medical Center; children aged 1-5), originally released
on Mendeley Data (doi:10.17632/rscbjbr9sj.2, CC BY 4.0) and described in
Kermany et al. 2018, *Cell* 172(5):1122-1131. I download the Hugging Face
mirror ``keremberke/chest-xray-classification`` because it needs no account
(no Kaggle login); its README states CC BY 4.0 and traces the images to the
same Mendeley release via Kaggle/Roboflow. That mirror re-split the images
(train/valid/test) and resized them to 640x640 (stretch), so I pool all
three of its splits, remove exact-duplicate files, and make my own
stratified train/validation/test split. Raw data is not redistributed in
this repo (``data/`` is gitignored).

Patient identifiers: the release has no official patient ID column, but
filenames retain the original numbering (``person1234_bacteria_5678`` for
pneumonia, ``IM-0115-0001`` / ``NORMAL2-IM-0115-0001`` for normal). In the
original Kaggle/Mendeley layout those numbers were assigned per folder, so
the same number in different original folders can be a different child,
while images of one child within a folder share a number. The mirror
re-split the images and lost the original folder provenance, so I group
conservatively by the filename number alone: every image sharing a number
lands in the same partition. That can merge two different children into
one group (harmless: it only makes the split stricter), and it keeps any
child whose images share a number on one side of the split. What it
cannot catch is a child appearing under two different numbers, or under
both schemes (a normal ``IM-`` image and a pneumonia ``person`` image).
So this is a grouped split by a filename-derived patient proxy, not a
verified patient-level split, and the metrics should be read that way.
Exact duplicates are also removed (by SHA-256 of the file bytes); none
were found in this mirror.
"""
from __future__ import annotations

import hashlib
import os
import re
import zipfile
from collections import Counter

import numpy as np

CLASSES = ["normal", "pneumonia"]  # index 1 = pneumonia (positive class)
_SOURCE_DIRS = {"NORMAL": 0, "PNEUMONIA": 1}
MIRROR_SPLITS = ("train", "valid", "test")


def _sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def patient_proxy_group(member_name: str, label: int) -> str:
    """Filename-derived patient proxy (see module docstring for caveats).

    Pneumonia: ``person1234_bacteria_5678`` -> ``pneumonia-person1234``.
    Normal: ``IM-0115-0001`` and ``NORMAL2-IM-0115-0001`` -> ``normal-im0115``
    (the NORMAL2 prefix is ignored, conservatively merging those numbers).
    Unrecognised names fall back to their own unique group.
    """
    name = member_name.split("/")[-1]
    if label == 1:
        m = re.match(r"person(\d+)_", name)
        if m:
            return f"pneumonia-person{m.group(1)}"
    else:
        m = re.match(r"(?:NORMAL2-)?IM-(\d+)-", name)
        if m:
            return f"normal-im{m.group(1)}"
    return f"unique-{name}"


def load_records(data_dir: str) -> tuple[list[dict], dict]:
    """Pool the mirror's three zips into de-duplicated records.

    Returns (records, audit) where each record is
    {id, label, source_split, member, zip_path, sha256} and audit counts
    images per class/split plus exact duplicates removed. Image bytes are
    read on demand with :func:`read_image_bytes`, so indexing stays cheap.
    """
    records: list[dict] = []
    seen: dict[str, dict] = {}
    audit = {"per_source_split": {}, "exact_duplicates_removed": 0,
             "duplicate_examples": []}
    for split in MIRROR_SPLITS:
        zip_path = os.path.join(data_dir, f"{split}.zip")
        if not os.path.exists(zip_path):
            raise FileNotFoundError(
                f"{zip_path} not found. Download instructions are in README.md."
            )
        counts = Counter()
        with zipfile.ZipFile(zip_path) as zf:
            for name in sorted(zf.namelist()):
                parts = [p for p in name.split("/") if p]
                label = next((_SOURCE_DIRS[p.upper()] for p in parts
                              if p.upper() in _SOURCE_DIRS), None)
                if label is None or not name.lower().endswith(
                        (".jpg", ".jpeg", ".png")):
                    continue
                raw = zf.read(name)
                digest = _sha256(raw)
                counts[CLASSES[label]] += 1
                if digest in seen:
                    audit["exact_duplicates_removed"] += 1
                    if len(audit["duplicate_examples"]) < 5:
                        audit["duplicate_examples"].append(
                            {"kept": seen[digest]["id"],
                             "removed": f"{split}:{name}"})
                    continue
                record = {
                    "id": f"{split}:{name}",
                    "label": label,
                    "group": patient_proxy_group(name, label),
                    "source_split": split,
                    "member": name,
                    "zip_path": zip_path,
                    "sha256": digest,
                }
                seen[digest] = record
                records.append(record)
        audit["per_source_split"][split] = dict(counts)
    audit["pooled_unique_images"] = len(records)
    from collections import Counter as _Counter
    _groups = _Counter(r["group"] for r in records)
    audit["filename_proxy_groups"] = len(_groups)
    audit["images_per_proxy_group_max"] = max(_groups.values())
    audit["proxy_groups_with_multiple_images"] = sum(
        1 for v in _groups.values() if v > 1)
    audit["pooled_per_class"] = {
        CLASSES[c]: sum(1 for r in records if r["label"] == c)
        for c in range(len(CLASSES))
    }
    return records, audit


def read_image_bytes(record: dict) -> bytes:
    with zipfile.ZipFile(record["zip_path"]) as zf:
        return zf.read(record["member"])


def decode_image(record: dict):
    import io

    from PIL import Image

    return Image.open(io.BytesIO(read_image_bytes(record))).convert("L")


def grouped_split(records, seed=42, fractions=(0.70, 0.15, 0.15)):
    """Train/val/test split grouped by filename-derived patient proxy.

    Groups are shuffled within each class (seeded) and assigned whole to a
    partition until its image quota is reached, so class ratios stay close
    to the pooled ratio while no proxy group crosses partitions. Zero
    group overlap and zero content-hash overlap are asserted.
    """
    rng = np.random.default_rng(seed)
    splits = {"train": [], "val": [], "test": []}
    for cls in range(len(CLASSES)):
        by_group: dict[str, list[dict]] = {}
        for r in records:
            if r["label"] == cls:
                by_group.setdefault(r["group"], []).append(r)
        groups = sorted(by_group)
        order = [groups[i] for i in rng.permutation(len(groups))]
        total = sum(len(by_group[g]) for g in order)
        quotas = {"train": fractions[0] * total,
                  "val": fractions[1] * total,
                  "test": float("inf")}
        current, filled = "train", 0
        for g in order:
            if filled >= quotas[current] and current != "test":
                current = "val" if current == "train" else "test"
                filled = 0
            splits[current].extend(by_group[g])
            filled += len(by_group[g])
    group_sets = {k: {r["group"] for r in v} for k, v in splits.items()}
    assert not (group_sets["train"] & group_sets["val"])
    assert not (group_sets["train"] & group_sets["test"])
    assert not (group_sets["val"] & group_sets["test"])
    hashes = {k: {r["sha256"] for r in v} for k, v in splits.items()}
    assert not (hashes["train"] & hashes["val"])
    assert not (hashes["train"] & hashes["test"])
    assert not (hashes["val"] & hashes["test"])
    assert sum(len(v) for v in splits.values()) == len(records)
    return splits


def random_split(records, seed=42, fractions=(0.70, 0.15, 0.15)):
    """Naive stratified image-level split (leaky) — comparison only.

    Images sharing a filename proxy group (plausibly the same child) can
    land on both sides, which is exactly the leakage the grouped split
    avoids; reported only to size that effect.
    """
    rng = np.random.default_rng(seed)
    splits = {"train": [], "val": [], "test": []}
    for cls in range(len(CLASSES)):
        group = sorted((r for r in records if r["label"] == cls),
                       key=lambda r: r["id"])
        order = [group[i] for i in rng.permutation(len(group))]
        n = len(order)
        n_train = int(round(fractions[0] * n))
        n_val = int(round(fractions[1] * n))
        splits["train"].extend(order[:n_train])
        splits["val"].extend(order[n_train:n_train + n_val])
        splits["test"].extend(order[n_train + n_val:])
    return splits


def summarise(records) -> dict:
    labels = Counter(r["label"] for r in records)
    return {
        "images": len(records),
        "filename_proxy_groups": len({r["group"] for r in records}),
        **{CLASSES[i]: labels.get(i, 0) for i in range(len(CLASSES))},
    }
