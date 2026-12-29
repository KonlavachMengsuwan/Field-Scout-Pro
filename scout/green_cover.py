"""Evaluate Field Scout Pro's fixed RGB vegetation-cover rule on PhenoBench 1.1.

Use the original labeled split ZIP. No extraction, downloads or model files.
The optional --tuning flag replays only the final train-only threshold sweep.
Only aggregate results go to standard output.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import random
from zipfile import ZipFile

import cv2
import numpy as np


# SHA-256 of the displayed validation example's original image basename.
DEMO = "fea136bbd02f73e20a817d8484cbdf43a98b9811ed9ebf39d2aab41530c0d627"
TRAIN_CUTOFFS = (20, 22, 23, 24, 25, 26, 27, 28, 30)
DEFAULT_CUTOFF = 25
SEED = 6108


def gather_members(archive, split):
    """Support either an enclosing dataset directory or split directories at root."""
    members = {}
    anchor = f"/{split}/images/"
    for name in archive.namelist():
        if anchor not in "/" + name or not name.lower().endswith(".png"):
            continue
        key = name.rsplit("/", 1)[-1]
        if key in members:
            raise ValueError(f"Duplicate image in the {split} split")
        members[key] = (name, name.rsplit("/images/", 1)[0] + "/semantics/" + key)
    expected = 1407 if split == "train" else 772
    if len(members) != expected:
        raise ValueError(f"Expected {expected} {split} images, got {len(members)}")
    images = sorted(members)
    if split == "train":
        random.Random(SEED).shuffle(images)
        images = images[:210]
    else:
        images = [key for key in images if sha256(key.encode()).hexdigest() != DEMO]
        if len(images) != 771:
            raise ValueError("The validation demo exclusion did not match exactly once")
    return [members[key] for key in images]


def score_frame(archive, pair, tuning):
    photo, semantic = pair
    image = cv2.imdecode(np.frombuffer(archive.read(photo), np.uint8), cv2.IMREAD_COLOR)
    label = cv2.imdecode(np.frombuffer(archive.read(semantic), np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None or label is None or image.shape != (1024, 1024, 3) or label.shape != (1024, 1024):
        raise ValueError("Expected full resolution 1024 by 1024 images and semantic labels")
    if label.max() > 4:
        raise ValueError("Unexpected semantic ID")

    # OpenCV returns BGR. Signed arithmetic reproduces JavaScript number math.
    blue, green, red = [channel.astype(np.int16) for channel in cv2.split(image)]
    exg = 2 * green - red - blue
    target = label > 0  # IDs 1–4, including partially visible vegetation.
    reference = np.count_nonzero(target)
    result = {}
    checks = [("raw", green >= 16)]
    if tuning:
        for ratio in (8, 9):
            checks.append((f"ratio_{ratio}", (green >= 16) & (10 * green >= ratio * red) & (green > blue)))
    for threshold in TRAIN_CUTOFFS if tuning else (DEFAULT_CUTOFF,):
        proposed = exg >= threshold
        for variant, gate in checks:
            mask = proposed & gate
            hit = np.count_nonzero(target & mask)
            result[f"{variant}_{threshold}"] = (hit, np.count_nonzero(mask), reference, label.size)
    return result


def summarize(rows):
    a = np.array(rows, dtype=np.int64)
    tp, predicted, reference, pixels = map(int, a.sum(axis=0))
    union = reference + predicted - tp
    frame_union = a[:, 1] + a[:, 2] - a[:, 0]
    valid = frame_union > 0
    cover_error_pp = 100.0 * (a[:, 1] - a[:, 2]) / a[:, 3]
    return {
        "photos": len(rows),
        "pixels": pixels,
        "true_positive": tp,
        "false_positive": predicted - tp,
        "false_negative": reference - tp,
        "true_negative": pixels - union,
        "pooled_iou": tp / union,
        "pooled_precision": tp / predicted,
        "pooled_recall": tp / reference,
        "pooled_f1": 2 * tp / (predicted + reference),
        "mean_per_photo_iou": float(np.mean(a[valid, 0] / frame_union[valid])),
        "photos_with_nonempty_union": int(valid.sum()),
        "mean_labeled_cover_pct": 100.0 * reference / pixels,
        "mean_estimated_cover_pct": 100.0 * predicted / pixels,
        "cover_mae_pp": float(np.abs(cover_error_pp).mean()),
        "cover_bias_pp": float(cover_error_pp.mean()),
        "cover_p95_absolute_error_pp": float(np.percentile(np.abs(cover_error_pp), 95)),
    }


def run(path, tuning=False, workers=4):
    cv2.setNumThreads(1)
    split = "train" if tuning else "val"
    with ZipFile(path) as archive, ThreadPoolExecutor(max_workers=workers) as pool:
        pairs = gather_members(archive, split)
        rows = list(pool.map(lambda p: score_frame(archive, p, tuning), pairs))
    scores = {key: summarize([row[key] for row in rows]) for key in rows[0]}
    if tuning:
        ranking = sorted(scores, key=lambda k: scores[k]["pooled_iou"], reverse=True)
        return {"split": "train", "photos": len(rows), "seed": SEED, "highest_iou": ranking[0],
                "pooled_iou": {key: scores[key]["pooled_iou"] for key in ranking}}
    key = f"raw_{DEFAULT_CUTOFF}"
    result = {"dataset": "PhenoBench 1.1", "split": "val", "excluded_demo": 1,
              "green_min_inclusive": 16, "exg_min_inclusive": DEFAULT_CUTOFF,
              "all": scores[key], "by_collection_date_in_order": []}
    # PhenoBench uses sortable month-day prefixes. Publish no image names.
    dates = [name.rsplit("/", 1)[-1][:5] for name, _ in pairs]
    for date in sorted(set(dates)):
        result["by_collection_date_in_order"].append(
            summarize([row[key] for row, d in zip(rows, dates) if d == date]))
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("archive", type=Path, help="Local PhenoBench 1.1 ZIP")
    ap.add_argument("--tuning", action="store_true", help="Replay training subset sweep only")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    print(json.dumps(run(args.archive, args.tuning, args.workers), indent=2, allow_nan=False))
