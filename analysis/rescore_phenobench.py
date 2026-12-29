"""Re-score the authors' PhenoBench semantic validation predictions offline.

Source: Weyler et al. (2024), PhenoBench, IEEE TPAMI 46(12), 9583–9594.
Labels: https://www.phenobench.org/dataset.html
Prediction ZIPs: https://github.com/PRBonn/phenobench-baselines#predictions
Use the Semantic Segmentation / Validation links for ERFNet and DeepLabV3+.
Supply three original local files. No downloads, extraction or model execution.
Standard output contains only aggregate statistics and input fingerprints.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np


# Content hash for all 772 validation targets, independent of ZIP compression.
LABEL_HASH = "f30f2e2c872c73716c2c7ecba19bf5c159f704b967bd5854e97aa9a7683156ba"
PREDICTION_HASHES = {
    "ERFNet": "2e21129799861b2683a76028cfcc4e719b82dc183b02c408f4b49c4277dd6ada",
    "DeepLabV3+": "846f67be3e331f8b1ff85deae2d90ab1bcf8fe568015445640a9496ba331ed13",
}
# Same excluded validation example as scout/make_beet.py and scout/green_cover.py.
DEMO_HASH = "fea136bbd02f73e20a817d8484cbdf43a98b9811ed9ebf39d2aab41530c0d627"
MERGE_PARTIAL = np.array([0, 1, 2, 1, 2], dtype=np.uint8)


def check_prediction(path, model):
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != PREDICTION_HASHES[model]:
        raise ValueError(f"{model} archive mismatch. Use the original validation ZIP.")


def members(archive):
    by_key = {}
    for entry in archive.infolist():
        parts = entry.filename.split("/")
        if parts[-3:-1] != ["val", "semantics"] or not parts[-1].endswith(".png"):
            continue
        key = parts[-1]
        if key in by_key:
            raise ValueError("Duplicate validation mask filename")
        by_key[key] = entry
    if len(by_key) != 772:
        raise ValueError(f"Expected 772 validation masks, received {len(by_key)}")
    return by_key


def decode(archive, entry, maximum, dtype):
    image = cv2.imdecode(np.frombuffer(archive.read(entry), np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None or image.shape != (1024, 1024) or image.dtype != dtype:
        raise ValueError("Expected a 1024 by 1024 mask with the original bit depth")
    if image.max() > maximum:
        raise ValueError("Unexpected class index")
    return image


def summarize(frames, classes):
    matrices = np.stack(frames)
    pooled = matrices.sum(axis=0)
    # Rows are reference classes. Columns are predicted classes.
    reference = matrices.sum(axis=2)
    predicted = matrices.sum(axis=1)
    pixels = matrices.sum(axis=(1, 2))
    errors = 100.0 * (predicted - reference) / pixels[:, None]
    tp = np.diag(pooled)
    iou = tp / (pooled.sum(axis=0) + pooled.sum(axis=1) - tp)
    metrics = {}
    for i, label in enumerate(classes):
        metrics[label] = {
            "iou": float(iou[i]),
            "precision": float(tp[i] / pooled[:, i].sum()),
            "recall": float(tp[i] / pooled[i, :].sum()),
            "cover_mae_percentage_points": float(np.abs(errors[:, i]).mean()),
            "signed_cover_error_percentage_points": float(errors[:, i].mean()),
        }
    return {
        "pixels": int(pixels.sum()),
        "classes": metrics,
        "mean_iou_all_classes": float(iou.mean()),
        "confusion_reference_rows_prediction_columns": pooled.tolist(),
    }


def evaluate(phenobench, erfnet, deeplab):
    paths = {"ERFNet": erfnet, "DeepLabV3+": deeplab}
    for model, path in paths.items():
        check_prediction(path, model)
    labels = sha256()
    semantic = {model: [] for model in paths}
    binary = {model: [] for model in paths}
    with ZipFile(phenobench) as source, ZipFile(erfnet) as erf, ZipFile(deeplab) as dl:
        targets = members(source)
        archives = {"ERFNet": erf, "DeepLabV3+": dl}
        predictions = {model: members(z) for model, z in archives.items()}
        if any(group.keys() != targets.keys() for group in predictions.values()):
            raise ValueError("The three validation file lists differ")
        for key in sorted(targets):
            raw = decode(source, targets[key], 4, np.uint16)
            labels.update(key.encode("utf-8") + b"\0")
            labels.update(raw.astype("<u2", copy=False).tobytes())
            if sha256(key.encode("utf-8")).hexdigest() == DEMO_HASH:
                continue
            reference = MERGE_PARTIAL[raw]
            for model, archive in archives.items():
                output = decode(archive, predictions[model][key], 2, np.uint8)
                pairs = reference * 3 + output
                # Match the lower-right sample of each 2x2 block in make_beet.py.
                sampled = pairs[1::2, 1::2].ravel()
                semantic[model].append(np.bincount(sampled, minlength=9).reshape(3, 3))
                # Match the native-resolution, vegetation-only green-cover target.
                full = np.bincount(pairs.ravel(), minlength=9).reshape(3, 3)
                binary[model].append(np.array([
                    [full[0, 0], full[0, 1:].sum()],
                    [full[1:, 0].sum(), full[1:, 1:].sum()],
                ]))
    if labels.hexdigest() != LABEL_HASH:
        raise ValueError("PhenoBench validation label content mismatch")
    if any(len(frames) != 771 for frames in semantic.values()):
        raise ValueError("Expected exactly one demonstration image to be excluded")
    return {
        "dataset": "PhenoBench 1.1",
        "split": "val",
        "images": 771,
        "excluded_demo": 1,
        "validation_label_content_sha256": labels.hexdigest(),
        "prediction_archive_sha256": PREDICTION_HASHES,
        "semantic_512": {
            name: summarize(rows, ("background", "beet", "weed"))
            for name, rows in semantic.items()
        },
        "vegetation_1024": {
            name: summarize(rows, ("background", "vegetation"))
            for name, rows in binary.items()
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phenobench", type=Path, help="Local labeled PhenoBench 1.1 ZIP")
    parser.add_argument("erfnet", type=Path, help="Original erfnet-val.zip")
    parser.add_argument("deeplab", type=Path, help="Original deeplab-val.zip")
    args = parser.parse_args()
    print(json.dumps(evaluate(args.phenobench, args.erfnet, args.deeplab), indent=2, allow_nan=False))
