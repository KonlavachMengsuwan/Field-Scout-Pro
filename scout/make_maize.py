"""Prepare WeedsGalore RGB data for the independent maize segmentation model.

Run with Python 3.10+, NumPy and OpenCV. Obtain weedsgalore-dataset.zip from
https://doidata.gfz.de/weedsgalore_e_celikkan_2024/ and leave the archive intact.

Source images and labels: E. Celikkan, T. Kunzmann, Y. Yeskaliyev, S. Itzerott,
N. Klein and M. Herold (2025), WeedsGalore. CC BY 4.0.
https://arxiv.org/abs/2502.13103 | https://creativecommons.org/licenses/by/4.0/
Changes: only the R, G and B bands are used. Their 16-bit pixel values are
rounded to 8 bits. Four weed labels are merged. Original splits are retained.
"""

import argparse
import hashlib
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np


SOURCE = "https://doidata.gfz.de/weedsgalore_e_celikkan_2024/weedsgalore-dataset.zip"
SHA256 = "5d8395c274d990cd8fbfa728445f65c398be2b5d777bd5145eb9ae5ca4d9b68c"
ROOT = "weedsgalore-dataset/"
SPLITS = {"train": 104, "val": 26, "test": 26}
HEIGHT = WIDTH = 600


def check_archive(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    print("Source SHA-256", digest.hexdigest(), flush=True)
    if SHA256 and digest.hexdigest() != SHA256:
        raise ValueError(f"Unexpected archive bytes. Check the original release at {SOURCE}")


def read_band(archive, name, dtype):
    data = np.frombuffer(archive.read(ROOT + name), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if image is None or image.shape != (HEIGHT, WIDTH) or image.dtype != dtype:
        raise ValueError(f"Unexpected data in {name}")
    return image


def read_splits(archive):
    seen = set()
    groups = {}
    for split, expected in SPLITS.items():
        keys = archive.read(ROOT + f"splits/{split}.txt").decode("utf-8").splitlines()
        if len(keys) != expected or len(set(keys)) != expected or seen.intersection(keys):
            raise ValueError(f"Duplicate or unexpected image IDs in {split}")
        groups[split] = keys
        seen.update(keys)
    return groups


def convert(archive, keys):
    records = np.empty((len(keys), HEIGHT, WIDTH, 4), dtype=np.uint8)
    for record, key in zip(records, keys):
        folder = key[:10]
        for c, band in enumerate("RGB"):
            raw = read_band(archive, f"{folder}/images/{key}_{band}.png", np.uint16)
            # Round half up in 32-bit arithmetic to avoid overflow at sensor white.
            record[..., c] = ((raw.astype(np.uint32) + 128) // 257).astype(np.uint8)
        labels = read_band(archive, f"{folder}/semantics/{key}.png", np.uint8)
        if labels.max() > 5:
            raise ValueError(f"Unexpected semantic label in {key}")
        record[..., 3] = np.minimum(labels, 2)
    return records


def main():
    parser = argparse.ArgumentParser(description="Prepare 600x600 WeedsGalore RGB and class-ID arrays.")
    parser.add_argument("archive", type=Path, nargs="?", default=Path("weedsgalore-dataset.zip"))
    parser.add_argument("--out", type=Path, default=Path("."), help="Output directory for NumPy arrays")
    args = parser.parse_args()
    check_archive(args.archive)
    args.out.mkdir(parents=True, exist_ok=True)
    with ZipFile(args.archive) as source:
        for split, keys in read_splits(source).items():
            data = convert(source, keys)
            target = args.out / f"{split}.npy"
            np.save(target, data, allow_pickle=False)
            print(f"Wrote {target.name}  {data.shape}  {data.dtype}", flush=True)
            del data


if __name__ == "__main__":
    main()
