"""Prepare RGB frames and visible leaf masks from SoyCotton v3.

Thiago H. Segreto, Juliano D. Negri, Paulo H. Polegato, João Manoel Herrera
Pinheiro, Ricardo V. Godoy and Marcelo Becker, A Leaf-Level Dataset for
Soybean–Cotton Detection and Segmentation, https://doi.org/10.6084/m9.figshare.28466636.v3
CC BY 4.0, https://creativecommons.org/licenses/by/4.0/
Dataset license and description https://doi.org/10.1038/s41597-026-07092-8

Put SoyCotton.zip from https://ndownloader.figshare.com/files/52692680 in
the target directory, then run python seven/soy.py <directory>.
Tested with Python 3.12, NumPy 1.26.4 and OpenCV 4.11.0.
The archive contains 640 JPEGs and no fixed partitions. The split here
groups visually similar views. It cannot certify independent farms or dates.
The group indices in statistics.json are zero-based in COCO image ID order.
The derived arrays rotate portrait photos clockwise, resize full frames,
resolve overlapping labels and assign local IDs and new study partitions.
Each uint8 array has shape [N,408,544,5]. The channels are red, green, blue,
class (0 background, 1 soy, 2 cotton) and per-image leaf ID (0 background).
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import zipfile

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import cv2
import numpy as np

W, H = 544, 408
SOURCE = "77468a0f5ae6f1a8e21bb80242ddb5007c79e9062276b1358ae056ef359ec770"
MD5 = "843740e2c003d395dd42cd7dbb68c90b"
SPLIT = "1517007f6e73d338882d8fa63b047b9290e910e725d7d95f7c81cd93987dae25"
ROOT = "SoyCotton/images/"


def verify(path):
    a, b = hashlib.sha256(), hashlib.md5(usedforsecurity=False)
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024**2), b""):
            a.update(chunk)
            b.update(chunk)
    if a.hexdigest() != SOURCE or b.hexdigest() != MD5:
        raise ValueError("Expected unmodified SoyCotton version 3 archive")


def partition(images, labels, thumbs):
    """Keep visually similar frames together. Source UUIDs have no session IDs."""
    n = len(images)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            i = parent[i]
        return int(i)

    def normalize(x):
        x = x.reshape(n, -1).astype(np.float32)
        x -= x.mean(1, keepdims=True)
        return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-6)

    # Correlation of downsampled intensities across rotations, reflections and
    # small translations. Use only pixels for this screen, never predictions.
    base = normalize(thumbs[:, 2:30, 2:30])
    similarity = np.zeros((n, n), dtype=np.float32)
    for data in (thumbs, thumbs[:, ::-1]):
        for k in range(4):
            view = np.rot90(data, k, axes=(1, 2))
            for y in (0, 2, 4):
                for x in (0, 2, 4):
                    target = normalize(view[:, y:y+28, x:x+28])
                    np.maximum(similarity, base @ target.T, out=similarity)
    for i, j in zip(*np.where(similarity >= 0.70)):
        a, b = find(i), find(j)
        parent[max(a, b)] = min(a, b)

    groups = defaultdict(list)
    for i in range(n):
        groups[find(i)].append(i)

    # Stratify by soybean only, cotton only and mixed foliage. Within strata
    # keep related views together, and spread sparse and dense frames across
    # the three sets. Fixed SHA-256 tie-breaking avoids Python hash seeds.
    def stratum(i):
        return tuple(sorted({a["category_id"] for a in labels[images[i]["id"]]}))

    def key(g):
        return hashlib.sha256(("soy-v3/" + images[g[0]]["file_name"]).encode()).hexdigest()

    bins = defaultdict(list)
    for g in groups.values():
        bins[Counter(stratum(i) for i in g).most_common(1)[0][0]].append(g)
    result = {"train": [], "val": [], "test": []}
    for kind, members in sorted(bins.items()):
        total = sum(map(len, members))
        take = round(total/8)
        targets = {"train": total-2*take, "val": take, "test": take}
        used = Counter()
        def rank(g):
            count = sum(len(labels[images[i]["id"]]) for i in g)
            return -len(g), -count, key(g)
        for g in sorted(members, key=rank):
            available = [s for s in result if used[s]+len(g) <= targets[s]]
            s = min(available, key=lambda s: (used[s] + len(g)*0.5) / targets[s])
            result[s].extend(g)
            used[s] += len(g)
    for ids in result.values():
        ids.sort()
    assert sorted(i for ids in result.values() for i in ids) == list(range(n))
    for s, ids in result.items():
        other = [i for k in result if k != s for i in result[k]]
        assert similarity[np.ix_(ids, other)].max() < 0.70
    return result, [g for g in groups.values() if len(g) > 1]


def sample(image, annotations, raw):
    rgb = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    h, w = image["height"], image["width"]
    assert rgb.shape == (h, w, 3) and len(annotations) < 255
    portrait = h > w
    dw, dh = (H, W) if portrait else (W, H)
    assert w*dh == h*dw
    # Sample the original column-major COCO runs directly at output pixel
    # centers. The exporter flags all individual leaves as iscrowd=1.
    sy = (np.arange(dh)*2+1)*h // (2*dh)
    sx = (np.arange(dw)*2+1)*w // (2*dw)
    index = sx[None, :] * h + sy[:, None]
    ids = np.zeros((dh, dw), np.uint8)
    classes = [0]
    overlaps = 0
    for i, ann in enumerate(sorted(annotations, key=lambda a: (-a["area"], a["id"])), 1):
        rle = ann["segmentation"]
        counts = np.asarray(rle["counts"], dtype=np.int32)
        end = np.cumsum(counts)
        assert rle["size"] == [h, w] and end[-1] == w*h and counts[1::2].sum() == ann["area"]
        classes.append(ann["category_id"])
        x, y, width, height = ann["bbox"]
        l, r = np.searchsorted(sx, [x, x+width])
        t, b = np.searchsorted(sy, [y, y+height])
        inside = np.searchsorted(end, index[t:b, l:r], side="right") % 2 == 1
        region = ids[t:b, l:r]
        overlaps += np.count_nonzero(region[inside])
        region[inside] = i
    # Remap IDs after resolving overlaps. A smaller source mask wins, then
    # the larger COCO annotation ID. Keep disconnected visible pieces together.
    kept = np.flatnonzero(np.bincount(ids.ravel(), minlength=len(classes)))
    assert kept[0] == 0
    remap = np.zeros(len(classes), np.uint8)
    remap[kept] = np.arange(len(kept), dtype=np.uint8)
    sem = np.asarray(classes, dtype=np.uint8)[ids]
    out = np.empty((dh, dw, 5), np.uint8)
    out[:, :, :3] = cv2.resize(rgb, (dw, dh), interpolation=cv2.INTER_AREA)[:, :, ::-1]
    out[:, :, 3] = sem
    out[:, :, 4] = remap[ids]
    if portrait:
        out = np.rot90(out, -1)
    assert np.array_equal(out[:, :, 3] > 0, out[:, :, 4] > 0)
    return out, Counter(classes[k] for k in kept[1:]), overlaps


def prepare(folder, workers):
    if not __debug__:
        raise RuntimeError("Run with Python assertions enabled for data validation.")
    path = folder / "SoyCotton.zip"
    verify(path)
    cv2.setNumThreads(1)
    with zipfile.ZipFile(path) as archive, ThreadPoolExecutor(workers) as pool:
        coco = json.loads(archive.read("SoyCotton/annotations/coco.json"))
        images = sorted(coco["images"], key=lambda i: i["id"])
        assert len(images) == 640 and len(coco["annotations"]) == 12411
        assert {k["id"]: k["name"] for k in coco["categories"]} == {1:"soy", 2:"cotton"}
        labels = defaultdict(list)
        for a in coco["annotations"]:
            labels[a["image_id"]].append(a)

        def fetch(i):
            return archive.read(ROOT + images[i]["file_name"])

        def thumb(i):
            raw = fetch(i)
            image = cv2.imdecode(np.frombuffer(raw,np.uint8), cv2.IMREAD_REDUCED_GRAYSCALE_4)
            return cv2.resize(image,(32,32), interpolation=cv2.INTER_AREA), hashlib.sha256(raw).digest()

        thumbnails, hashes = zip(*pool.map(thumb, range(len(images))))
        assert len(set(hashes)) == len(images)
        split, groups = partition(images, labels, np.stack(thumbnails))
        keys = {k:[images[i]["file_name"] for i in ids] for k, ids in split.items()}
        encoded = json.dumps(keys, sort_keys=True, separators=(",", ":")).encode()
        if hashlib.sha256(encoded).hexdigest() != SPLIT:
            raise RuntimeError("Partition differs from the study. Check OpenCV and NumPy versions.")
        print("Related groups", len(groups), "frames", sum(map(len,groups)), flush=True)
        stats = {"zip_sha256": SOURCE, "groups": groups, "splits": {}}
        def convert(i):
            return sample(images[i], labels[images[i]["id"]], fetch(i))

        for s, ids in split.items():
            tmp = folder / (s + ".part")
            dst = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8, shape=(len(ids), H, W, 5))
            totals = Counter()
            overlap = 0
            for row, (array, counts, pixels) in enumerate(pool.map(convert, ids)):
                assert sum(counts.values()) == len(labels[images[ids[row]]["id"]]), "Leaf lost during resize"
                dst[row] = array
                totals.update(counts)
                overlap += pixels
            dst.flush()
            del dst
            tmp.replace(folder/(s+".npy"))
            stats["splits"][s] = dict(frames=len(ids), source_leaves=sum(len(labels[images[i]["id"]]) for i in ids),
                                       soybean=totals[1], cotton=totals[2], overwritten_pixels=overlap)
            print(s, stats["splits"][s], flush=True)
        for name, value in [("keys", keys), ("statistics", stats)]:
            (folder/(name+".json")).write_text(json.dumps(value, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=Path(__file__).resolve().parents[1]/"soy")
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    prepare(args.folder, args.workers)
