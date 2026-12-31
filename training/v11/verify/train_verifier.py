"""Fit the three-class verifier for candidate E on retained training frames only."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import tempfile
import time

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(key, "2")
import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TRAINED = ROOT / "trained"
HARD = ROOT / "hard" / "background.json"
P = 48
D = 2 * P
OFFSETS = np.arange(P, dtype=np.int32) * 2 + 1 - P
CLASSES = ["background", "crop", "weed"]
SEED = 993
EPOCHS = 14
N_PER_CLASS = 8192
BATCH = 256
LR = .002
DECAY = .001


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checked_image(path, sha256, mode):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha256:
        raise ValueError(f"Digest mismatch for {path.name}")
    return cv2.imdecode(np.frombuffer(raw, np.uint8), mode)


def axis(left, right, side, limit):
    num = np.clip((left + right - 1) * P + OFFSETS * side, 0, (limit - 1) * D)
    i, weight = np.divmod(num, D)
    return i, np.minimum(i + 1, limit - 1), weight


def patch(rgb, box):
    """Reproduce verifier.js pixel centers, border replication and rounding."""
    x0, y0, x1, y1 = [math.floor(float(v) + .5) for v in box]
    if x0 >= x1 or y0 >= y1:
        raise ValueError(f"Invalid box {box}")
    side = 2 * max(8, x1 - x0, y1 - y0)
    h, w = rgb.shape[:2]
    xa, xb, wx = axis(x0, x1, side, w)
    ya, yb, wy = axis(y0, y1, side, h)
    wx, wy = wx[None, :, None], wy[:, None, None]
    top = rgb[ya[:, None], xa] * (D - wx) + rgb[ya[:, None], xb] * wx
    bot = rgb[yb[:, None], xa] * (D - wx) + rgb[yb[:, None], xb] * wx
    return ((top * (D - wy) + bot * wy + D * D // 2) // (D * D)).astype(np.uint8)


def read_hard(path, rows):
    train_names = {r["name"] for r, _ in rows}
    boxes = defaultdict(list)
    entries = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(entries, list):
        raise ValueError("background.json must contain an array")
    for rec in entries:
        name, box = rec["name"], tuple(rec["box"])
        if name not in train_names:
            raise ValueError(f"Mined box outside training split: {name}")
        if len(box) != 4 or any(type(v) is not int for v in box):
            raise ValueError(f"Expected integer xyxy box: {box}")
        if box not in boxes[name]:
            boxes[name].append(box)
    return boxes


def candidates(s, crops, plants):
    for c in crops(s):
        yield c["x"], c["y"], c["a"], c["b"], c["kind"], 1
    for x, y, a, b, label in plants(s):
        yield x, y, a, b, label, 2


def frame(job):
    r, s, targets, hard, n_random, lengths = job
    w, h = s["metadata"]["width"], s["metadata"]["height"]
    name = r["name"]
    if r["split"] != "train":
        raise ValueError(f"Nontraining frame {name}")
    if not (targets or hard or n_random):
        return []
    sem = checked_image(r["mask"], r["mask_sha256"], cv2.IMREAD_UNCHANGED)
    bgr = checked_image(r["file"], r["sha256"], cv2.IMREAD_COLOR)
    if sem.shape != (h, w) or bgr.shape != (h, w, 3):
        raise ValueError(f"Unexpected image shape for {name}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    result = []

    def add(box, category, source):
        edge = max(box[2] - box[0], box[3] - box[1])
        weight = (3 if source == "mined" else 1) if category == 0 else (2 if edge <= 46 else 1)
        result.append((patch(rgb, box), category, weight, source, edge))

    for x, y, a, b, label, category in targets:
        if np.any(sem[y:y+b, x:x+a] == label):
            add((x, y, x + a, y + b), category, "annotated")
    for box in hard:
        x, y, x1, y1 = box
        if not (0 <= x < x1 <= w and 0 <= y < y1 <= h):
            raise ValueError(f"Mined box outside {name}: {box}")
        if sem[y:y1, x:x1].any():
            raise ValueError(f"Mined box contains non-background pixels in {name}: {box}")
        add(box, 0, "mined")
    if n_random:
        # Reject any overlap with even unsupported or ignored annotations.
        avoid = []
        for det in s.get("ground_truth", {}).get("detections", []):
            x, y, a, b = [round(u*v) for u, v in zip(det["bounding_box"], (w, h, w, h))]
            avoid.append((x, y, x + a, y + b))
        rng = random.Random(f"{SEED}/{name}")
        for _ in range(32 * n_random):
            d = rng.choice(lengths)
            x, y = rng.randrange(d, w - d), rng.randrange(d, h - d)
            if sem[y-d:y+d, x-d:x+d].any():
                continue
            if any(x + d > l and y + d > t and x - d < a and y - d < b for l, t, a, b in avoid):
                continue
            x0, y0 = x - d // 2, y - d // 2
            add((x0, y0, x0 + d, y0 + d), 0, "random")
            n_random -= 1
            if not n_random:
                break
    return result


def prepare(workers, smoke=False):
    sys.path.insert(0, str(ROOT / "kit" / "work" / "detail"))
    from sources import gather, crops, plants
    rows = [(r, s) for r, s in gather() if r["split"] == "train"]
    if len({r["name"] for r, _ in rows}) != len(rows):
        raise ValueError("Duplicate training names")
    if smoke:
        # Include both plant classes in a small, reproducible training-only subset.
        weed_rows = [item for item in rows if any(max(o[2:4]) <= 46 for o in plants(item[1]))]
        crop_rows = [item for item in rows if any(max(c["a"], c["b"]) <= 46 for c in crops(item[1]))]
        rows = list({r["name"]: (r, s) for r, s in weed_rows[:4] + crop_rows[:4]}.values())
    hard = defaultdict(list) if smoke else read_hard(HARD, rows)
    n_mined = sum(map(len, hard.values()))
    if not smoke and not n_mined:
        raise ValueError("No mined training background boxes")
    lengths = []
    eligible = []
    for r, s in rows:
        items = [o for o in candidates(s, crops, plants) if min(o[2:4]) >= 4 and max(o[2:4]) <= 80]
        lengths.extend(max(o[2:4]) for o in items if max(o[2:4]) <= 46)
        eligible.append(items)
    # Top up the background pool to 4096 if mining yielded fewer proposals.
    n_random = len(rows) if smoke else max(0, 4096 - n_mined)
    order = list(range(len(rows)))
    random.Random(SEED).shuffle(order)
    counts = Counter(order[i % len(order)] for i in range(n_random))
    jobs = [(r, s, eligible[i], hard.get(r["name"], []), counts[i], lengths)
            for i, (r, s) in enumerate(rows)]
    samples, used, sessions, sources = [], set(), set(), Counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, group in enumerate(pool.map(frame, jobs)):
            if group:
                r = rows[i][0]
                used.add(r["name"])
                sessions.add(r["session"])
                samples.extend(group)
                sources.update(g[3] for g in group)
            if (i + 1) % 500 == 0:
                print("Frames visited", i + 1, "patches", len(samples), flush=True)
    x = np.stack([s[0] for s in samples])
    y = np.array([s[1] for s in samples], dtype=np.int64)
    weights = np.array([s[2] for s in samples], dtype=np.float64)
    edges = np.array([s[4] for s in samples])
    info = dict(training_frames=len(rows), contributing_frames=len(used),
                contributing_sessions=len(sessions), sources=dict(sources),
                classes={name: dict(total=int((y == k).sum()),
                                    lt30=int(((y == k) & (edges < 30)).sum()),
                                    le46=int(((y == k) & (edges <= 46)).sum()))
                         for k, name in enumerate(CLASSES)})
    print(json.dumps(info, indent=2), flush=True)
    return x, y, weights, info


class Verifier(nn.Module):
    def __init__(self):
        super().__init__()
        blocks = []
        inputs = 3
        for channels, stride in [(16, 2), (24, 1), (32, 2), (32, 1), (48, 2), (64, 1), (80, 2)]:
            blocks.extend([nn.Conv2d(inputs, channels, 3, stride, 1, bias=False),
                           nn.BatchNorm2d(channels), nn.ReLU(inplace=True)])
            inputs = channels
        # Retain the location of the proposed object against nearby plants.
        self.net = nn.Sequential(*blocks, nn.Flatten(), nn.Dropout(.2), nn.Linear(80 * 3 * 3, 3))

    def forward(self, rgb):
        return self.net((rgb - .4) * 4)


def augment(rgb):
    n = rgb.size(0)
    u = torch.rand(n, 10, device=rgb.device) * 2 - 1
    angle, scale = math.pi * u[:, 0], 1 + .16 * u[:, 1]
    c, s = angle.cos() * scale, angle.sin() * scale
    flip = torch.where(u[:, 2] > 0, 1., -1.)
    theta = torch.stack([c * flip, -s, .12 * u[:, 3], s * flip, c, .12 * u[:, 4]], 1)
    grid = F.affine_grid(theta.view(n, 2, 3), rgb.size(), align_corners=False)
    rgb = F.grid_sample(rgb, grid, padding_mode="border", align_corners=False)
    gains = 1 + .18 * u[:, 5:6] + .055 * u[:, 6:9]
    rgb = rgb * gains[:, :, None, None] + .05 * u[:, 9:10, None, None]
    return rgb.clamp_(0, 1)


def draw_indices(labels, weights, rng, n=N_PER_CLASS):
    batches = []
    for k in range(len(CLASSES)):
        ids = np.flatnonzero(labels == k)
        probs = weights[ids]
        if len(ids) == 0:
            raise ValueError(f"Missing training class {CLASSES[k]}")
        batches.append(rng.choice(ids, size=n, replace=True, p=probs / probs.sum()))
    return rng.permutation(np.concatenate(batches))


def fit(model, data, device, log):
    x, y, weights, _ = data
    pixels = torch.from_numpy(x).to(device)
    targets = torch.from_numpy(y).to(device)
    model.to(device).train()
    rng = np.random.default_rng(SEED)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=DECAY)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=LR, epochs=EPOCHS, steps_per_epoch=3*N_PER_CLASS//BATCH,
        pct_start=.1, cycle_momentum=False, div_factor=10., final_div_factor=10.)
    writer = csv.writer(log)
    writer.writerow(["epoch", "train_ce", "train_accuracy", "lr_end", "seconds"])
    for epoch in range(EPOCHS):
        t0 = time.perf_counter()
        totals = torch.zeros(2, device=device)
        ids = torch.from_numpy(draw_indices(y, weights, rng)).to(device)
        for batch in ids.split(BATCH):
            inputs = augment(pixels[batch].permute(0, 3, 1, 2).float() / 255)
            labels = targets[batch]
            optimizer.zero_grad(set_to_none=True)
            logits = model(inputs)
            loss = F.cross_entropy(logits, labels)
            loss.backward()
            optimizer.step()
            scheduler.step()
            totals[0] += loss.detach() * len(batch)
            totals[1] += (logits.detach().argmax(1) == labels).sum()
        ce, acc = (totals / len(ids)).tolist()
        if not math.isfinite(ce):
            raise FloatingPointError("Non-finite training loss")
        elapsed = time.perf_counter() - t0
        writer.writerow([epoch+1, ce, acc, scheduler.get_last_lr()[0], elapsed])
        log.flush()
        print(f"Epoch {epoch+1}/{EPOCHS}: train CE {ce:.4f}, accuracy {acc:.4f}, {elapsed:.1f}s", flush=True)
    return model.cpu().eval()


@torch.no_grad()
def export(model, path):
    import onnx
    import onnxruntime as ort
    model.cpu().eval()
    x = torch.rand(3, 3, P, P)
    torch.onnx.export(model, x, str(path), opset_version=17, dynamo=False,
                      input_names=["rgb"], output_names=["logits"],
                      dynamic_axes={"rgb": {0: "N"}, "logits": {0: "N"}})
    onnx.checker.check_model(str(path))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    for n in (1, 3, 32):
        inputs = torch.rand(n, 3, P, P)
        outputs = session.run(None, {"rgb": inputs.numpy()})[0]
        np.testing.assert_allclose(outputs, model(inputs).numpy(), rtol=2e-5, atol=2e-5)
    print("Verified dynamic ONNX batches 1, 3, 32", flush=True)


def smoke_test(model, workers, browser):
    x, y, weights, _ = prepare(workers, smoke=True)
    sample = draw_indices(y, weights, np.random.default_rng(SEED), n=2)
    np.testing.assert_array_equal(np.bincount(y[sample]), [2, 2, 2])
    batch = torch.from_numpy(x[sample]).permute(0, 3, 1, 2).float() / 255
    # Exercise the input pipeline without fitting on the data.
    assert torch.isfinite(model.eval()(augment(batch))).all()
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        path = Path(tmp) / "smoke.onnx"
        export(model, path)
        if browser:
            import subprocess
            yy, xx, channel = np.indices((91, 147, 3))
            rgb = ((xx * 17 + yy * 23 + channel * 79) % 256).astype(np.uint8)
            boxes = [[0, 0, 13, 17], [126, 76, 147, 91], [18.5, 37, 42, 59],
                     [15, 20, 92, 83], [7, 7, 10, 11], [65, 24, 95, 55]] * 6
            imgs = np.stack([patch(rgb, b) for b in boxes])
            tensors = torch.from_numpy(imgs).permute(0, 3, 1, 2).contiguous().float() / 255
            probs = model(tensors).softmax(1)[:, 2].detach().tolist()
            digest = hashlib.sha256(imgs.transpose(0, 3, 1, 2).tobytes()).hexdigest()
            fixture = dict(boxes=boxes, probs=probs, digest=digest)
            path.with_suffix(".json").write_text(json.dumps(fixture), encoding="utf-8")
            subprocess.run(["node", str(HERE / "check_browser.cjs"), str(path)], check=True)
    print("CPU smoke checks passed. No weights saved.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--smoke", action="store_true", help="Check data, model and ONNX on CPU only")
    parser.add_argument("--browser", action="store_true", help="Check Chrome WASM inference during --smoke")
    parser.add_argument("--export", action="store_true", help="Regenerate E.onnx from E.pt")
    args = parser.parse_args()
    if args.browser and not args.smoke:
        parser.error("--browser requires --smoke")
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    model = Verifier()
    if args.smoke:
        smoke_test(model, args.workers, args.browser)
        return
    target, onnx_path = TRAINED / "E.pt", TRAINED / "E.onnx"
    if args.export:
        checkpoint = torch.load(target, map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint["state_dict"])
        export(model, onnx_path)
        return
    if target.exists() or onnx_path.exists():
        raise FileExistsError("E.pt or E.onnx already exists. Use --export for ONNX regeneration.")
    if not HARD.is_file():
        raise FileNotFoundError(HARD)
    TRAINED.mkdir(exist_ok=True)
    device = torch.device(args.device)
    print("Device", device, torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU", flush=True)
    data = prepare(args.workers)
    meta = dict(classes=CLASSES, patch=P, context=2, seed=SEED, optimizer="AdamW",
                max_lr=LR, weight_decay=DECAY, schedule="OneCycleLR", epochs=EPOCHS,
                batch=BATCH, draws_per_class_per_epoch=N_PER_CLASS, data=data[3],
                hard_sha256=sha(HARD), parameters=sum(p.numel() for p in model.parameters()),
                torch=str(torch.__version__), opencv=cv2.__version__, numpy=np.__version__)
    with (TRAINED / "E.csv").open("w", newline="", encoding="utf-8") as log:
        fit(model, data, device, log)
    torch.save(dict(state_dict=model.state_dict(), meta=meta), target)
    (TRAINED / "E.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    export(model, onnx_path)
    print("Done", target, onnx_path, flush=True)


if __name__ == "__main__":
    main()
