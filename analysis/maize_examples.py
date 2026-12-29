"""Plot two test images with the browser model's class maps and pixel errors.

Usage: python analysis/maize_examples.py /path/to/weedsgalore-dataset.zip
Uses the original, hash-checked test split and the local WebAssembly engine.
Requires NumPy, OpenCV, Matplotlib and Node.js. No network access.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Rectangle
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCOUT = ROOT / "scout"
sys.path.insert(0, str(SCOUT))
import make_maize  # noqa: E402

# The runner expects four bytes per pixel and ignores alpha. Supply a constant,
# leaving the reference map in Python. Copy each mask before reusing WASM memory.
JS = """
const fs = require('node:fs');
const bytes = name => Uint8Array.from(fs.readFileSync(name)).buffer;
(async () => {
  const infer = await require('./runner.js')(bytes('engine.wasm'), bytes('maize.f16'));
  const input = fs.readFileSync(0);
  const step = 600 * 600 * 4;
  for (let i=0; i<input.length; i+=step) {
    process.stdout.write(Buffer.from(infer(input.subarray(i,i+step), 600, 600)));
  }
})().catch(err => {console.error(err); process.exitCode = 1});
"""


def load(archive):
    make_maize.check_archive(archive)
    with ZipFile(archive) as source:
        keys = make_maize.read_splits(source)["test"]
        arr = make_maize.convert(source, keys)
    ref = arr[..., 3].copy()
    arr[..., 3] = 255
    output = subprocess.run(["node", "-e", JS], input=arr.tobytes(), cwd=SCOUT,
                            stdout=subprocess.PIPE, check=True).stdout
    pred = np.frombuffer(output, np.uint8).reshape(ref.shape)
    measured = np.bincount((3 * ref + pred).ravel(), minlength=9).reshape(3, 3)
    saved = json.loads((SCOUT / "maize-metrics.json").read_text(encoding="utf-8"))
    np.testing.assert_array_equal(measured, saved["confusion_reference_rows_prediction_columns"])
    return keys, arr[..., :3], ref, pred


def plot(keys, images, ref, pred, output):
    # Rank by the total number of misclassified pixels, breaking ties in file order.
    errors = (ref != pred).sum(axis=(1, 2))
    order = np.argsort(errors, kind="stable")
    cases = [(12, "A", "Lower median"), (25, "B", "Largest error")]
    ink, gray = "#103e33", "#435b58"
    ground, crop, weed = "#142b34", "#48cebc", "#ffc455"
    extra, lost, swapped = "#ad4371", "#3364ab", "#e18112"
    masks = ListedColormap([ground, crop, weed])
    error_map = ListedColormap(["#f1f3ef", extra, lost, swapped])
    fig = plt.figure(figsize=(12, 7.8), facecolor="white")
    fig.text(.017, .941, "Maize and weed segmentation", color=ink, size=21,
             fontfamily="DejaVu Serif", va="baseline")
    fig.text(.983, .945, "WeedsGalore   /   RGB test images", color=gray, size=11, ha="right")
    for x, word, color in [(.018, "Maize", crop), (.14, "Weed", weed), (.255, "Background", ground),
                           (.445, "Extra vegetation", extra), (.645, "Missed vegetation", lost),
                           (.856, "Wrong plant", swapped)]:
        fig.add_artist(Rectangle((x, .881), .015, .023, color=color, ec="none"))
        fig.text(x + .022, .893, word, size=10, color=ink, va="center")
    x0, gap, side = .017, .012, .2325
    headings = ["Field image", "Reference mask", "Browser prediction", "Pixel errors"]
    for col, title in enumerate(headings):
        fig.text(x0 + col*(side+gap), .829, title, size=12, weight="bold", color=ink)
    for (rank, letter, label), bottom in zip(cases, [.454, .040]):
        i = order[rank]
        a, b = ref[i], pred[i]
        e = np.where(a == b, 0, np.where(a == 0, 1, np.where(b == 0, 2, 3)))
        print(letter, keys[i], "rank", rank+1, "errors", int(errors[i]),
              "pixel breakdown", np.bincount(e.ravel(), minlength=4).tolist())
        for col, data in enumerate([images[i], a, b, e]):
            ax = fig.add_axes([x0 + col*(side+gap), bottom, side, side*12/7.8])
            ax.imshow(data, interpolation="nearest", **({} if col == 0 else
                      dict(cmap=masks if col < 3 else error_map, vmin=0, vmax=2 if col < 3 else 3)))
            ax.set_axis_off()
        fig.text(x0, bottom-.027, f"{letter}   {label}   ·   {keys[i]}",
                 size=10.4, weight="bold", color=ink)
        fig.text(.983, bottom-.027, f"{int(errors[i]):,} of {a.size:,} pixels misclassified"
                 f"   ({100*errors[i]/a.size:.2f}%)", size=10.4, color=gray, ha="right")
    fig.savefig(output, dpi=150, metadata={"Title":"Field Scout Pro on WeedsGalore",
                "Description":"RGB and labels adapted from Celikkan et al., WeedsGalore, "
                              "CC BY 4.0. See docs/rights.md for changes and sources."})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--out", type=Path, default=ROOT / "figures" / "maize-errors.png")
    args = parser.parse_args()
    plot(*load(args.archive), args.out)
