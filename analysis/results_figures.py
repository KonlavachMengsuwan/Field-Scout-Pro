"""Generate standalone SVG figures and check the paper's numerical inputs.

Run python analysis/results_figures.py with NumPy 1.26.4.
"""
import json
from html import escape
from pathlib import Path

import numpy as np

from paired_changes import summarize

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
INK, SUB, TEAL, ORANGE = "#103e33", "#435b58", "#007361", "#a24a18"
GRID, BG = "#c9d6d1", "#fbfcf8"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


class Chart:
    def __init__(self, height, title, description):
        self.items = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="{height}" '
            f'viewBox="0 0 1200 {height}" role="img" aria-labelledby="title description" '
            'font-family="Arial, Helvetica, sans-serif">',
            f'<title id="title">{escape(title)}</title>',
            f'<desc id="description">{escape(description)}</desc>',
        ]
        self.rect(0, 0, 1200, height, BG)
        self.text(38, 59, title, 39, serif=True)

    def rect(self, x, y, w, h, color):
        self.items.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{color}"/>')

    def text(self, x, y, label, size=22, color=INK, bold=False, align="start", serif=False):
        face = ' font-family="Georgia, serif"' if serif else ''
        self.items.append(f'<text x="{x}" y="{y}" text-anchor="{align}" font-size="{size}"'
                          f' fill="{color}" font-weight="{700 if bold else 400}"{face}>'
                          f'{escape(str(label))}</text>')

    def save(self, name):
        path = ROOT / "figures" / name
        path.write_text("\n".join(self.items + ["</svg>", ""]), encoding="utf-8", newline="\n")


def paired():
    archived = read(DATA / "session_intervals.json")["metrics"]
    extra = summarize(DATA)["post_hoc_intervals"]
    metrics = {**archived, **extra}
    g = Chart(820, "Changes in detection and count error",
              "Detail minus Multi-Crop on 224 photos. Tiny weed recall rose most. "
              "The interval for overall weed count MAE included zero.")
    g.text(39, 100, "Detail minus Multi-Crop    /    224 photographs    /    58 recording sessions", 22, SUB)

    def signed(x):
        return ("0.00" if round(x, 2) == 0 else f"{x:+.2f}").replace("-", "−")

    def panel(top, name, ticks, entries, factor, color):
        width, origin = 528, 326
        bottom = top + 55 * len(entries) + 35

        def scale(value):
            return round(origin + width * (value - ticks[0]) / (ticks[-1] - ticks[0]), 3)

        g.text(39, top, name, 23, bold=True)
        g.text(1159, top, "Change   [95% interval]", 21, SUB, bold=True, align="end")
        for tick in ticks:
            x = scale(tick)
            g.rect(x-1, top+24, 2 if tick == 0 else 1, bottom-top-24, SUB if tick == 0 else GRID)
            g.text(x, bottom+26, f"{tick:g}".replace("-", "−"), 19, SUB, align="middle")
        for i, (key, label) in enumerate(entries):
            row = metrics[key]
            y = top + 55 * (i+1)
            lo, mid, hi = (row[k] * factor for k in ("low", "difference", "high"))
            l, x, r = map(scale, (lo, mid, hi))
            g.text(39, y+7, label, 22)
            g.rect(l, y-2, round(r-l, 3), 4, color)
            for cap in (l, r):
                g.rect(cap-1.6, y-9, 3.2, 18, color)
            g.items.append(f'<circle cx="{x}" cy="{y}" r="8" fill="{color}" stroke="{BG}" stroke-width="2"/>')
            g.text(963, y+7, signed(mid), 22, color, True, "end")
            g.text(1159, y+7, f"[{signed(lo)}, {signed(hi)}]", 21, SUB, align="end")

    panel(157, "A    Detection  ·  percentage points", [-4, 0, 4, 8, 12, 16, 20], [
        ("tiny_recall", "Tiny weed recall"), ("tiny_precision", "Tiny weed precision"),
        ("weed_recall", "All weed recall"), ("weed_precision", "All weed precision"),
        ("crop_recall", "Crop recall"), ("crop_precision", "Crop precision"),
    ], 100, TEAL)
    g.rect(39, 580, 1121, 1, GRID)
    panel(631, "B    Mean absolute error  ·  plants per photograph", [-.15, 0, .15, .30, .45, .60], [
        ("weed_mae", "Weed count"), ("crop_mae", "Crop count"),
    ], 1, ORANGE)
    g.save("paired-changes.svg")


def pixels():
    g = Chart(610, "How the browser models classified pixels",
              "Rows show the reference class. Columns show the predicted class. "
              "Labels are percentages of each reference class, pooled over the split.")
    g.text(39, 102, "Reference class by row    /    Predicted class by column    /    Each row sums to about 100%", 21, SUB)
    for left, crop, title in [(37, "beet", "A    Sugar beet"), (626, "maize", "B    Maize")]:
        d = read(ROOT / "scout" / f"{crop}-metrics.json")
        a = np.array(d["confusion_reference_rows_prediction_columns"])
        if a.sum() != d["pixels"]:
            raise ValueError("Pixel count mismatch")
        ref, pred, hit = a.sum(1), a.sum(0), a.diagonal()
        keys = ["background", crop, "weed"]
        for metric, calculated in [
            ("iou", hit/(ref+pred-hit)), ("precision", hit/pred), ("recall", hit/ref),
            ("signed_cover_error_percentage_points", 100*(pred-ref)/a.sum()),
        ]:
            np.testing.assert_allclose([d["classes"][k][metric] for k in keys],
                                       calculated, rtol=0, atol=1e-12)
        g.text(left, 164, title, 27, bold=True)
        g.text(left+536, 163, f"{d['images']} images", 21, SUB, align="end")
        labels = ["Background", crop.capitalize(), "Weed"]
        for j, k in enumerate(labels):
            g.text(left+207+132*j, 218, k, 19, align="middle")
        for i, k in enumerate(labels):
            y = 235+103*i
            g.text(left, y+54, k, 21, bold=True)
            for j, n in enumerate(a[i]):
                p = n/ref[i]
                x = left+142+132*j
                if i == j:
                    color, ink = TEAL, "white"
                else:
                    color = "#f8d7b4" if p >= .1 else "#fbead7" if p >= .05 else "#e8efeb"
                    ink = INK
                g.rect(x, y, 128, 99, color)
                g.text(x+64, y+47, f"{100*p:.2f}%", 23, ink, True, "middle")
                g.text(x+64, y+75, f"{n:,}", 17, ink, align="middle")
    g.text(39, 583, "Green marks correct classifications. Orange marks errors affecting at least 5% of a reference class.", 21, SUB)
    g.save("pixel-errors.svg")


if __name__ == "__main__":
    paired()
    pixels()
