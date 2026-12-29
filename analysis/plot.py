"""Draw the field comparison as a standalone SVG with the Python standard library."""
from html import escape
from pathlib import Path

from reproduce import calculate, read_table

FIGURE = Path(__file__).resolve().parents[1] / "figures" / "scale.svg"
FOREST, SLATE, TEAL = "#103e33", "#536471", "#007561"
BANDS = [("under_30", "Below 30 px"), ("30_to_79", "30–79 px"),
         ("80_to_159", "80–159 px"), ("160_or_more", "160 px and up")]


def draw(result):
    base, detail = [result[e]["combined"] for e in ("multi", "detail")]
    before, after = [e["weed"]["by_long_edge_px"] for e in (base, detail)]
    gains = after["under_30"]["matched"] - before["under_30"]["matched"]
    extras = after["under_30"]["false_positive"] - before["under_30"]["false_positive"]
    note = f"Detail found {gains} more labeled weeds and produced {extras} more unmatched predictions."
    title = "Weed detection by size"
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="552" viewBox="0 0 1200 552"'
        ' role="img" aria-labelledby="heading summary" font-family="Arial, Helvetica, sans-serif">',
        f'<title id="heading">{title}</title>',
        f'<desc id="summary">Multi-Crop and Detail recall and precision by longer box side. '
        f'Below 30 pixels, {note}</desc>',
    ]

    def rect(x, y, w, h, color):
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{color}"/>')

    def label(x, y, text, size, color=FOREST, weight=400, align="start", face=""):
        font = f' font-family="{face}"' if face else ""
        svg.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{weight}"'
                   f' text-anchor="{align}"{font}>{escape(text)}</text>')

    rect(0, 0, 1200, 552, "#fcfcf8")
    label(42, 51, title, 39, weight=700, face="Georgia, serif")
    label(44, 83, f"{base['frames']} field photos   ·   {base['weed']['reference']:,} labeled weeds"
                  "   ·   Box IoU ≥ 0.50", 20, SLATE)
    for x, name, color in [(825, "Multi-Crop", SLATE), (1034, "Detail", TEAL)]:
        rect(x, 43, 33, 15, color)
        label(x + 45, 58, name, 22, color, 700)
    rect(44, 103, 1112, 1, "#b8c5bd")
    label(44, 139, "Longer side", 24, weight=700)
    label(44, 164, "Reference count", 18, SLATE)

    # Row positions are shared by both panels. Each axis runs from 0 to 100%.
    rect(26, 176, 1148, 74, "#f7f1dc")
    rect(26, 176, 5, 74, "#bc8823")
    for i, (band, name) in enumerate(BANDS):
        y = 213 + i * 74
        label(44, y - 2, name, 22, weight=700)
        label(44, y + 22, f"n = {before[band]['reference']:,}", 18, SLATE)
        rect(44, y + 37, 1112, 1, "#dce2dc")

    width = 338
    for x, metric, group in [(252, "recall", "reference"), (740, "precision", "predicted")]:
        label(x, 139, metric.capitalize(), 25, weight=700)
        label(x + 150, 139, f"by {group} box size", 18, SLATE)
        for percent in (0, 50, 100):
            tick = x + width * percent // 100
            label(tick, 165, f"{percent}%", 17, SLATE, align="middle")
            rect(tick, 176, 1, 296, "#c8d3cd")
        for i, (band, _) in enumerate(BANDS):
            for data, dy, color, weight in [(before, -13, SLATE, 400), (after, 13, TEAL, 700)]:
                y = 213 + i * 74 + dy
                score = data[band][metric]
                rect(x, y - 8, round(width * score, 2), 16, color)
                label(x + 416, y + 7, f"{score:.1%}", 21, color, weight, "end")

    label(44, 520, "Below 30 px", 22, FOREST, 700)
    label(211, 520, note, 21)
    svg.append("</svg>")
    return "\n".join(svg) + "\n"


if __name__ == "__main__":
    scores = calculate(read_table("paired_counts.csv"), read_table("weed_bands.csv"))
    FIGURE.parent.mkdir(exist_ok=True)
    FIGURE.write_text(draw(scores), encoding="utf-8", newline="\n")
