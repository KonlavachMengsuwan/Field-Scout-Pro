"""Rebuild Figure 1A from the published session-level contrasts. Standard library only."""
import json
from html import escape
from pathlib import Path

root = Path(__file__).resolve().parents[1]
summary = json.loads((root / "data/v11/summary.json").read_text(encoding="utf-8"))
metrics = summary["paired"][summary["winner"]]["metrics"]
parts = ['''<svg xmlns="http://www.w3.org/2000/svg" width="1180" height="630" viewBox="0 0 1180 630" role="img" aria-labelledby="title description">
<title id="title">Tiny weed performance, v1.1 Standard versus v1.0</title>
<desc id="description">On 224 photographs, precision rose and the number of unmatched boxes and absolute count error per photograph fell. Intervals for recall and F1 cross zero. The two panels use separate units.</desc>
<rect width="1180" height="630" fill="#f8f8f0" rx="18"/>
<g font-family="Segoe UI, Arial, sans-serif" fill="#123f34">''']


def line(x, y, x1, y1, color, width=1):
    parts.append(f'<path d="M{x:.2f} {y} L{x1:.2f} {y1}" stroke="{color}" stroke-width="{width}" fill="none"/>')


def text(x, y, msg, size=20, anchor="start", bold=400, color="#143e34"):
    parts.append(f'<text x="{x:.2f}" y="{y}" text-anchor="{anchor}" font-size="{size}" font-weight="{bold}" fill="{color}">{escape(msg)}</text>')


def number(n, digits=2):
    return f"{n:+.{digits}f}".replace("-", "−")


def panel(y, title, cutoff, ticks, rows, factor):
    text(32, y, title, 22, bold=700)
    text(349, y, "v1.0", 18, "end", 600)
    text(454, y, "v1.1", 18, "end", 600)
    text(1144, y, "Change [95% interval]", 18, "end", 600)
    line(32, y + 14, 1146, y + 14, "#cad7c9")
    def pos(v):
        return 655 + v / cutoff * 158
    for v in ticks:
        x = pos(v)
        line(x, y + 19, x, y + 20 + len(rows) * 55, "#678276" if v == 0 else "#d7e1d6", 2 if v == 0 else 1)
        text(x, y + 42 + len(rows) * 55, str(v).replace('-', '−'), 17, "middle", color="#526b60")
    for j, (label, key) in enumerate(rows):
        m = metrics[key]
        a, b, d, lo, hi = [m[k] * factor for k in ("baseline", "candidate", "difference", "low", "high")]
        assert -cutoff <= lo <= d <= hi <= cutoff
        p = y + 47 + j * 55
        text(32, p + 7, label, 20)
        for x, val in [(349, a), (454, b)]:
            text(x, p + 7, f"{val:.1f}%" if factor == 100 else f"{val:.3f}", 20, "end")
        color = "#006c55" if not lo <= 0 <= hi else "#905217"
        line(pos(lo), p, pos(hi), p, color, 4)
        for v in [lo, hi]:
            line(pos(v), p-8, pos(v), p+8, color, 2.5)
        parts.append(f'<circle cx="{pos(d):.2f}" cy="{p}" r="8" fill="{color}" stroke="#fff" stroke-width="2"/>')
        k = 2 if factor == 100 else 3
        text(1144, p + 7, f"{number(d,k)}  [{number(lo,k)}, {number(hi,k)}]", 19, "end", 600, color)


text(32, 49, "Tiny weeds  /  v1.1 Standard compared with v1.0", 32, bold=650)
text(32, 84, "224 field photos  ·  58 recording sessions  ·  432 annotated weeds under 30 pixels", 20, color="#456356")
panel(133, "Percentage points", 6, [-6,-3,0,3,6],
      [("Recall","tiny_recall"),("Precision","tiny_precision"),("F1","tiny_f1")], 100)
panel(397, "Per photograph", .5, [-.5,-.25,0,.25,.5],
      [("Unmatched boxes","tiny_fp_per_photo"),("Mean absolute error","tiny_mae")], 1)
text(32, 598, "Dots show v1.1 minus v1.0. Lines show paired 95% bootstrap intervals. Brown intervals include zero.", 20, color="#395749")
parts.append("</g></svg>")
(root / "figures/v11-comparison.svg").write_text("\n".join(parts)+"\n", encoding="utf-8", newline="\n")
