"""Rebuild the public comparison page data or produce one portable HTML file."""
import argparse
import base64
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REMOTE = "https://github.com/KonlavachMengsuwan/Field-Scout-Pro/blob/main/"
COMPONENTS = ("ui.html", "styles.css", "assets.json", "labels.json", "settings.json",
              "browser.js", "core.js", "ui.js", "detail.js", "mix.js", "overlap.js", "rows.js")
PICTURES = ("field", "plants", "leaves", "sem", "pan", "leaf", "hier", "agn",
            "amaranth", "amaranth-leaves")


def content(file):
    return file.read_text(encoding="utf-8-sig")


def script(data):
    safe = json.dumps(data, ensure_ascii=True, separators=(",", ":")).replace("<", "\\u003c")
    return "// Generated with python app/package_demo.py\nconst reviewData=" + safe + ";\n"


def make():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--standalone", type=Path, help="write a portable HTML copy outside the checkout")
    args = parser.parse_args()
    with (ROOT / "data/paired_counts.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = [{key: int(n) for key, n in row.items()} for row in csv.DictReader(stream)]
    bundle = {name: content(HERE / name) for name in COMPONENTS}
    data = {"bundle": bundle, "records": rows}
    (HERE / "review-data.js").write_text(script(data), encoding="utf-8", newline="\n")
    if args.standalone:
        if args.standalone.suffix.lower() != ".html" or args.standalone.resolve().is_relative_to(ROOT):
            parser.error("Use an HTML path outside this checkout.")
        page = content(ROOT / "index.html")
        data["pictures"] = {name: "data:image/jpeg;base64," + base64.b64encode(
            (ROOT / "figures" / (name + ".jpg")).read_bytes()).decode() for name in PICTURES}
        for name in ("field", "hier"):
            page = page.replace('src="figures/' + name + '.jpg"', "")
        for name in ("guide.html#credits", "guide.html#methods", "docs/poster.pdf", "guide.html#app"):
            ref = {"guide.html#credits": "docs/rights.md", "guide.html#methods": "docs/methods.md",
                   "guide.html#app": "app/README.md"}.get(name, name)
            page = page.replace('href="' + name + '"', 'href="' + REMOTE + ref + '"')
        page = page.replace('href="analyze.html"', 'href="https://konlavachmengsuwan.github.io/Field-Scout-Pro/analyze.html"')
        for name in ("review-data.js", "kit.js", "review.js"):
            body = script(data) if name == "review-data.js" else content(HERE / name)
            if "</script" in body.lower():
                raise ValueError(f"Unexpected closing script tag in {name}")
            page = page.replace(f'<script src="app/{name}"></script>', "<script>\n" + body + "\n</script>")
        args.standalone.write_text(page, encoding="utf-8", newline="\n")
    print(f"Bundled {len(bundle)} source files and {len(rows)} paired records. No model weights.")


if __name__ == "__main__":
    make()
