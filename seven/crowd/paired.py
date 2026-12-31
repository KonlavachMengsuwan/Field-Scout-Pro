"""Paired image bootstrap for the automatic overlap comparison.

python seven/crowd/paired.py run/crowd/results.json run/crowd/intervals.json

The previous panel pools main and challenge plants before clustering by image.
The fresh panel is analyzed separately. Both systems retain every reference,
including plants with no match. A metric without support returns null rates.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from detail.paired import DRAWS, SEED, check, groups, index, rates


MATCH = ("all", "small", "overlap", "maizeOverlap", "weedOverlap")
METRICS = MATCH + ("priorBoth", "completeF1", "completePQ")


def reference(row):
    # Leaf slots follow annotation order. A refined plant mask can change
    # the matched prediction, so predicted parent and leaf IDs may differ.
    return (row["panel"], row["cls"], row["extra"], row["complete"],
            [(l["area"], l["overlap"]) for l in row["leaves"]])


def counts(row):
    g = groups(row)
    g["maizeOverlap"] = g["overlap"] if row["cls"] == 1 else []
    g["weedOverlap"] = g["overlap"] if row["cls"] == 2 else []

    def hits(blades):
        return sum(bool(l["match"]) for l in blades)

    done = g["complete"]
    den = len(done) + (row["predicted"] if row["complete"] else 0)
    return [(hits(g[k]), len(g[k])) for k in MATCH] + [
        (sum(l["both"] for l in g["prior"]), len(g["prior"])),
        (2 * hits(done), den), (2 * sum(l["iou"] for l in done), den)]


def interval(a, b, panels):
    keys = sorted(key for key in a if a[key]["panel"] in panels)
    files = sorted({file for file, _ in keys})
    n = len(files)
    if not n:
        return None

    # Axes are photo, system, metric and numerator/denominator.
    values = np.zeros((n, 2, len(METRICS), 2), dtype=float)
    support = np.zeros(len(METRICS), dtype=int)
    complete = 0
    for key in keys:
        left, right = counts(a[key]), counts(b[key])
        values[files.index(key[0])] += [left, right]
        support += [den > 0 for _, den in left]
        if a[key]["complete"]:
            complete += len(a[key]["leaves"])

    totals = values.sum(axis=0)
    observed = rates(totals)
    draws = np.random.default_rng(SEED).integers(n, size=(DRAWS, n))
    samples = rates(values[draws].sum(axis=1))
    change = samples[:, 1] - samples[:, 0]
    metrics = {}
    for j, k in enumerate(METRICS):
        finite = change[np.isfinite(change[:, j]), j]
        low, high = np.percentile(finite, [2.5, 97.5]) if len(finite) else (None, None)
        old, new = observed[:, j]
        metrics[k] = dict(photos=int(np.count_nonzero(values[:, 0, j, 1])),
                          plants=int(support[j]),
                          references=complete if k.startswith("complete") else int(totals[0, j, 1]),
                          numerator=totals[:, j, 0].tolist(),
                          denominator=totals[:, j, 1].astype(int).tolist(),
                          baseline=old if np.isfinite(old) else None,
                          selected=new if np.isfinite(new) else None,
                          difference=new-old if np.isfinite(old+new) else None,
                          low=low, high=high, valid=len(finite))
    return dict(panels=panels, photos=n, plants=len(keys), metrics=metrics)


def analyze(data):
    a, b = [index(data["rows"][s]) for s in ("baseline", "selected")]
    check(a and a.keys() == b.keys(), "Different or empty reference panels")
    for key in a:
        check(a[key]["panel"] in ("main", "challenge", "fresh"), f"Unknown panel {key}")
        check(reference(a[key]) == reference(b[key]), f"Misaligned references {key}")
    return dict(seed=SEED, repetitions=DRAWS,
                contrast="Selected minus baseline, as fractions. Numerators and denominators "
                         "are in baseline and selected order. Small uses weed blades below "
                         "150 pixels. PriorBoth uses all original endpoint annotations. "
                         "F1 and PQ use twice the hits or matched IoU sum over reference "
                         "plus predicted leaves on complete plants.",
                method="Paired photo bootstrap of pooled rates, seeded separately per panel "
                       "group in sorted photo order. 95% percentile limits use finite "
                       "differences only. Distinct plant panels may share photos or sites.",
                previous=interval(a, b, ["main", "challenge"]),
                fresh=interval(a, b, ["fresh"]))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("results", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    if args.results.resolve() == args.output.resolve():
        cli.error("Use a separate output file.")
    report = analyze(json.loads(args.results.read_text(encoding="utf-8-sig")))
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
