"""Reproduce the paired image bootstrap with Python and NumPy.

python paired.py results.json intervals.json

Draw whole annotated images with replacement in sorted filename order.
Keep both systems and every annotated plant and leaf together. Recompute
pooled means on matched objects and the joint success rate on all leaves.
This describes a visually selected sample. Repeated views of a site can
make these intervals narrower than the uncertainty across new fields.
"""
import argparse
import json
from pathlib import Path

import numpy as np


SEED, DRAWS = 8881, 10_000
METRICS = ("hubMAE", "baseMAE", "bothRate")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def panel(rows):
    indexed = {(r["file"], r["id"]): r for r in rows}
    check(len(indexed) == len(rows) == 34, "Expected 34 distinct annotated plants")
    check(sum(len(r["leaves"]) for r in rows) == 142, "Expected 142 annotated leaves")
    return indexed


def alignment(r):
    # Strength zero changes only endpoint localization. Leaf slots are
    # ordered by the reference annotation, including unmatched slots.
    return (r["cls"], r["quality"], r["tol"], r["hub"] is not None,
            [None if l is None else (l["id"], l["iou"]) for l in r["leaves"]])


def counts(row):
    leaves = [l for l in row["leaves"] if l is not None]
    matched = row["hub"] is not None
    check(matched == (row["error"] is not None) and (matched or not leaves),
          "Inconsistent junction match")
    check(all(l["both"] == (l["close"] and row["close"]) for l in leaves),
          "Inconsistent joint success")
    return [(row["error"] if matched else 0, int(matched)),
            (sum(l["px"] for l in leaves), len(leaves)),
            (sum(l["both"] for l in leaves), len(row["leaves"]))]


def means(values):
    num, den = values[..., 0], values[..., 1]
    return np.divide(num, den, out=np.full_like(num, np.nan), where=den > 0)


def analyze(data):
    check(data["selection"]["strength"] == 0, "This comparison requires fixed masks")
    systems = ("geometry", "stem")
    base, selected = [panel(data["details"][name]) for name in systems]
    check(base.keys() == selected.keys(), "Different reference plants")
    files = sorted({f for f, _ in base})
    check(len(files) == 15, "Expected 15 annotated test images")
    # Axes are image, system, metric and numerator/denominator.
    rows = np.zeros((len(files), 2, 3, 2), dtype=float)
    for key in sorted(base):
        a, b = base[key], selected[key]
        check(alignment(a) == alignment(b), f"Different matches for {key}")
        rows[files.index(key[0])] += [counts(a), counts(b)]
    totals = rows.sum(axis=0)
    obs = means(totals)
    for i, name in enumerate(systems):
        s = data["scores"][name]["all"]
        check(totals[i, :, 1].tolist() == [s["matchedPlants"], s["matchedLeaves"], s["leaves"]]
              and totals[i, 2, 0] == s["both"] and s["plants"] == len(base)
              and np.allclose(obs[i, :2], [s["hubMAE"], s["baseMAE"]], rtol=0, atol=5.1e-8),
              f"Rows disagree with summary for {name}")

    n = len(files)
    draws = np.random.default_rng(SEED).integers(n, size=(DRAWS, n))
    samples = means(rows[draws].sum(axis=1))
    change = samples[:, 1] - samples[:, 0]
    metrics = {}
    for j, name in enumerate(METRICS):
        valid = change[np.isfinite(change[:, j]), j]
        low, high = np.percentile(valid, [2.5, 97.5])
        a, b = obs[:, j]
        metrics[name] = dict(denominator=int(totals[0, j, 1]), baseline=a, selected=b,
                             difference=b-a, low=low, high=high, valid=len(valid))
    return dict(baseline="geometry", selected=data["selection"], photos=n,
                seed=SEED, repetitions=DRAWS,
                contrast="Selected minus geometry. Hub and base distances in pixels on "
                         "matched plants and leaves. Both-end success as a fraction of all "
                         "annotated leaves, with unmatched leaves counted as failures.",
                method="Paired image bootstrap, 95% percentile limits on finite differences "
                       "of pooled means. Descriptive only for this selected panel.",
                metrics=metrics)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("results", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    if args.results.resolve() == args.output.resolve():
        cli.error("Use a separate output file.")
    report = analyze(json.loads(args.results.read_text(encoding="utf-8-sig")))
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
