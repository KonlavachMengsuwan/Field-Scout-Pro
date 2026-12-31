"""Reproduce the paired image bootstrap with Python and NumPy.

python paired.py test.json paired.json

Draw whole test images with replacement in sorted filename order, carrying
both systems and every plant on each draw. Recompute pooled ratios within
each draw. Separate dates can revisit the same location, so these descriptive
intervals may understate variability across fields. The landmark sample was
chosen visually and the dense overlap measure uses plant masks as a proxy.
"""
import argparse
import json
from pathlib import Path

import numpy as np

BASE = "field/1/original"
SEED, DRAWS = 8881, 10_000
METRICS = ("pointRate", "pairRate", "overlap", "mask", "tinyRecall", "mae")
COUNTS = ("points", "covered", "noMatch", "correct", "pairs", "distinct", "success")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def panel(records):
    indexed = {}
    for r in records:
        marks = [p for p in r["points"] if p["set"] != "original"]
        marks.sort(key=lambda p: p["id"])
        check(len({p["id"] for p in marks}) == len(marks), "Duplicate marked plant")
        for p in marks:
            n = p["points"]
            check(p["cls"] in (1, 2) and len(p["good"]) == n and n >= 2
                  and set(p["good"]) <= {0, 1} and sum(p["good"]) == p["correct"]
                  and 0 <= p["success"] <= p["distinct"] <= p["pairs"] == n*(n-1)//2,
                  "Inconsistent landmark record")
        indexed[r["row"]["file"]] = (r["row"], r["dense"], marks)
    check(len(indexed) == len(records) == 26, "Expected 26 distinct test photos")
    return indexed


def endpoints(record):
    row, d, marks = record
    gt, pred = sum(row["gt"]), sum(row["pred"])
    return [(sum(p[a] for p in marks), sum(p[b] for p in marks))
            for a, b in (("correct", "points"), ("success", "pairs"))] + [
        (2*d["correct"], d["vegetation"] + d["assigned"]),
        (2*sum(row["mask_tp"]), gt + pred),
        (d["tinyMatched"], d["tinyWeeds"]), (abs(pred - gt), 1)]


def totals(rows, cls):
    marks = [p for _, _, group in rows for p in group if not cls or p["cls"] == cls]
    counts = {k: sum(p[k] for p in marks) for k in COUNTS}
    for k in ("gt", "pred", "mask_tp"):
        counts[k] = sum(row[k][cls-1] if cls else sum(row[k]) for row, _, _ in rows)
    counts["plants"] = len(marks)
    return counts, np.array([hit for p in marks for hit in p["good"]], dtype=bool)


def by_class(pair, cls):
    (old, a), (new, b) = [totals(rows, cls) for rows in pair]
    return {"baseline": old, "selected": new,
            "improved": int((~a & b).sum()), "lost": int((a & ~b).sum()),
            "retained": int((a & b).sum()), "neither": int((~a & ~b).sum())}


def rates(sums):
    num, den = sums[..., 0], sums[..., 1]
    return np.divide(num, den, out=np.full(num.shape, np.nan), where=den > 0)


def analyze(data):
    selected = data["selected"]
    check(data["split"] == "test" and data["photos"] == 26, "Expected the test report")
    baseline, candidate = [panel(data["rows"][k]) for k in (BASE, selected)]
    check(baseline.keys() == candidate.keys(), "Different test photos")
    files = sorted(baseline)
    pair = [[system[k] for k in files] for system in (baseline, candidate)]

    def reference(record):
        row, d, marks = record
        return (row["gt"], d["vegetation"], d["tinyWeeds"],
                [(p["set"], p["cls"], p["id"], p["points"]) for p in marks])

    check(all(reference(a) == reference(b) for a, b in zip(*pair)), "Unpaired references")
    marked = np.array([bool(r[2]) for r in pair[0]])
    check(marked.sum() == 18, "Expected 18 photos with new landmarks")
    # Shape [image, system, metric, numerator/denominator].
    values = np.array([[endpoints(r) for r in image] for image in zip(*pair)], dtype=np.int64)
    observed = rates(values.sum(axis=0))
    for key, scores in zip((BASE, selected), observed):
        saved = data["scores"][key]
        check(np.allclose(scores, [saved[k] for k in METRICS], atol=5.1e-8, rtol=0),
              f"Rows disagree with the reported summary for {key}")

    rng = np.random.default_rng(SEED)
    metrics = {}
    for subset, indices in ((values[marked], range(2)), (values, range(2, 6))):
        n = len(subset)
        draws = rng.integers(n, size=(DRAWS, n))
        for j in indices:
            samples = rates(subset[:, :, j][draws].sum(axis=1))
            delta = samples[:, 1] - samples[:, 0]
            valid = delta[np.isfinite(delta)]
            low, high = np.percentile(valid, [2.5, 97.5]) if len(valid) else (None, None)
            a, b = observed[:, j]
            metrics[METRICS[j]] = dict(photos=n, baseline=a, selected=b, difference=b-a,
                                       low=low, high=high, valid=len(valid))

    dates = {}
    for day in sorted({k[:10] for k in files}):
        ix = np.array([k[:10] == day for k in files])
        a, b = rates(values[ix].sum(axis=0))
        diff = {k: v if np.isfinite(v) else None for k, v in zip(METRICS, b-a)}
        dates[day] = dict(photos=int(ix.sum()), markedPhotos=int(marked[ix].sum()), difference=diff)
    return dict(baseline=BASE, selected=selected, seed=SEED, repetitions=DRAWS,
                contrast="Selected minus baseline. Rates are fractions. MAE is plants per photo.",
                method="Paired image bootstrap, 95% percentile limits over finite differences. "
                       "New landmark photos first, then the full test panel. Original landmarks excluded.",
                metrics=metrics, dates=dates,
                classes={name: by_class(pair, cls) for cls, name in enumerate(("all", "maize", "weed"))})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("test", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    if args.test.resolve() == args.output.resolve():
        cli.error("Use a separate output file.")
    result = analyze(json.loads(args.test.read_text(encoding="utf-8-sig")))
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
