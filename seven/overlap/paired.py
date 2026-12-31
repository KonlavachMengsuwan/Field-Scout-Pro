"""Paired whole-photo uncertainty for automatic overlap segmentation.

python seven/overlap/paired.py run/overlap/results.json run/overlap/intervals.json

The primary analysis pools all panels before sampling. The same image can
contribute plants to several panels and remains one cluster within a report.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from detail.paired import check, index


SEED, DRAWS = 8881, 10_000
PANELS = ("main", "challenge", "fresh")
METRICS = ("all", "small", "overlap", "maizeOverlap", "weedOverlap",
           "priorBoth", "completeF1", "completePQ")


def aligned(r):
    # Reference order within each plant is fixed. Predicted IDs may change.
    return (r["panel"], r["cls"], r["extra"], r["complete"],
            [(l["area"], l["overlap"]) for l in r["leaves"]])


def subsets(r, leaf):
    yield "all"
    if r["cls"] == 2 and leaf["area"] < 150:
        yield "small"
    if leaf["overlap"] is True:
        yield "maizeOverlap" if r["cls"] == 1 else "weedOverlap"
        yield "overlap"
    if not r["extra"]:
        yield "priorBoth"
    if r["complete"]:
        yield "completeF1"
        yield "completePQ"


def ratios(x):
    num, den = x[..., 0], x[..., 1]
    return np.divide(num, den, out=np.full_like(num, np.nan), where=den > 0)


def differences(x):
    rates = ratios(x)
    return rates[..., 1] - rates[..., 0]


def signs(diff):
    # Roundoff in the pooled IoU sums can obscure exact ties.
    valid = diff[np.isfinite(diff)]
    return dict(positive=int((valid > 1e-12).sum()), negative=int((valid < -1e-12).sum()),
                zero=int((np.abs(valid) <= 1e-12).sum()), missing=len(diff)-len(valid))


def interval(a, b, panels):
    keys = sorted(k for k in a if a[k]["panel"] in panels)
    if not keys:
        return None
    files = sorted({file for file, _ in keys})
    n = len(files)
    # Axes are photo, metric, system and numerator/denominator.
    values = np.zeros((n, len(METRICS), 2, 2), dtype=float)
    # For each endpoint tabulate the original and selected binary outcomes.
    pairs = np.zeros((len(METRICS), 2, 2), dtype=int)
    support = np.zeros(len(METRICS), dtype=int)
    for key in keys:
        old, new = a[key], b[key]
        photo = values[files.index(key[0])]
        present = set()
        for left, right in zip(old["leaves"], new["leaves"]):
            for name in subsets(old, left):
                j = METRICS.index(name)
                present.add(j)
                target = "both" if name == "priorBoth" else "match"
                x, y = int(bool(left[target])), int(bool(right[target]))
                pairs[j, x, y] += 1
                photo[j, :, 1] += 1
                if name == "completePQ":
                    photo[j, :, 0] += [2 * left["iou"], 2 * right["iou"]]
                elif name == "completeF1":
                    photo[j, :, 0] += [2*x, 2*y]
                else:
                    photo[j, :, 0] += [x, y]
        for j in present:
            support[j] += 1
            if METRICS[j].startswith("complete"):
                photo[j, :, 1] += [old["predicted"], new["predicted"]]

    totals = values.sum(axis=0)
    observed = ratios(totals)
    draws = np.random.default_rng(SEED).integers(n, size=(DRAWS, n))
    # A shared index matrix keeps systems and endpoints paired. Sum the
    # underlying counts before division so photos retain their leaf support.
    changes = differences(values[draws].sum(axis=1))
    by_photo = differences(values)
    metrics = {}
    for j, name in enumerate(METRICS):
        finite = changes[np.isfinite(changes[:, j]), j]
        low, high = np.percentile(finite, [2.5, 97.5]) if len(finite) else (None, None)
        old, new = observed[j]
        neither, gained, lost, both = pairs[j].ravel().tolist()
        metrics[name] = dict(photos=int(np.isfinite(by_photo[:, j]).sum()),
                             plants=int(support[j]), references=int(pairs[j].sum()),
                             both=both, neither=neither, gained=gained, lost=lost,
                             numerator=totals[j, :, 0].tolist(),
                             denominator=totals[j, :, 1].astype(int).tolist(),
                             baseline=old if np.isfinite(old) else None,
                             selected=new if np.isfinite(new) else None,
                             difference=new-old if np.isfinite(old+new) else None,
                             low=low, high=high, valid=len(finite),
                             photoSigns=signs(by_photo[:, j]),
                             bootstrapSigns=signs(changes[:, j]))
    return dict(panels=panels, photos=n, plants=len(keys), metrics=metrics)


def analyze(data):
    a, b = [index(data["rows"][s]) for s in ("baseline", "selected")]
    check(a and a.keys() == b.keys(), "Different or empty reference panels")
    for key in a:
        check(a[key]["panel"] in PANELS, f"Unknown panel {key}")
        check(aligned(a[key]) == aligned(b[key]), f"Misaligned references {key}")
    return dict(seed=SEED, repetitions=DRAWS, primary="pooled",
                contrast="Selected minus baseline, as fractions. Arrays list baseline first. "
                         "Small uses weed blades under 150 pixels. PriorBoth requires a match "
                         "and both endpoints within tolerance on the original annotations.",
                pairs="Gained means success only for selected. Lost means success only for "
                      "baseline. Both and neither are agreements. Complete F1 and PQ use "
                      "match status for these counts. Their scores divide twice the hits "
                      "or matched IoU sum by reference plus predicted leaves on complete plants.",
                method="Paired photo bootstrap of pooled rates. Each report restarts the "
                       "seed on sorted photos. 95% percentile limits use finite differences. "
                       "Signs describe score differences per photo or draw, with ties within "
                       "1e-12 and absent support counted as missing. Panels may share photos "
                       "and repeated field sites may be correlated.",
                pooled=interval(a, b, PANELS),
                previous=interval(a, b, PANELS[:2]),
                fresh=interval(a, b, PANELS[2:]))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("results", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    if args.results.resolve() == args.output.resolve():
        cli.error("Use a separate output file.")
    report = analyze(json.loads(args.results.read_text(encoding="utf-8-sig")))
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
