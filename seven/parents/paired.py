"""Reproduce the paired whole-photo intervals for the parent mask study.

python seven/parents/paired.py run/parents/results.json run/parents/intervals.json

The reference unit for eligibility is one crossing blade. The field mask
and tiny weed endpoints use all 26 photos, including unmarked photos.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from overlap import paired as leaves
from detail.paired import check


SYSTEMS = ("baseline", "selected")
FIELD = ("maskF1", "maskPQ", "tinyRecall")
ELIGIBILITY = ("parentEligibility", "maizeParentEligibility", "weedParentEligibility")


def intervals(values, names, references):
    """Axes are photo, metric, system and numerator/denominator."""
    n = len(values)
    totals = values.sum(axis=0)
    observed = leaves.ratios(totals)
    individual = leaves.differences(values)
    draws = np.random.default_rng(leaves.SEED).integers(n, size=(leaves.DRAWS, n))
    changes = leaves.differences(values[draws].sum(axis=1))
    result = {}
    for j, name in enumerate(names):
        finite = changes[np.isfinite(changes[:, j]), j]
        low, high = np.percentile(finite, [2.5, 97.5]) if len(finite) else (None, None)
        old, new = observed[j]
        result[name] = dict(photos=int(np.isfinite(individual[:, j]).sum()),
                            references=int(references[j]),
                            numerator=totals[j, :, 0].tolist(),
                            denominator=totals[j, :, 1].astype(int).tolist(),
                            baseline=old if np.isfinite(old) else None,
                            selected=new if np.isfinite(new) else None,
                            difference=new-old if np.isfinite(old+new) else None,
                            low=low, high=high, valid=len(finite),
                            photoSigns=leaves.signs(individual[:, j]),
                            bootstrapSigns=leaves.signs(changes[:, j]))
    return result


def eligibility(a, b, panels):
    keys = sorted(k for k in a if a[k]["panel"] in panels)
    files = sorted({file for file, _ in keys})
    values = np.zeros((len(files), 3, 2, 2), dtype=float)
    pairs = np.zeros((3, 2, 2), dtype=int)
    plants = np.zeros(3, dtype=int)
    for key in keys:
        n = sum(l["overlap"] is True for l in a[key]["leaves"])
        if not n:
            continue
        x, y = (int(r[key]["parent"] > 0) for r in (a, b))
        photo = values[files.index(key[0])]
        for j in (0, a[key]["cls"]):
            photo[j, :, 0] += [x*n, y*n]
            photo[j, :, 1] += n
            pairs[j, x, y] += n
            plants[j] += 1
    result = intervals(values, ELIGIBILITY, pairs.sum(axis=(1, 2)))
    for j, name in enumerate(ELIGIBILITY):
        neither, gained, lost, both = pairs[j].ravel().tolist()
        result[name].update(plants=int(plants[j]), both=both, neither=neither,
                            gained=gained, lost=lost)
    return result


def field_index(rows):
    photos = {}
    for r in rows:
        file = r["file"]
        check(file and file not in photos, f"Duplicate or empty field key {file}")
        check(all(type(r[k]) is int and r[k] >= 0
                  for k in ("ref", "pred", "hit", "tiny", "tinyHit")),
              f"Invalid counts for {file}")
        hits = r["hit"]
        check(hits <= min(r["ref"], r["pred"]) and r["tiny"] <= r["ref"]
              and r["tinyHit"] <= min(r["tiny"], hits)
              and hits-r["tinyHit"] <= r["ref"]-r["tiny"],
              f"Inconsistent field matches for {file}")
        check(.5*hits <= r["iou"] <= hits, f"Invalid matched IoU sum for {file}")
        photos[file] = r
    return photos


def field_counts(data, keys):
    a, b = [field_index(data[s]) for s in SYSTEMS]
    check(len(a) == 26 and a.keys() == b.keys(), "Expected the same 26 field photos")
    check(all(file in a for file, _ in keys), "Annotated photo absent from field counts")
    values = np.zeros((len(a), 3, 2, 2), dtype=float)
    for i, file in enumerate(sorted(a)):
        check(all(a[file][k] == b[file][k] for k in ("ref", "tiny")),
              f"Different field references for {file}")
        for j, row in enumerate((a[file], b[file])):
            den = row["ref"] + row["pred"]
            values[i, :, j] = [(2*row["hit"], den), (2*row["iou"], den),
                               (row["tinyHit"], row["tiny"])]
    ref = sum(r["ref"] for r in a.values())
    tiny = sum(r["tiny"] for r in a.values())
    return dict(photos=len(a), metrics=intervals(values, FIELD, (ref, ref, tiny)))


def analyze(data):
    # The leaf report validates unique plants, ordered reference slots,
    # class and panel identity, and one-to-one matches within each system.
    report = leaves.analyze(data)
    a, b = [{(r["file"], r["id"]): r for r in data["rows"][s]} for s in SYSTEMS]
    check(all(type(r["parent"]) is int and r["parent"] >= 0
              for panel in (a, b) for r in panel.values()), "Invalid matched parent ID")
    for group in ("pooled", "previous", "fresh"):
        part = report[group]
        if part is not None:
            part["metrics"].update(eligibility(a, b, part["panels"]))
    report["field"] = field_counts(data["fieldCounts"], a)
    report["parentMethod"] = (
        "Each marked crossing blade is eligible if its reference plant has a matched "
        "prediction, regardless of leaf detection. Field scores pool all 26 photos. "
        "Mask F1 and PQ divide twice the hits or matched IoU sum by reference plus "
        "predicted plants. Tiny recall uses reference tiny weeds. Aggregate field counts "
        "support photo-level signs only. Each endpoint omits draws with undefined rates.")
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("results", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    if args.results.resolve() == args.output.resolve():
        cli.error("Use a separate output file.")
    report = analyze(json.loads(args.results.read_text(encoding="utf-8-sig")))
    # Descriptive comparisons chosen for reporting after seeing the six scores.
    data = json.loads(args.results.read_text(encoding="utf-8-sig"))
    report["comparisons"] = {}
    for name in ("context", "blend"):
        pair = {k: {"baseline": data[k]["baseline"], "selected": data[k][name]}
                for k in ("rows", "fieldCounts")}
        report["comparisons"][name] = analyze(pair)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
