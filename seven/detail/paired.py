"""Paired image bootstrap for the validation winner versus the earlier leaf model.

python seven/detail/paired.py run/detail/results.json run/detail/intervals.json

Resample all annotated photos together for every endpoint. A draw containing
no eligible references for an endpoint is omitted only for that endpoint.
"""
import argparse
import json
from pathlib import Path

import numpy as np


SEED, DRAWS = 8881, 10_000
METRICS = ("all", "small", "overlap", "completeF1", "completePQ", "priorBoth")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def index(rows):
    panel, parents, matched = {}, set(), set()
    for r in rows:
        file, parent = r["file"], r["parent"]
        key = (file, r["id"])
        check(key not in panel and r["leaves"], f"Duplicate or empty plant {key}")
        check(r["cls"] in (1, 2) and r["predicted"] >= 0, f"Bad plant {key}")
        if parent:
            check((file, parent) not in parents, f"Repeated parent in {file}")
            parents.add((file, parent))
        hits = 0
        for l in r["leaves"]:
            check(l["area"] > 0 and ("both" in l) == (not r["extra"]), f"Bad label {key}")
            check(isinstance(l["overlap"], bool) if r["extra"] else l["overlap"] is None,
                  f"Bad overlap label {key}")
            if l["match"]:
                leaf = (file, l["match"])
                check(parent and leaf not in matched and .5 <= l["iou"] <= 1,
                      f"Invalid or duplicate leaf match {leaf}")
                matched.add(leaf)
                hits += 1
            else:
                check(l["iou"] == 0 and not l.get("both"), f"Unmatched success {key}")
        check(hits <= r["predicted"] and (parent or not r["predicted"]),
              f"Invalid prediction count {key}")
        panel[key] = r
    return panel


def signature(r):
    # bench.cjs preserves the order of the reference blades within each plant.
    return (r["cls"], r["parent"], r["extra"], r["complete"],
            [(l["area"], l["overlap"]) for l in r["leaves"]])


def groups(r):
    leaves = r["leaves"]
    return dict(all=leaves,
                small=[l for l in leaves if r["cls"] == 2 and l["area"] < 150],
                overlap=[l for l in leaves if l["overlap"] is True],
                complete=leaves if r["complete"] else [],
                prior=[] if r["extra"] else leaves)


def counts(r):
    def matched(leaves):
        return sum(bool(l["match"]) for l in leaves)

    g = groups(r)
    complete = g["complete"]
    den = len(complete) + (r["predicted"] if r["complete"] else 0)
    return [(matched(g[k]), len(g[k])) for k in METRICS[:3]] + [
        (2 * matched(complete), den), (2 * sum(l["iou"] for l in complete), den),
        (sum(l["both"] for l in g["prior"]), len(g["prior"]))]


def rates(x):
    num, den = x[..., 0], x[..., 1]
    return np.divide(num, den, out=np.full_like(num, np.nan), where=den > 0)


def analyze(data):
    cfg = data["settings"]["winner"]
    check(cfg == data["settings"]["best"][cfg["model"]], "Inconsistent selection")
    winner = "/".join(map(str, (cfg["model"], cfg["passes"], cfg["cut"],
                                cfg["radius"], int(cfg["refine"]))))
    names = ("previous", winner)
    a, b = [index(data["rows"][s]) for s in names]
    check(a and a.keys() == b.keys(), "Different or empty reference panels")
    files = sorted({file for file, _ in a})
    # Image, system, metric, numerator/denominator.
    n = len(files)
    values = np.zeros((n, 2, len(METRICS), 2), dtype=float)
    for key in sorted(a):
        check(signature(a[key]) == signature(b[key]), f"Misaligned references {key}")
        values[files.index(key[0])] += [counts(a[key]), counts(b[key])]
    totals = values.sum(axis=0)
    observed = rates(totals)
    for i, label in enumerate(names):
        s = data["scores"][label]
        c = s["complete"]
        expected = [(s[k]["hits"], s[k]["n"]) for k in METRICS[:3]] + [
            (2*c["hits"], c["n"] + c["predicted"]),
            (2*c["sumIoU"], c["n"] + c["predicted"]), (s["both"], s["prior"]["n"])]
        # bench.cjs rounds individual IoUs and their independently pooled sum.
        check(np.allclose(totals[i], expected, rtol=0, atol=1.01e-7*(1+c["hits"]))
              and c["plants"] == sum(r["complete"] for r in a.values()),
              f"Summary disagrees with detailed rows for {label}")

    draws = np.random.default_rng(SEED).integers(n, size=(DRAWS, n))
    samples = rates(values[draws].sum(axis=1))
    change = samples[:, 1] - samples[:, 0]
    metrics = {}
    for j, k in enumerate(METRICS):
        group = ("all", "small", "overlap", "complete", "complete", "prior")[j]
        finite = change[np.isfinite(change[:, j]), j]
        low, high = np.percentile(finite, [2.5, 97.5]) if len(finite) else (None, None)
        old, new = observed[:, j]
        metrics[k] = dict(photos=int(np.count_nonzero(values[:, 0, j, 1])),
                          plants=sum(bool(groups(r)[group]) for r in a.values()),
                          references=data["scores"]["previous"][group]["n"],
                          numerator=totals[:, j, 0].tolist(),
                          denominator=totals[:, j, 1].astype(int).tolist(),
                          baseline=old if np.isfinite(old) else None,
                          selected=new if np.isfinite(new) else None,
                          difference=new-old if np.isfinite(old+new) else None,
                          low=low, high=high, valid=len(finite))
    return dict(baseline=names[0], selected=winner, settings=cfg,
                photos=n, plants=len(a), seed=SEED, repetitions=DRAWS,
                contrast="Validation winner minus previous, as fractions. Numerators and "
                         "denominators follow previous and winner order. F1 and PQ use twice "
                         "the hits or matched IoU sum over reference plus predicted leaves "
                         "on complete plants. PriorBoth uses all prior leaves.",
                method="Paired whole-image bootstrap of pooled rates. 95% percentile limits "
                       "use finite differences only. Revisited field sites may be correlated.",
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
