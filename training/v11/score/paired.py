"""Paired recording-session intervals for the 224-photo primary field panel.

Usage: python score/paired.py baseline.json candidate.json
Pass the per-photo JSON arrays produced by score/index.cjs, optionally wrapped
as {"rows": [...]}. If supplied, supplemental photos are omitted. Only the
original and fresh strata, with each session's extra photos, enter the analysis.

The point estimate and 95% percentile limits describe candidate minus baseline.
Rates are fractions. Count errors, bias and unmatched detections are per photo.
The bootstrap conditions on the fitted models and their chosen operating points.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


SEED = 6259
REPETITIONS = 5000
# Sorted primary manifest and per-image reference counts from score/index.cjs.
FIELDS = ("name", "session", "group", "stratum", "crop_ref", "weed_ref", "tiny_ref", "small_ref")
PANEL_SHA256 = "022d19eb980c8b884433fd4b58bce188a4820d85c247d47a25f1223da04847f0"


def read_rows(path):
    raw = Path(path).read_bytes()
    text = raw.decode("utf-16" if raw.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig")
    value = json.loads(text)
    return value["rows"] if isinstance(value, dict) else value


def primary(rows):
    if len(rows) not in (224, 231) or len({r["name"] for r in rows}) != len(rows):
        raise ValueError("Supply 224 primary or 231 expanded unique field photos")
    # Verify both the panel membership and the order-independent reference data.
    selected = [r for r in rows if r["group"] in ("original", "fresh", "extra")]
    if len(selected) != 224:
        raise ValueError("Expected 224 primary photos")
    text = "\n".join(sorted(",".join(str(r[k]) for k in FIELDS) for r in selected))
    if hashlib.sha256(text.encode("utf-8")).hexdigest() != PANEL_SHA256:
        raise ValueError("Panel or references differ from the v1.0 primary field benchmark")
    for row in selected:
        for cls in ("tiny", "weed", "crop", "small"):
            hits = row[cls + "_hit"]
            if type(hits) is not int or not 0 <= hits <= row[cls + "_ref"]:
                raise ValueError("Invalid reference hit count on " + row["name"])
            if cls != "small":
                pred = row[cls + "_pred"]
                correct = row["tiny_pred_hit"] if cls == "tiny" else hits
                if type(pred) is not int or type(correct) is not int or not 0 <= correct <= pred:
                    raise ValueError("Invalid prediction count on " + row["name"])
        if (row["tiny_pred"] > row["weed_pred"] or row["tiny_pred_hit"] > row["weed_hit"]
                or row["tiny_hit"] + row["small_hit"] > row["weed_hit"]):
            raise ValueError("Invalid size subset on " + row["name"])
    return selected


def make_weights(rows):
    # Reuse the two successive multinomial draws and session ordering of score.py.
    rng = np.random.default_rng(SEED)
    parts, groups = [], []
    for stratum, n in ((1, 19), (2, 39)):
        names = sorted({r["session"] for r in rows if r["stratum"] == stratum})
        if len(names) != n:
            raise ValueError("Unexpected session count")
        groups.extend(names)
        parts.append(rng.multinomial(n, [1/n] * n, size=REPETITIONS))
    weights = np.vstack((np.ones(len(groups), dtype=np.int64), np.hstack(parts)))
    return groups, weights


def ratio(a, b):
    return np.divide(a, b, out=np.full(len(a), np.nan), where=b != 0)


def estimates(rows, groups, weights):
    blocks = {s: [] for s in groups}
    for r in rows:
        blocks[r["session"]].append(r)

    def totals(f):
        return weights @ np.array([sum(f(r) for r in blocks[s]) for s in groups], dtype=np.int64)

    frames = totals(lambda r: 1)
    result = {}
    for cls in ("tiny", "weed", "crop"):
        prefix = cls + "_"
        pred_key, ref_key = prefix + "pred", prefix + "ref"
        pred, ref = totals(lambda r: r[pred_key]), totals(lambda r: r[ref_key])
        hits = totals(lambda r: r[prefix + "hit"])
        # Tiny size is defined separately on the reference and prediction sides.
        correct = totals(lambda r: r["tiny_pred_hit"]) if cls == "tiny" else hits
        precision, recall = ratio(correct, pred), ratio(hits, ref)
        result[prefix + "precision"] = precision
        result[prefix + "recall"] = recall
        f1 = ratio(2 * precision * recall, precision + recall)
        f1[(precision + recall) == 0] = 0
        result[prefix + "f1"] = f1
        result[prefix + "fp_per_photo"] = ratio(pred - correct, frames)
        result[prefix + "mae"] = ratio(totals(lambda r: abs(r[pred_key] - r[ref_key])), frames)
        result[prefix + "bias"] = ratio(pred - ref, frames)
    result["small_recall"] = ratio(totals(lambda r: r["small_hit"]), totals(lambda r: r["small_ref"]))
    return result


def finite(value):
    return float(value) if np.isfinite(value) else None


def compare(baseline, candidate):
    old, new = primary(baseline), primary(candidate)
    groups, weights = make_weights(old)
    a, b = [estimates(rows, groups, weights) for rows in (old, new)]
    metrics = {}
    for key in a:
        delta = b[key] - a[key]
        valid = delta[1:][np.isfinite(delta[1:])]
        low, high = np.percentile(valid, [2.5, 97.5]) if len(valid) else (np.nan, np.nan)
        metrics[key] = dict(baseline=finite(a[key][0]), candidate=finite(b[key][0]),
                            difference=finite(delta[0]), low=finite(low), high=finite(high),
                            valid=len(valid))
    return dict(seed=SEED, repetitions=REPETITIONS, frames=len(old), sessions=len(groups),
                contrast="candidate - baseline", metrics=metrics)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("baseline")
    cli.add_argument("candidate")
    args = cli.parse_args()
    print(json.dumps(compare(read_rows(args.baseline), read_rows(args.candidate)),
                     indent=2, allow_nan=False))
