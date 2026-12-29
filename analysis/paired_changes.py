"""Descriptive and post hoc paired analyses of the two offline editions.

Run from the repository root with Python 3.10+ and NumPy 1.26.4.
    python analysis/paired_changes.py

Reads public, anonymized counts after box matching. Prints JSON to standard
output. Rates use fractions, and count errors use plants per photograph.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


EDITIONS = ("multi", "detail")
DATA = Path(__file__).resolve().parents[1] / "data"


def read_rows(directory):
    with (directory / "paired_counts.csv").open(newline="", encoding="utf-8") as stream:
        return [{k: int(v) for k, v in row.items()} for row in csv.DictReader(stream)]


def column(rows, key):
    return np.array([row[key] for row in rows], dtype=np.int64)


def group_changes(before, after):
    return {
        "lower": int((after < before).sum()),
        "same": int((after == before).sum()),
        "higher": int((after > before).sum()),
    }


def session_weights(rows, archive):
    """One draw of sessions supplies the same weights to both editions.

    Session labels are anonymous. Sorting them within each stratum reproduces
    the archived order. Each image receives the multiplicity of its session.
    """
    if (archive["seed"], archive["repetitions"], archive["sessions"]) != (6259, 5000, 58):
        raise ValueError("Unexpected bootstrap specification")
    rng = np.random.default_rng(archive["seed"])
    blocks = []
    order = []
    for stratum, n in [(1, 19), (2, 39)]:
        keys = sorted({r["session"] for r in rows if r["stratum"] == stratum})
        if len(keys) != n or set(order).intersection(keys):
            raise ValueError("Unexpected recording-session partition")
        order.extend(keys)
        blocks.append(rng.multinomial(n, [1 / n] * n, size=archive["repetitions"]))
    by_session = np.concatenate(blocks, axis=1)
    return by_session[:, [order.index(r["session"]) for r in rows]]


def components(rows, edition):
    """Represent each pooled metric by its per-image numerators and denominators."""
    def pred(suffix):
        return column(rows, edition + "_" + suffix)

    result = {}
    ones = np.ones(len(rows), dtype=np.int64)
    for group in ("crop", "weed", "tiny"):
        ref = column(rows, group + "_ref")
        hits = pred(group + "_hit")
        proposed = pred(group + "_pred")
        # A matched tiny reference can have a prediction outside the tiny band.
        precision_hits = pred("tiny_pred_hit") if group == "tiny" else hits
        result[group + "_recall"] = hits, ref
        result[group + "_precision"] = precision_hits, proposed
        result[group + "_mae"] = abs(proposed - ref), ones
        result[group + "_bias"] = proposed - ref, ones
    # F1 pools all weed sizes, for which reference and prediction hits coincide.
    result["weed_f1"] = 2 * pred("weed_hit"), pred("weed_pred") + column(rows, "weed_ref")
    result["small_recall"] = pred("small_hit"), column(rows, "small_ref")
    return result


def estimate(rows, archive):
    """Check all archived endpoints, then summarize additional paired changes."""
    weights = session_weights(rows, archive)
    before, after = [components(rows, ed) for ed in EDITIONS]

    def calculate(parts):
        num, den = parts
        d = weights @ den
        if not np.all(d > 0):
            raise ValueError("Undefined bootstrap replicate")
        return float(num.sum() / den.sum()), (weights @ num) / d

    out = {}
    for key in before:
        a, x = calculate(before[key])
        b, y = calculate(after[key])
        lo, hi = np.percentile(y - x, [2.5, 97.5])
        out[key] = dict(multi=a, detail=b, difference=b - a, low=float(lo), high=float(hi))
    for key, record in archive["metrics"].items():
        fields = ("difference", "low", "high")
        if record["valid"] != len(weights) or not np.allclose(
            [out[key][k] for k in fields], [record[k] for k in fields], rtol=0, atol=1e-12
        ):
            raise ValueError(f"Could not reproduce archived interval for {key}")
    return {k: v for k, v in out.items() if k not in archive["metrics"]}


def counts(rows, group):
    ref = column(rows, group + "_ref")
    stats = {}
    errors = []
    for ed in EDITIONS:
        pred = column(rows, ed + "_" + group + "_pred")
        error = pred - ref
        errors.append(abs(error))
        stats[ed] = dict(
            reference=int(ref.sum()), predicted=int(pred.sum()),
            signed_error_sum=int(error.sum()), absolute_error_sum=int(abs(error).sum()),
            below_reference=int((error < 0).sum()), exact=int((error == 0).sum()),
            above_reference=int((error > 0).sum()),
        )
        if group != "tiny":
            matched = column(rows, ed + "_" + group + "_hit")
            stats[ed]["exact_with_missed_plants"] = int(((error == 0) & (matched < ref)).sum())
    stats["absolute_error_change_by_photo"] = group_changes(*errors)
    return stats


def tiny_coverage(rows):
    """Use only photos or sessions with at least one tiny reference."""
    positive = [r for r in rows if r["tiny_ref"] > 0]
    sessions = sorted({r["session"] for r in positive})
    photos = [column(positive, ed + "_tiny_hit") for ed in EDITIONS]
    by_session = [
        np.array([hits[column(positive, "session") == key].sum() for key in sessions])
        for hits in photos
    ]
    return dict(
        positive_photos=len(positive), positive_sessions=len(sessions),
        photos_with_a_match={ed: int((a > 0).sum()) for ed, a in zip(EDITIONS, photos)},
        matched_reference_change_by_photo=group_changes(*photos),
        matched_reference_change_by_session=group_changes(*by_session),
    )


def cases(rows):
    """Keep potato-positive photos and primary photos whose crop count changed."""
    keys = ("crop_pred", "crop_hit", "potato_pred", "potato_named")
    return [
        dict(
            photo=r["photo"], main=bool(r["main"]),
            crop_ref=r["crop_ref"], potato_ref=r["potato_ref"],
            **{ed: {key: r[ed + "_" + key] for key in keys} for ed in EDITIONS},
        )
        for r in sorted(rows, key=lambda x: x["photo"])
        if r["potato_ref"] or (r["main"] and r["multi_crop_pred"] != r["detail_crop_pred"])
    ]


def summarize(directory):
    rows = read_rows(directory)
    main = [r for r in rows if r["main"]]
    negative = [r for r in rows if r["potato_ref"] == 0]
    if len({r["photo"] for r in rows}) != len(rows) or (len(rows), len(main), len(negative)) != (231, 224, 224):
        raise ValueError("Unexpected image sets")
    archive = json.loads((directory / "session_intervals.json").read_text(encoding="utf-8"))
    return dict(
        primary_photos=len(main),
        counts={group: counts(main, group) for group in ("weed", "crop", "tiny")},
        tiny_coverage=tiny_coverage(main),
        post_hoc_intervals=estimate(main, archive),
        expanded_panel_without_potatoes=dict(
            photos=len(negative),
            **{
                ed: dict(
                    suggestions=int(column(negative, ed + "_potato_pred").sum()),
                    photos_with_suggestions=int((column(negative, ed + "_potato_pred") > 0).sum()),
                ) for ed in EDITIONS
            },
        ),
        cases=cases(rows),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA, help="Directory with the public data files")
    print(json.dumps(summarize(parser.parse_args().data), indent=2, allow_nan=False))
