"""Recalculate the v1.1 held-out field scores and paired session intervals.

Run python analysis/v11.py with NumPy 1.26.4. No image, network or model
access is required. The starting point is each photo's counts after matching.
"""
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np


DATA = Path(__file__).resolve().parents[1] / "data"
MODELS = ("old", "control", "A", "B", "C", "D", "E", "strict", "wide")
REFS = ("crop_ref", "weed_ref", "tiny_ref", "small_ref")
COUNTS = ("crop_pred", "crop_hit", "weed_pred", "weed_hit", "tiny_pred",
          "tiny_hit", "tiny_pred_hit", "tiny_same", "small_hit")
SEED, REPS = 6259, 5000


def require(condition, label):
    if not condition:
        raise ValueError(f"Check failed for {label}")


def equal(x, y, label):
    require(np.isclose(x, y, atol=1e-12, rtol=0), f"{label} ({x} versus {y})")


def table(filename):
    with (DATA / filename).open(encoding="utf-8-sig", newline="") as stream:
        return [{k: int(v) for k, v in row.items()} for row in csv.DictReader(stream)]


def check_rows(rows):
    prior = [r for r in table("paired_counts.csv") if r["main"] == 1]
    require(len(rows) == len(prior) == 224, "panel size")
    require(len({r["photo"] for r in rows}) == len(rows), "unique photo IDs")
    require(len({r["session"] for r in rows}) == 58, "recording sessions")

    # Three historical IDs share every historical measurement. They are
    # exchangeable for this check and have a new set of IDs in the paired file.
    def signature(r, prefix, interchangeable):
        key = 0 if r["photo"] in interchangeable else r["photo"]
        return (key, r["session"], r["stratum"], *(r[f] for f in REFS),
                *(r[prefix + f] for f in COUNTS if f != "tiny_same"))

    previous = Counter(signature(r, "detail_", {12, 111, 224}) for r in prior)
    current = Counter(signature(r, "old_", {232, 233, 234}) for r in rows)
    require(previous == current, "historical Detail scores")
    for r in rows:
        require(min(r.values()) >= 0, "nonnegative counts")
        for model in MODELS:
            tag = f"photo {r['photo']}, {model}"
            c = {k: r[f"{model}_{k}"] for k in COUNTS}
            for category in ("crop", "weed", "tiny", "small"):
                require(c[category + "_hit"] <= r[category + "_ref"], tag)
            for category in ("crop", "weed"):
                require(c[category + "_hit"] <= c[category + "_pred"], tag)
            require(c["tiny_pred_hit"] <= c["tiny_pred"] <= c["weed_pred"], tag)
            require(c["tiny_same"] <= min(c["tiny_hit"], c["tiny_pred_hit"]), tag)
            require(c["tiny_hit"] + c["small_hit"] <= c["weed_hit"], tag)
            require(c["tiny_hit"] + c["tiny_pred_hit"] - c["tiny_same"] <= c["weed_hit"], tag)
            for f in ("crop_pred", "crop_hit"):
                require(c[f] == r["old_" + f], tag)


def weights(rows):
    """First row = observed sample. Each other row repeats whole sessions."""
    rng = np.random.default_rng(SEED)
    parts = []
    for stratum, count in ((1, 19), (2, 39)):
        sessions = sorted({r["session"] for r in rows if r["stratum"] == stratum})
        require(len(sessions) == count, f"stratum {stratum}")
        membership = np.array([[s == r["session"] for r in rows] for s in sessions],
                              dtype=np.int64)
        draws = rng.multinomial(count, [1 / count] * count, size=REPS)
        parts.append(draws @ membership)
    require(all(r["stratum"] in (1, 2) for r in rows), "stratum ID")
    return np.vstack((np.ones(len(rows), dtype=np.int64), sum(parts)))


def ratio(num, den):
    return np.divide(num, den, out=np.full(len(num), np.nan), where=den != 0)


def estimates(rows, model, w):
    """Calculate pooled scores, preserving the two sides of the size cutoff."""
    n = w.sum(axis=1)
    point = {"frames": int(n[0]), "sessions": len({r["session"] for r in rows})}
    scores = {}
    counts = {}
    for f in (*REFS, *COUNTS):
        col = f if f in REFS else f"{model}_{f}"
        counts[f] = np.array([r[col] for r in rows], dtype=np.int64)
        point[f] = int(counts[f].sum())

    for category in ("tiny", "weed", "crop", "small"):
        p = category + "_"
        hit, ref = w @ counts[p + "hit"], w @ counts[p + "ref"]
        recall = scores[p + "recall"] = ratio(hit, ref)
        if category == "small":
            continue
        pred = w @ counts[p + "pred"]
        correct = w @ counts["tiny_pred_hit"] if category == "tiny" else hit
        prec = scores[p + "precision"] = ratio(correct, pred)
        f1 = ratio(2 * prec * recall, prec + recall)
        f1[prec + recall == 0] = 0
        scores[p + "f1"] = f1
        scores[p + "fp_per_photo"] = ratio(pred - correct, n)
        scores[p + "mae"] = ratio(w @ np.abs(counts[p + "pred"] - counts[p + "ref"]), n)
        scores[p + "bias"] = ratio(pred - ref, n)
        point[p + "fp"] = int(pred[0] - correct[0])
        point[p + "fn"] = int(ref[0] - hit[0])
    point.update({k: float(a[0]) for k, a in scores.items() if not k.endswith("fp_per_photo")})
    return point, scores


def check_intervals(model, base, current, saved):
    require((saved["seed"], saved["repetitions"], saved["frames"], saved["sessions"])
            == (SEED, REPS, 224, 58), "resampling design")
    require(saved["metrics"].keys() == current.keys(), "interval endpoints")
    for f, values in current.items():
        diff = values - base[f]
        sample = diff[1:][np.isfinite(diff[1:])]
        lower, upper = np.percentile(sample, [2.5, 97.5])
        expected = saved["metrics"][f]
        actual = dict(baseline=base[f][0], candidate=values[0], difference=diff[0],
                      low=lower, high=upper, valid=len(sample))
        for key, value in actual.items():
            equal(value, expected[key], f"{model} {f} {key}")


def check_bands(model, point, summary):
    bands = summary["bands"][model]
    tiny = bands["under_30"]
    for field, key in [("reference", "tiny_ref"), ("matched", "tiny_hit"),
                       ("predicted", "tiny_pred"), ("correct_predictions", "tiny_pred_hit"),
                       ("within_band_matches", "tiny_same"), ("false_positive", "tiny_fp")]:
        require(tiny[field] == point[key], f"{model} {field}")
    for field, key in [("reference", "weed_ref"), ("matched", "weed_hit"),
                       ("predicted", "weed_pred"), ("correct_predictions", "weed_hit")]:
        total = sum(bands[k][field] for k in ("under_30", "30_to_159", "160_or_more"))
        require(total == point[key], f"{model} pooled {field}")
        for group, parts in (("under_30", ("under_10", "10_to_19", "20_to_29")),
                             ("30_to_159", ("30_to_79", "80_to_159"))):
            require(sum(bands[k][field] for k in parts) == bands[group][field], group)
    for band, m in bands.items():
        require(m["false_positive"] == m["predicted"] - m["correct_predictions"], band)
        require(m["missed"] == m["reference"] - m["matched"], band)
        for rate, num, den in [("recall", "matched", "reference"),
                               ("precision", "correct_predictions", "predicted")]:
            if m[den]:
                equal(m[num] / m[den], m[rate], band)
            else:
                require(m[rate] is None, band)
        if model != "old":
            ch = summary["changes"][model][band]
            require(ch["retained"] + ch["gained"] == m["matched"], band)
            require(ch["retained"] + ch["lost"] == summary["bands"]["old"][band]["matched"], band)
            require(ch["net"] == ch["gained"] - ch["lost"], band)


def selection(summary):
    """Review finalists using validation alone. The search grid is not reconstructed."""
    val = summary["validation"]["results"]
    base = val["old"]["metrics"]
    rank = {}
    for key in ("A", "B", "C", "D", "E"):
        rec = val[key]
        m = rec["metrics"]
        guard = (m["weed_fp"] <= base["weed_fp"] and m["weed_f1"] >= base["weed_f1"] - .002
                 and m["small_recall"] >= base["small_recall"] - .01
                 and m["crop_hit"] == base["crop_hit"] and m["crop_pred"] == base["crop_pred"])
        gain, decrease = m["tiny_hit"] - base["tiny_hit"], base["tiny_fp"] - m["tiny_fp"]
        tier = 0 if not guard else 3 if min(gain, decrease) > 0 else 2 if min(gain, decrease) == 0 else 1
        prec, rec_rate = m["tiny_precision"], m["tiny_recall"]
        score = (1 + 1.25**2) * prec * rec_rate / (1.25**2 * prec + rec_rate)
        require(tier == rec["tier"], f"{key} selection tier")
        equal(score, rec["utility"], f"{key} weighted F score")
        rank[key] = (tier, score, -m["tiny_fp"], m["tiny_hit"])
    return max(rank, key=rank.get)


def main():
    rows = table("v11/paired.csv")
    check_rows(rows)
    summary = json.loads((DATA / "v11/summary.json").read_text(encoding="utf-8"))
    winner = selection(summary)
    require(winner == summary["winner"], "validation winner")
    for panel in (summary["validation"], summary):
        require(panel["profiles"]["standard"] == panel["results"][winner], "standard setting")
    w = weights(rows)
    print(f"Validation choice {winner} | Test panel, {len(rows)} photographs in 58 sessions")
    print("System    Found   False positives    Recall  Precision       F1      MAE")
    for k in MODELS:
        section = "results" if k in summary["results"] else "profiles"
        saved = summary[section][k]
        require(saved["config"] == summary["validation"][section][k]["config"], k)
        p, scores = estimates(rows, k, w)
        require(p.keys() == saved["metrics"].keys(), "point endpoints")
        for name, value in p.items():
            equal(value, saved["metrics"][name], f"{k} {name}")
        check_bands(k, p, summary)
        if k == "old":
            baseline = scores
        else:
            check_intervals(k, baseline, scores, summary["paired"][k])
        print(f"{k:8} {p['tiny_hit']:6d} {p['tiny_fp']:17d} {p['tiny_recall']:9.2%}"
              f" {p['tiny_precision']:10.2%} {p['tiny_f1']:8.2%} {p['tiny_mae']:8.3f}")
    print("All checks passed. Changes from v1.0 to Standard with 95% session intervals")
    for field, v in summary["paired"][winner]["metrics"].items():
        print(f"{field:22} {v['difference']:+.5f} [{v['low']:+.5f}, {v['high']:+.5f}]")


if __name__ == "__main__":
    main()
