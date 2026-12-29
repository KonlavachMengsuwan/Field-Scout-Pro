"""Reproduce the v1.0 browser comparison from anonymized counts, using only Python."""
import argparse
import csv
import json
from collections import Counter
from math import isclose
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"
EDITIONS = ("multi", "detail")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_table(name):
    with (DATA / name).open(encoding="utf-8", newline="") as stream:
        return [
            {k: v if k in {"mode", "band"} else int(v) for k, v in row.items()}
            for row in csv.DictReader(stream)
        ]


def check_row(r):
    """Check one-to-one matching bounds and paired changes within a photo."""
    error = f"Inconsistent counts in photo {r['photo']}"
    require(all(v >= 0 for v in r.values()) and r["main"] in (0, 1), error)
    require(r["overlap_ref"] <= r["potato_ref"] <= r["crop_ref"], error)
    require(r["tiny_ref"] + r["small_ref"] <= r["weed_ref"], error)
    require(bool(r["overlap_ref"]) == bool(r["pairs_ref"]), error)
    for edition in EDITIONS:
        p = {k.removeprefix(edition + "_"): v for k, v in r.items() if k.startswith(edition + "_")}
        for kind in ("crop", "weed"):
            require(p[kind + "_hit"] <= min(r[kind + "_ref"], p[kind + "_pred"]), error)
        require(p["tiny_hit"] <= r["tiny_ref"] and p["small_hit"] <= r["small_ref"], error)
        require(p["tiny_hit"] + p["small_hit"] <= p["weed_hit"], error)
        require(p["tiny_pred_hit"] <= p["tiny_pred"] <= p["weed_pred"], error)
        require(p["tiny_pred_hit"] <= p["weed_hit"], error)
        require(p["potato_named"] <= p["potato_pred"] <= p["crop_pred"], error)
        require(p["potato_named"] <= p["potato_hit"] <= min(r["potato_ref"], p["crop_hit"]), error)
        require(p["overlap_named"] <= p["overlap_hit"] <= min(r["overlap_ref"], p["potato_hit"]), error)
        require(p["overlap_named"] <= p["potato_named"], error)
        require(p["pairs_named"] <= p["pairs_hit"] <= r["pairs_ref"], error)
        if p["pairs_hit"]:
            require(p["overlap_hit"] >= 2, error)
        if p["pairs_named"]:
            require(p["overlap_named"] >= 2, error)
    retained = r["multi_tiny_hit"] - r["tiny_lost"]
    require(retained >= 0 and retained + r["tiny_added"] == r["detail_tiny_hit"], error)
    require(r["multi_tiny_hit"] + r["tiny_added"] <= r["tiny_ref"], error)


def ratio(num, den):
    return num / den if den else None


def detection(n, p, hits):
    return dict(reference=n, predicted=p, matched=hits, missed=n - hits, extra=p - hits,
                recall=ratio(hits, n), precision=ratio(hits, p), f1=ratio(2 * hits, n + p))


def totals(rows):
    counts = Counter()
    for r in rows:
        counts.update(r)
    return counts


def weed_bands(records, weed, tiny):
    """Reconcile the independent size table with the paired counts."""
    bands = {}
    for record in records:
        name = record["band"]
        n, m = record["reference"], record["matched"]
        p, q = record["predicted"], record["correct_predictions"]
        within = record["within_band_matches"]
        require(name not in bands and 0 <= within <= m <= n and within <= q <= p, name)
        bands[name] = dict(reference=n, matched=m, predicted=p, correct_predictions=q,
                           within_band_matches=within, missed=n - m, false_positive=p - q,
                           recall=ratio(m, n), precision=ratio(q, p))
    groups = [
        (["under_10", "10_to_19", "20_to_29"], bands["under_30"]),
        (["30_to_79", "80_to_159"], bands["30_to_159"]),
        (["under_30", "30_to_79", "80_to_159", "160_or_more"], weed),
    ]
    for keys, whole in groups:
        for field in ("reference", "predicted", "matched", "correct_predictions"):
            expected = whole.get(field, whole["matched"])
            require(sum(bands[k][field] for k in keys) == expected, f"Band totals for {field}")
    for key, value in tiny.items():
        require(value == bands["under_30"][key], f"Under-30 discrepancy in {key}")
    return bands


def mean_error(rows, ed, kind):
    errors = [abs(r[ed + "_" + kind + "_pred"] - r[kind + "_ref"]) for r in rows]
    return sum(errors) / len(errors)


def group(rows):
    return dict(frames=len(rows), sessions=len({r["session"] for r in rows}))


def main_scores(rows, ed, bands):
    c = totals(rows)

    def p(key):
        return c[ed + "_" + key]

    crop = detection(c["crop_ref"], p("crop_pred"), p("crop_hit"))
    weed = detection(c["weed_ref"], p("weed_pred"), p("weed_hit"))
    tiny = dict(reference=c["tiny_ref"], matched=p("tiny_hit"),
                predicted=p("tiny_pred"), correct_predictions=p("tiny_pred_hit"))
    weed.update(small=c["small_ref"], small_matched=p("small_hit"),
                small_recall=ratio(p("small_hit"), c["small_ref"]),
                count_mae=mean_error(rows, ed, "weed"), tiny_count_mae=mean_error(rows, ed, "tiny"),
                by_long_edge_px=weed_bands(bands, weed, tiny))
    count = dict(mae=mean_error(rows, ed, "crop"),
                 exact=sum(r["crop_ref"] == r[ed + "_crop_pred"] for r in rows))
    return dict(**group(rows), crop=crop, weed=weed, count=count)


def potato_scores(rows, ed):
    c = totals(rows)

    def p(key):
        return c[ed + "_" + key]

    n, hits = c["potato_ref"], p("potato_hit")
    issued, named = p("potato_pred"), p("potato_named")
    overlap = dict(reference=c["overlap_ref"], located=p("overlap_hit"), named=p("overlap_named"),
                   pairs=c["pairs_ref"], pairs_located=p("pairs_hit"), pairs_named=p("pairs_named"))
    potato = dict(reference=n, located=hits, recall=ratio(hits, n), issued=issued, named=named,
                  precision=ratio(named, issued), false_positive=issued - named,
                  mae=mean_error(rows, ed, "potato"), overlapping={"10": overlap})
    return dict(**group(rows), potato=potato)


def calculate(rows, bands):
    for r in rows:
        check_row(r)
    main = [r for r in rows if r["main"]]
    potatoes = [r for r in rows if r["potato_ref"]]
    crowded = [r for r in potatoes if r["pairs_ref"]]
    require(len({r["photo"] for r in rows}) == len(rows) == 231, "Expected 231 distinct photos")
    require(group(main) == {"frames": 224, "sessions": 58}, "Unexpected main cohort")
    require(group(potatoes) == {"frames": 7, "sessions": 3} and len(crowded) == 2, "Potato subset")
    require(len(bands) == 16, "Expected eight size bands per edition")
    result = {}
    for ed in EDITIONS:
        result[ed] = dict(
            combined=main_scores(main, ed, [r for r in bands if r["mode"] == ed]),
            potatoes=potato_scores(potatoes, ed),
            potato_overlap10=potato_scores(crowded, ed),
            all=potato_scores(rows, ed),
        )
    for band in result["multi"]["combined"]["weed"]["by_long_edge_px"]:
        counts = [result[e]["combined"]["weed"]["by_long_edge_px"][band]["reference"] for e in EDITIONS]
        require(counts[0] == counts[1], f"Edition-specific reference count for {band}")
    c = totals(main)
    added, lost = c["tiny_added"], c["tiny_lost"]
    changes = dict(added=added, lost=lost, retained=c["multi_tiny_hit"] - lost, net=added - lost)
    result["paired"] = {"combined": {"under_30": changes}}
    return result


def components(rows, ed):
    """Numerator and denominator of each statistic resampled by capture session."""
    c = totals(rows)
    def p(name):
        return c[ed + "_" + name]

    return {
        "tiny_recall": (p("tiny_hit"), c["tiny_ref"]),
        "tiny_precision": (p("tiny_pred_hit"), p("tiny_pred")),
        "small_recall": (p("small_hit"), c["small_ref"]),
        "weed_recall": (p("weed_hit"), c["weed_ref"]),
        "weed_precision": (p("weed_hit"), p("weed_pred")),
        "crop_recall": (p("crop_hit"), c["crop_ref"]),
        "crop_precision": (p("crop_hit"), p("crop_pred")),
        "crop_mae": (sum(abs(r[ed + "_crop_pred"] - r["crop_ref"]) for r in rows), len(rows)),
    }


def check_intervals(rows, archive):
    main = [r for r in rows if r["main"]]
    require(len({r["session"] for r in main}) == archive["sessions"] == 58, "Session count")
    require(archive["seed"] == 6259 and archive["repetitions"] == 5000, "Resampling settings")
    before, after = [components(main, e) for e in EDITIONS]
    require(before.keys() == archive["metrics"].keys(), "Interval metric names")
    for name, saved in archive["metrics"].items():
        difference = ratio(*after[name]) - ratio(*before[name])
        require(isclose(difference, saved["difference"], abs_tol=1e-12), name)
        require(saved["low"] <= saved["high"] and saved["valid"] == 5000, name)


def display(result):
    print("Weeds under 30 pixels | 224 field photos")
    for ed in EDITIONS:
        t = result[ed]["combined"]["weed"]["by_long_edge_px"]["under_30"]
        print(f"{ed:6}  recall {t['matched']}/{t['reference']} ({t['recall']:.1%})"
              f"   precision {t['correct_predictions']}/{t['predicted']} ({t['precision']:.1%})")
    print("\nPotato overlap | 2 crowded photos | count MAE also shown for all 7 potato photos")
    for ed in EDITIONS:
        o = result[ed]["potatoes"]["potato"]["overlapping"]["10"]
        mae = result[ed]["potatoes"]["potato"]["mae"]
        crowded = result[ed]["potato_overlap10"]["potato"]["mae"]
        print(f"{ed:6}  plants {o['located']}/{o['reference']}   complete pairs {o['pairs_located']}/{o['pairs']}"
              f"   MAE (2 photos) {crowded:.2f}   MAE (7 photos) {mae:.2f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Update data/metrics.json instead of checking it")
    args = parser.parse_args()
    rows = read_table("paired_counts.csv")
    result = calculate(rows, read_table("weed_bands.csv"))
    check_intervals(rows, json.loads((DATA / "session_intervals.json").read_text(encoding="utf-8")))
    path = DATA / "metrics.json"
    if args.write:
        path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    else:
        require(json.loads(path.read_text(encoding="utf-8")) == result, "Saved metrics differ from counts")
    display(result)


if __name__ == "__main__":
    main()
