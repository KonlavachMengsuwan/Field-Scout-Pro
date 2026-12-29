"""Check the published v1.0 logs with Python's standard library."""

import csv
import json
import math
from pathlib import Path

RECORDS = Path(__file__).resolve().parent / "records"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def record(name):
    return json.loads((RECORDS / f"{name}.json").read_text(encoding="utf-8"))


def check_curve(name, epochs, resets):
    with (RECORDS / f"{name}.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    require(len(rows) == epochs, f"{name} has an unexpected epoch count")
    previous = 0
    observed = []
    for epoch, row in enumerate(rows, 1):
        require(int(row["epoch"]) == epoch, f"Missing or repeated epoch {epoch}")
        for column, value in row.items():
            number = float(value)
            require(math.isfinite(number) and number >= 0, f"Check {name} {column}")
            if column.startswith("metrics/"):
                require(number <= 1, f"Out-of-range metric in {name} {column}")
        elapsed = float(row["time"])
        if elapsed < previous:
            observed.append(epoch)
        previous = elapsed
    require(observed == resets, f"Unexpected timer resets for {name}")
    box = float(rows[-1]["metrics/mAP50-95(B)"])
    mask = float(rows[-1]["metrics/mAP50-95(M)"])
    print(f"{name:6}  epoch {epochs}  validation mAP50-95  box {box:.5f}  mask {mask:.5f}")


def check_staging():
    tiny = record("tiny-summary")
    potato = record("potato-summary")
    views = sum(row["windows"] for key, row in potato.items() if key != "validation")
    require(tiny["train"]["windows"] == 2151 and views == 1088, "Check training totals")
    require(tiny["val"]["windows"] == 184, "Check tiny validation window count")
    require(potato["validation"]["windows"] == 145, "Check potato validation count")
    require(potato["zoom"]["windows"] == 3 * potato["field"]["windows"], "Check zooms")
    require(potato["group"]["windows"] == 2 * potato["backdrop"]["windows"], "Check groups")
    print(f"Training views  tiny {tiny['train']['windows']}  potato {views}")


def check_calibration():
    calibration = record("validation")
    require(calibration["chosen"] == record("config"), "Thresholds differ from calibration")
    print("Validation before final mask assignment")
    for name in ("before", "result"):
        counts = calibration[name]
        ratios = {
            "precision": counts["wh"] / counts["wp"],
            "f1": 2 * counts["wh"] / (counts["wp"] + counts["wn"]),
            "tinyRecall": counts["th"] / counts["tn"],
            "tinyPrecision": counts["correctTiny"] / counts["tp"],
        }
        for key, ratio in ratios.items():
            require(math.isclose(counts[key], ratio), f"Check {name} {key}")
        print(f"{name:6}  tiny recall {ratios['tinyRecall']:.1%}  "
              f"tiny precision {ratios['tinyPrecision']:.1%}  weed F1 {ratios['f1']:.3f}")


if __name__ == "__main__":
    check_staging()
    check_curve("tiny", 17, [15])
    check_curve("potato", 19, [])
    check_calibration()
