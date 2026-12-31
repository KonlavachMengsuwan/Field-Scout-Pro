"""Verify the public logs or recreate the v1.1 detector study in a new private workspace."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
RECORDS = HERE / "records"
STARTER = "1caa81c0195412efa411b632bcfb8c184939dddb6ae41f6a80c41b211ff257c3"


def check_logs():
    for key, n in zip("ABCDE", (17, 17, 17, 8, 14)):
        with (RECORDS / (key + ".csv")).open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        assert [int(r["epoch"]) for r in rows] == list(range(1, n + 1))
        metrics = ["train_accuracy"] if key == "E" else ["metrics/mAP50(B)", "metrics/mAP50(M)"]
        for col in metrics:
            assert all(0 <= float(r[col]) <= 1 for r in rows)
        print(f"{key} passed ({n} epochs)")
    load = lambda name: json.loads((RECORDS / name).read_text(encoding="utf8"))
    hard = load("summary.json")
    audit = load("training-audit.json")
    assert hard["eligible"] == audit["checked_detections"]
    assert sum(hard["selected"].values()) == audit["training_additions"] == 560
    assert hard["windows"] == load("staging.json")["train"]["windows"] + 560 == 2711
    assert audit["cross_split_overlap"] == 0
    assert load("E.json")["data"]["sources"]["mined"] == hard["eligible"]["background"]
    print("Published window and verifier totals agree.")


def replay(target, training, starter):
    target = target.resolve()
    training = training.resolve()
    if target.exists() or target.is_relative_to(PROJECT) or target.is_relative_to(training.parent):
        raise SystemExit("Use a new private working directory outside the repository and release.")
    if not (training / "Restore.py").is_file() or hashlib.sha256(starter.read_bytes()).hexdigest() != STARTER:
        raise SystemExit("Check the original Training folder and YOLO11s-seg starting checkpoint.")
    env = dict(os.environ, PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")
    for k in ("FSP_KIT", "FSP_BATCH"):
        env.pop(k, None)
    python = sys.executable
    target.mkdir(parents=True)
    for folder in ("base", "arch", "score", "verify"):
        shutil.copytree(HERE / folder, target / folder, ignore=shutil.ignore_patterns("__pycache__"))
    for pattern in ("*.py", "*.cjs"):
        for f in HERE.glob(pattern):
            if f.name != "run_study.py":
                shutil.copyfile(f, target / f.name)
    (target / "app").mkdir()
    for name in ("core.js", "mix.js", "overlap.js", "browser.js", "v11/detail.js"):
        shutil.copyfile(PROJECT / "app" / name, target / "app" / Path(name).name)
    shutil.copyfile(starter, target / "yolo11s-seg.pt")

    def run(*cmd):
        print("Running", *cmd, flush=True)
        subprocess.run(cmd, check=True, cwd=target, env=env)

    run("node", "-e", "require('playwright')")
    run(python, training / "Restore.py", target / "kit")
    run("node", "base/manifest.cjs")
    run("node", "base/audit.cjs")
    run("node", "score/index.cjs")
    run(python, "kit/work/detail/stage_tiny.py")
    run(python, "arch/init_p2.py", "--test")
    run(python, "-u", "queue11.py", "A", "B", "C", "mine", "D", "E")
    run(python, "audit_data.py")
    run("node", "base/cache.cjs", "5")
    run("node", "base/verify.cjs", "val")
    run(python, "-u", "capture.py", "val", "4", "A", "B", "C", "D", "E")
    run(python, "-u", "compare.py")
    run("node", "base/verify.cjs", "test")
    run("node", "base/verify.cjs", "all")
    print("Private test report", target / "evidence/test/summary.json")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Leave Python assertions enabled.")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--training", type=Path, help="Local v1.0 Training directory")
    p.add_argument("--starter", type=Path, help="Official yolo11s-seg.pt checkpoint")
    p.add_argument("--work", type=Path, help="New directory for private training and evaluation")
    opts = p.parse_args()
    check_logs()
    if opts.work or opts.starter or opts.training:
        if not (opts.work and opts.starter and opts.training):
            p.error("Supply all three arguments to retrain.")
        replay(opts.work, opts.training, opts.starter)
