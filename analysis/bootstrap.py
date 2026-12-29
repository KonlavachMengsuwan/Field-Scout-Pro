"""Verify the stored paired session bootstrap with NumPy 1.26.4."""
import json

import numpy as np

from reproduce import DATA, EDITIONS, check_intervals, components, read_table, require


def replay(rows, archive):
    check_intervals(rows, archive)
    main = [r for r in rows if r["main"]]
    rng = np.random.default_rng(archive["seed"])
    blocks, weights = [], []
    for stratum, n in [(1, 19), (2, 39)]:
        sessions = sorted({r["session"] for r in main if r["stratum"] == stratum})
        require(len(sessions) == n, "Unexpected stratum size")
        blocks.extend([r for r in main if r["session"] == session] for session in sessions)
        weights.append(rng.multinomial(n, [1 / n] * n, size=archive["repetitions"]))
    require(sum(map(len, blocks)) == len(main) == 224, "Sessions must partition the field photos")
    # Both editions use exactly the same draw of entire sessions.
    draws = np.concatenate(weights, axis=1)
    counts = {ed: [components(block, ed) for block in blocks] for ed in EDITIONS}

    def resample(ed, name):
        num, den = (draws @ np.array([block[name] for block in counts[ed]], dtype=np.int64)).T
        return np.divide(num, den, out=np.full(len(num), np.nan), where=den != 0)

    print("Detail minus Multi | paired 95% percentile intervals")
    for name, saved in archive["metrics"].items():
        delta = resample("detail", name) - resample("multi", name)
        require(np.isfinite(delta).sum() == saved["valid"], name)
        low, high = np.nanpercentile(delta, [2.5, 97.5])
        require(np.allclose([low, high], [saved["low"], saved["high"]], rtol=0, atol=1e-12), name)
        scale, unit = (1, "plants/photo") if name == "crop_mae" else (100, "pp")
        print(f"{name:15} {scale * saved['difference']:+7.3f} "
              f"[{scale * low:+7.3f}, {scale * high:+7.3f}] {unit}")


if __name__ == "__main__":
    replay(read_table("paired_counts.csv"),
           json.loads((DATA / "session_intervals.json").read_text(encoding="utf-8")))
