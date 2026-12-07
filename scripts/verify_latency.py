"""Recompute a latency summary from its raw per-call timings and check it matches the saved summary.

Usage: python scripts/verify_latency.py <tag>
Reads results/latency_<tag>.json and results/latency_<tag>_raw.csv.gz (written by early_exit.benchmark).
Standard library only. Exit code 0 = every check passed; 1 = at least one mismatch.
"""

import csv
import gzip
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASE, ROUTED = "baseline_full_depth", "early_exit_routed"


def pct(values, q):  # same nearest-rank rule as early_exit/benchmark.py
    s = sorted(values)
    return s[max(0, min(len(s) - 1, int(round(q / 100 * (len(s) - 1)))))]


def main(tag: str) -> int:
    summary = json.loads((ROOT / "results" / f"latency_{tag}.json").read_text())
    with gzip.open(ROOT / "results" / f"latency_{tag}_raw.csv.gz", "rt", newline="") as f:
        rows = list(csv.DictReader(f))
    locked = json.loads((ROOT / "results" / "threshold.json").read_text())

    us = {BASE: [], ROUTED: []}
    by_path = {"early": [], "full": []}
    pairs = {}
    for r in rows:
        v = int(r["ns"]) / 1000
        us[r["mode"]].append(v)
        if r["mode"] == ROUTED:
            by_path[r["path"]].append(v)
        pairs.setdefault((r["round"], r["image"]), {})[r["mode"]] = v

    checks = []

    def check(name, got, want, tol=1e-6):
        ok = abs(got - want) <= tol if isinstance(want, float) else got == want
        checks.append(ok)
        print(f"{'OK ' if ok else 'BAD'} {name}: recomputed={got} saved={want}")

    p = summary["protocol"]
    expected_n = p["n_images"] * p["rounds"]
    check("threshold matches lock", summary["threshold"], locked["threshold_repr"])
    check("protocol threads", p["threads"], 1)
    check("protocol batch size", p["batch_size"], 1)
    for m in (BASE, ROUTED):
        check(f"{m} n", len(us[m]), summary[m]["n"])
        check(f"{m} n = images x rounds", len(us[m]), expected_n)
        check(f"{m} median_us", statistics.median(us[m]), summary[m]["median_us"])
        check(f"{m} p95_us", pct(us[m], 95), summary[m]["p95_us"])
        check(f"{m} mean_us", statistics.fmean(us[m]), summary[m]["mean_us"])
    for path, vals in by_path.items():
        check(f"routed/{path} n", len(vals), summary["early_exit_routed_by_path"][path]["n"])
        check(f"routed/{path} median_us", statistics.median(vals), summary["early_exit_routed_by_path"][path]["median_us"])
    check("every (round, image) has both modes", sum(len(v) == 2 for v in pairs.values()), expected_n)
    mb, mr = statistics.median(us[BASE]), statistics.median(us[ROUTED])
    pb, pr = pct(us[BASE], 95), pct(us[ROUTED], 95)
    check("median change %", 100 * (mr - mb) / mb, summary["median_latency_change_pct"])
    check("p95 change %", 100 * (pr - pb) / pb, summary["p95_latency_change_pct"])
    diffs = [v[BASE] - v[ROUTED] for _, v in sorted(pairs.items(), key=lambda kv: (int(kv[0][0]), int(kv[0][1])))]
    check("paired diff median_us", statistics.median(diffs), summary["paired_diff_baseline_minus_routed_us"]["median"])

    exit_rate = len(by_path["early"]) / len(us[ROUTED])
    metrics_path = ROOT / "results" / "test_metrics.json"
    if p["n_images"] == 10_000 and metrics_path.exists():
        check("exit rate equals locked test exit rate", exit_rate, json.loads(metrics_path.read_text())["early_exit_rate"])

    print(f"\nmedian {mb:.1f} -> {mr:.1f} us ({100 * (mr - mb) / mb:+.1f}%), "
          f"p95 {pb:.1f} -> {pr:.1f} us ({100 * (pr - pb) / pb:+.1f}%), exit rate {exit_rate:.1%}")
    print(f"{sum(checks)}/{len(checks)} checks passed")
    return 0 if all(checks) else 1


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python scripts/verify_latency.py <tag>")
    sys.exit(main(sys.argv[1]))
