"""Batch-size-one CPU latency: full-depth baseline vs. early-exit routing at the LOCKED threshold.

Usage: python -m early_exit.benchmark --tag <machine-name>
Writes results/latency_<tag>.json (summary) and results/latency_<tag>_raw.csv.gz (every timed call).

Protocol (frozen in PROTOCOL.md):
- threads fixed before any torch work (torch.set_num_threads / set_num_interop_threads)
- inputs: the first BENCH_N_IMAGES official test images, preprocessed into tensors BEFORE timing
- warm-up: BENCH_WARMUP untimed calls per mode, alternating
- BENCH_ROUNDS passes; within a pass each image is run in both modes back to back, order
  alternating by (image index + round) parity; Python GC disabled during timed passes
- timed section: one call of predict_full / predict_routed (model forward + routing + argmax)
  measured with time.perf_counter_ns; no data loading, logging or UI inside it
"""

import argparse
import gc
import gzip
import io
import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path

import torch

from early_exit import config

torch.set_num_threads(config.BENCH_THREADS)
torch.set_num_interop_threads(config.BENCH_THREADS)

from early_exit.data import load_split, to_tensor  # noqa: E402
from early_exit.evaluate import load_locked  # noqa: E402
from early_exit.routing import predict_full, predict_routed  # noqa: E402
from early_exit.select_threshold import load_model  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def cpu_name() -> str:
    if sys.platform.startswith("linux"):
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    if sys.platform == "win32":
        try:
            import winreg
            k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    return platform.processor() or "unknown"


def pct(values, q):
    s = sorted(values)
    k = max(0, min(len(s) - 1, int(round(q / 100 * (len(s) - 1)))))
    return s[k]


def summarize(ns):
    us = [v / 1000 for v in ns]
    return {"n": len(us), "median_us": statistics.median(us), "p95_us": pct(us, 95), "mean_us": statistics.fmean(us)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default=platform.node() or "machine")
    ap.add_argument("--n-images", type=int, default=config.BENCH_N_IMAGES)
    ap.add_argument("--rounds", type=int, default=config.BENCH_ROUNDS)
    args = ap.parse_args()

    locked = load_locked()
    thr = locked["threshold"]
    model = load_model()
    x, _ = load_split("test")
    images = [t.unsqueeze(0).contiguous() for t in to_tensor(x[: args.n_images])]

    modes = {
        "baseline_full_depth": lambda img: predict_full(model, img),
        "early_exit_routed": lambda img: predict_routed(model, img, thr),
    }
    names = list(modes)

    for i in range(config.BENCH_WARMUP):
        img = images[i % len(images)]
        for m in names:
            modes[m](img)

    timings = {m: [] for m in names}
    raw = []
    clock = time.perf_counter_ns
    gc.collect()
    gc.disable()
    t_start = time.time()
    try:
        for r in range(args.rounds):
            for i, img in enumerate(images):
                order = names if (i + r) % 2 == 0 else names[::-1]
                for m in order:
                    t0 = clock()
                    p = modes[m](img)
                    dt = clock() - t0
                    timings[m].append(dt)
                    raw.append((r, i, m, p.path, dt))
    finally:
        gc.enable()
    wall = time.time() - t_start

    base, rout = timings[names[0]], timings[names[1]]
    paired_diff_us = [(b - e) / 1000 for b, e in zip(base, rout)]  # same image, same round
    routed_by_path = {p: [dt for (_, _, m, pp, dt) in raw if m == names[1] and pp == p] for p in ("early", "full")}

    s_base, s_rout = summarize(base), summarize(rout)
    out = {
        "tag": args.tag,
        "threshold": locked["threshold_repr"],
        "baseline_full_depth": s_base,
        "early_exit_routed": s_rout,
        "early_exit_routed_by_path": {p: summarize(v) if v else None for p, v in routed_by_path.items()},
        "median_speedup_x": s_base["median_us"] / s_rout["median_us"],
        "median_latency_change_pct": 100.0 * (s_rout["median_us"] - s_base["median_us"]) / s_base["median_us"],
        "p95_latency_change_pct": 100.0 * (s_rout["p95_us"] - s_base["p95_us"]) / s_base["p95_us"],
        "paired_diff_baseline_minus_routed_us": {"median": statistics.median(paired_diff_us),
                                                 "p05": pct(paired_diff_us, 5), "p95": pct(paired_diff_us, 95)},
        "early_exit_rate_in_benchmark": len(routed_by_path["early"]) / len(rout),
        "protocol": {"batch_size": 1, "threads": config.BENCH_THREADS, "interop_threads": config.BENCH_THREADS,
                     "warmup_calls_per_mode": config.BENCH_WARMUP, "rounds": args.rounds,
                     "n_images": len(images), "order": "interleaved, alternating by (image+round) parity",
                     "gc_disabled_during_timing": True, "timer": "time.perf_counter_ns",
                     "timed_section": "predict_full / predict_routed call only"},
        "hardware": {"cpu": cpu_name(), "logical_cpus": os.cpu_count(), "os": platform.platform(),
                     "python": platform.python_version(), "torch": torch.__version__,
                     "torch_threads_effective": torch.get_num_threads(),
                     "mkldnn": torch.backends.mkldnn.is_available()},
        "wall_seconds": round(wall, 1),
    }
    res = ROOT / "results"
    res.mkdir(exist_ok=True)
    (res / f"latency_{args.tag}.json").write_text(json.dumps(out, indent=2))
    buf = io.StringIO()
    buf.write("round,image,mode,path,ns\n")
    for row in raw:
        buf.write(",".join(map(str, row)) + "\n")
    with gzip.open(res / f"latency_{args.tag}_raw.csv.gz", "wt") as f:
        f.write(buf.getvalue())
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
