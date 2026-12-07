# Confidence-Based Early Exit for Image Classification

[![ci](https://github.com/RyanJBush/Confidence-Based-Early-Exit-for-Image-Classification/actions/workflows/ci.yml/badge.svg)](https://github.com/RyanJBush/Confidence-Based-Early-Exit-for-Image-Classification/actions/workflows/ci.yml)

**Question.** Can a small image classifier stop early on confident predictions, cut measured
batch-size-one CPU latency, and keep held-out accuracy within 1.0 percentage point (pp) of
full-depth inference by the same network?

**Answer from this run: partly.** At the locked threshold, 82.7% of Fashion-MNIST test images
exited early. On a single-threaded cloud Xeon, median batch-one inference latency fell from 1,037 to
329 µs (68.3%). Test accuracy fell from 93.47% to 92.14%, a **1.33 pp drop that misses the 1.0 pp
budget** (95% paired bootstrap CI 1.03–1.64 pp). On the Windows 11 laptop (Intel Core i7-14650HX,
same protocol and single thread), median latency fell from 902 to 295 µs (67.4%) and p95 fell 6.0%.

The threshold was selected on validation and committed before the recorded test evaluation
(lock: commit `b5211bb`; test results: commit `505f1de`). It was not changed afterward.

**Quick start** (Python 3.10+; full steps under [Reproduce](#reproduce-windows-powershell-or-linux-shell)):

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install "numpy>=1.26" "pytest>=8" "gradio>=4.40"
python -m early_exit.data      # download + MD5-verify Fashion-MNIST
python -m pytest -q            # tests
python demo/app.py             # local demo at http://127.0.0.1:7860
```

> **Hardware note.** Latency was measured on two machines and is reported separately: a 2-vCPU cloud
> Linux container (Intel Xeon @ 2.30 GHz) and the owner's Windows 11 laptop (Intel Core i7-14650HX).
> Both use the same checkpoint, locked threshold, inputs and timing protocol. The numbers describe those
> machines only.

## Results

### Accuracy (official Fashion-MNIST test set, n = 10,000, locked threshold 0.6720691)

| | Validation (threshold selection) | Test (locked) |
|---|---|---|
| Full-depth accuracy | 94.10% | 93.47% |
| Early-exit system accuracy | 93.10% | 92.14% |
| Difference (full − early exit) | 1.00 pp | **1.33 pp** (95% paired bootstrap CI 1.03–1.64) |
| Early-exit rate | 83.09% | 82.70% |
| Within 1.0 pp budget? | yes (at the edge) | **no** |

On the test set, 8,270 images exited early:

- 54 were **helped** by exiting (the exit head was right and full depth was wrong).
- 187 were **harmed** by exiting (the exit head was wrong and full depth was right).
- 229 were wrong under both paths.

Net: 187 − 54 = 133 more errors, or 1.33 pp. Batched and batch-1 routing decisions agreed on all
10,000 images (0 mismatches).

### Latency: cloud container (batch size 1, CPU, 1 thread)

| | Samples | Median | p95 |
|---|---|---|---|
| Full-depth baseline | 30,000 | 1,037 µs | 1,301 µs |
| Early-exit system | 30,000 | 329 µs (**−68.3%**) | 1,145 µs (−12.0%) |
| ↳ calls that exited early | 24,810 | 307 µs | 442 µs |
| ↳ calls that went to full depth | 5,190 | 1,096 µs | 1,403 µs |

Across all 30,000 pairs, the median paired difference (baseline − early exit, same image and round)
was 722 µs.

Calls that did not exit pay for the exit head as well as the full network. Compared with the
baseline call on the same image and round, those 5,190 calls had a median overhead of
**48.9 µs**, or **4.64%** median per pair.

Median latency fell 68.3%, while p95 latency fell 12.0%. Of the 1,500 slowest routed calls, 1,471 (98.1%) continued to full depth and 29 exited early.

Source files: `results/test_metrics.json`, `results/threshold.json`,
`results/latency_cloud-linux-xeon-2vcpu.json` (raw per-call timings in `..._raw.csv.gz`).

### Latency: Windows 11 laptop (batch size 1, CPU, 1 thread)

Intel Core i7-14650HX (16 cores, 24 logical processors), 15.7 GB RAM, Windows 11 Home 10.0.26100,
Balanced power plan on AC power; Python 3.14.3, torch 2.15.0+cpu. Run natively in PowerShell from a
clone of commit `ef7b2f2`, with the same checkpoint, locked threshold, inputs and timing protocol as
the cloud run.

| | Samples | Median | p95 |
|---|---|---|---|
| Full-depth baseline | 30,000 | 902 µs | 1,037 µs |
| Early-exit system | 30,000 | 295 µs (**−67.4%**) | 975 µs (−6.0%) |
| ↳ calls that exited early | 24,810 | 290 µs | 334 µs |
| ↳ calls that went to full depth | 5,190 | 946 µs | 1,088 µs |

Across all 30,000 pairs, the median paired difference (baseline − early exit, same image and round)
was 606 µs. Calls that did not exit had a median overhead of 38.4 µs, or 4.21% median per pair,
compared with the baseline call on the same image and round. Of the 1,500 slowest routed calls,
1,496 continued to full depth and 4 exited early.

Every routed call took the same path (early or full) as in the cloud run, so the laptop's 82.7%
exit rate covers the same images. Differences from the cloud run: a different OS, CPU and Python
version (3.14.3 vs 3.13.18), and Windows' timer, which reports in 100 ns steps.

Source files: `results/latency_windows-laptop.json` (raw per-call timings in `..._raw.csv.gz`).
`python scripts/verify_latency.py windows-laptop` recomputes the summary from the raw timings
(22/22 checks pass).

### Why the test result missed

The frozen rule picks the threshold that maximizes exits while staying within 1.0 pp **on
validation**, so it lands exactly on the budget edge (1.00 pp). Any validation-to-test shift then
pushes the result over. `PROTOCOL.md` named this risk before testing. The full-depth accuracy also
fell 0.63 pp from validation to test, so the split matters.

*Post-hoc only, not a result:* on the test set, thresholds of 0.75 / 0.80 / 0.85 would have given
0.77 / 0.62 / 0.36 pp drops at 76.5% / 72.1% / 66.5% exit rates. Any principled fix (for example, a
validation safety margin, or temperature-scaling the exit head) needs a new frozen protocol and a fresh
evaluation. These numbers cannot be used to pick it.

## Design

```
input 1×28×28 → stem (2 conv) ─┬─ exit_head (pool 4×4 → linear)          ← early path
                               └─ deep (4 conv, 85.3% of MACs) → final_head  ← full path
```

- **One network, one training run** (seed 20261207, joint loss CE(final) + CE(exit), 8 epochs, CPU).
- **Baseline** = the same frozen weights run `stem → deep → final_head`; it never calls `exit_head`.
- **Routing**: exit iff max-softmax confidence of `exit_head` ≥ threshold. A threshold of `inf` is the
  always-full-depth fallback.
- **Threshold rule**: the most validation exits with `100 × (acc_full − acc_routed) ≤ 1.0`; tied
  confidences exit together; if nothing qualifies, `inf`.

Key code:

- `early_exit/routing.py`: `predict_full` (lines 40–44) and `predict_routed` (lines 47–57; the exit decision is line 54)
- `early_exit/threshold.py`: `select_threshold` (lines 25–67; tie groups line 40, budget check line 43, selection and fallback lines 50–54)
- `early_exit/benchmark.py`: the timing protocol

The full frozen protocol is in [`PROTOCOL.md`](PROTOCOL.md).

## Reproduce (Windows PowerShell or Linux shell)

Requires Python 3.10 or newer.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install "numpy>=1.26" "pytest>=8" "gradio>=4.40"

python -m early_exit.data                       # download + MD5-verify Fashion-MNIST (~30 MB)
python -m pytest -q                             # all tests
python scripts/routing_smoke.py --checkpoint checkpoints/model.pt   # one image through each path

# Benchmark on THIS machine with the committed weights and locked threshold (~1–2 min).
# Writes results/latency_<tag>.json and results/latency_<tag>_raw.csv.gz; pick a new tag per machine.
python -m early_exit.benchmark --tag my-machine  # use a tag not already in results/ (it overwrites)
python scripts/verify_latency.py my-machine     # recompute the summary from the raw timings

python demo/app.py                              # http://127.0.0.1:7860
```

For a cleaner laptop measurement: plug in, set Windows power mode to *Best performance*, and close
heavy apps.

To re-check the locked test metrics, run `python -m early_exit.evaluate` (~30 s). It **rewrites**
`results/test_metrics.json` and `results/test_predictions.csv`; afterward, `git diff --stat results`
shows no change if the result reproduced exactly. Restore the originals with
`git checkout -- results` if it differs.

To retrain from scratch: `python -m early_exit.train` and then `python -m early_exit.select_threshold`.
A retrain creates a new checkpoint, so it needs a new lock and new evaluation; the committed
results then no longer apply. CUDA training (`--device cuda`) is not bit-deterministic.

## Demo

`python demo/app.py` opens a local page where you can:

- move the threshold (the locked value is labeled **LOCKED BENCHMARK SETTING**; any other value is labeled **EXPLORATORY**)
- choose a test image and see its true label, the exit-head prediction and confidence, the path taken, and the early-exit and full-depth predictions
- jump to preset examples, including the most confidently wrong early exit: test image #2914, a sneaker called "Ankle boot" at 0.9991 confidence (full depth also got it wrong)

The shown image's predictions are computed live by the routing code. Test-set summary numbers
at non-locked thresholds are post-hoc.

![demo](docs/demo_locked_threshold.png)

## Verification status

| Check | Where it ran | Status |
|---|---|---|
| Unit + artifact tests (`pytest`) | cloud Linux container | 38 passed |
| Cloud latency summary recomputed from raw timings (`scripts/verify_latency.py`) | cloud Linux container | 22/22 checks passed |
| Fresh checkout with Windows-style line endings (`core.autocrlf=true`) | cloud Linux container (simulated) | 38 passed; locked-file hash check holds |
| Routing red-green check (injected deep-block call) | cloud Linux container | 2 tests failed as expected, passed after revert |
| Routing smoke run, untrained and trained weights | cloud Linux container | early exit: 0 deep calls; forced full depth = baseline logits |
| Test evaluation, latency benchmark | cloud Linux container | done; see results |
| Demo in a headless browser | cloud Linux container | rendered, 0 console errors |
| GitHub Actions (`.github/workflows/ci.yml`: data download, smoke run, tests) | hosted Ubuntu and Windows runners | see the CI badge and [Actions](https://github.com/RyanJBush/Confidence-Based-Early-Exit-for-Image-Classification/actions); a run applies only to its own commit. A passing Windows job shows compatibility with that hosted runner, not laptop performance. |
| Tests (`pytest`) and routing smoke run | Windows 11 laptop, native PowerShell | 38 passed; early exit: 0 deep calls; forced full depth = baseline logits |
| Latency benchmark + `verify_latency.py windows-laptop` | Windows 11 laptop, native PowerShell | 22/22 checks passed; protected files unchanged |
| Demo (`python demo/app.py`, run after the benchmark) | Windows 11 laptop, viewed in a browser on the laptop | served on 127.0.0.1:7860 only; locked label on #2914 (early exit, 0.9991); threshold 0.9 shows the exploratory label; Reset restores the locked threshold; #7863 (confidence 0.2568) goes to full depth; 0 console errors |

## Limitations

- One seed and one training run; the confidence interval covers test-set sampling only, not training variance.
- Max-softmax confidence is uncalibrated; calibration was out of scope.
- Re-running the threshold selection is not bit-identical across platforms. With the committed
  checkpoint, Linux CPU runs (build container, hosted Ubuntu CI) reproduce the locked threshold exactly.
  The hosted Windows CI runner selected 0.6718655, one candidate below the locked 0.6720691, because
  floating-point rounding differs slightly and the rule picks the exact edge of the budget. Every reported
  number uses the locked 0.6720691. On the test set, the nearest exit confidence is 1.0 × 10⁻⁴ from it.
- The baseline is the jointly trained network's full path. A network trained without the auxiliary head may be more accurate.
- The normalization constants come from the full official training set (including the validation images); these are standard published values.

## License and data

- Project code and documentation: MIT, see [`LICENSE`](LICENSE).
- Fashion-MNIST © 2017 Zalando SE, MIT License. The dataset files are downloaded by
  `python -m early_exit.data`, not committed. The checkpoint, saved per-image predictions and demo
  screenshot are derived from it; see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
