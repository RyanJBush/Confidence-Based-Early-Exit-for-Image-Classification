# Frozen Experimental Protocol

Frozen before training and before any test-set evaluation. `results/threshold.json` stores this
file's SHA-256, and `early_exit/evaluate.py` and `early_exit/benchmark.py` refuse to run if the file
has changed since then. Numeric constants live in `early_exit/config.py`, also frozen.

## Question

Can a small image classifier exit early on confident predictions, reduce measured batch-size-one
CPU inference latency, and keep held-out (official test) accuracy within 1.0 percentage point of
full-depth inference by the same network?

## Design (one-factor, paired)

| Item | Choice |
|---|---|
| Factor | Inference mode: **full-depth baseline** vs. **early-exit routed** at the locked threshold |
| Units | Official Fashion-MNIST test images (n = 10,000); every image is run in both modes (paired) |
| Responses | (1) top-1 accuracy, (2) batch-1 CPU latency per call |
| Blocking | Latency: image × round blocks; both modes run back to back on the same image |
| Order control | Mode order alternates by (image index + round) parity, so neither mode is always first |
| Replication | 3 timed rounds over all 10,000 images → 30,000 timed calls per mode |

## Data

- Source: official IDX files from `github.com/zalandoresearch/fashion-mnist`, verified against the published MD5s.
- Split: the official 60,000 training images → 50,000 train / 10,000 validation, stratified, 1,000 per class,
  drawn with `numpy.random.default_rng(20261207)`. The official 10,000 test images are used only by
  `evaluate.py` and `benchmark.py`, after the threshold is locked.
- Normalization: fixed constants mean 0.2860, std 0.3530 (the official training set's pixel statistics).
  No augmentation.

## Model and training

- One CNN: `stem` (2 conv, 28×28) → auxiliary `exit_head` (avg-pool 4×4 → linear); `stem` → `deep`
  (4 conv) → `final_head` (linear). `deep` holds 85.3% of multiply-accumulates.
- **One** training run, seed 20261207, joint loss `CE(final) + 1.0 × CE(exit)`, AdamW (lr 1e-3, wd 1e-4),
  cosine schedule, batch 128, 8 epochs. Final-epoch weights are kept; no early stopping, no re-runs.
- The full-depth baseline is the same frozen weights run as `stem → deep → final_head`, skipping `exit_head`.
  It is not a separately trained model.

## Threshold rule

- Confidence = max softmax probability of `exit_head`. Rule: exit iff `confidence >= threshold`.
- Candidates: every distinct validation confidence, plus `+inf` (always-full-depth fallback).
- Choose the candidate with the **most validation early exits** such that
  `100 × (val_acc_full − val_acc_routed) ≤ 1.0`. Tied confidences exit together.
  If no finite candidate qualifies, the threshold is `+inf`.
- The selected threshold is written to `results/threshold.json` and **not changed after test evaluation,
  even if the test result misses the budget.**

## Test evaluation

- Every test image runs through `predict_routed` and `predict_full` at batch size 1.
- Report: accuracy of both paths, difference in pp, early-exit rate, helped count (exit correct, full wrong),
  harmed count (exit wrong, full correct), and a 95% paired bootstrap CI for the difference
  (2,000 resamples, seed 0).
- Accuracy criterion met iff the test point estimate `full − routed ≤ 1.0 pp`.
- Expected risk, stated before testing: the rule picks the threshold at the edge of the budget on validation,
  so the test drop can land slightly above 1.0 pp by chance.

## Timing protocol

- CPU only, batch size 1, `torch.set_num_threads(1)` and `torch.set_num_interop_threads(1)` set before any work.
- Inputs: all 10,000 test images, converted to tensors before timing starts.
- Warm-up: 300 untimed calls per mode, alternating.
- Timed section: a single `predict_full` / `predict_routed` call (forward, routing decision, argmax),
  measured with `time.perf_counter_ns`. Data loading, file I/O, logging and UI stay outside it.
  Python garbage collection is disabled during timed passes.
- Report: median and p95 per mode, sample count, the median of paired per-image differences, the routed
  latency split by path taken, and hardware/software details.
- Latency criterion met iff the routed median is lower than the baseline median **and** the median paired
  difference (baseline − routed) is positive. A slowdown is reported as a slowdown.
- Target hardware for the headline claim: the owner's Windows 11 laptop. Results from other machines
  (e.g., the cloud build container) are reported separately and labeled with their hardware.

## Out of scope

Multiple seeds, calibration methods (e.g., temperature scaling), more than one exit, GPU latency,
batched serving, quantization.
