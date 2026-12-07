"""Frozen experimental protocol. See PROTOCOL.md. Do not edit after the freeze commit."""

SEED = 20261207

# Data split (official Fashion-MNIST train split -> train / validation; official test untouched)
VAL_SIZE = 10_000  # stratified, 1,000 per class, drawn with SEED
NORM_MEAN = 0.2860
NORM_STD = 0.3530

# Training (one network, joint loss = CE(final) + EXIT_LOSS_WEIGHT * CE(exit))
EPOCHS = 8
BATCH_SIZE = 128
LR = 1e-3
WEIGHT_DECAY = 1e-4
EXIT_LOSS_WEIGHT = 1.0

# Threshold rule
ACCURACY_BUDGET_PP = 1.0  # max allowed (full-depth acc - routed acc) on validation, in percentage points

# Timing protocol (batch size 1, CPU)
BENCH_THREADS = 1  # torch.set_num_threads and set_num_interop_threads
BENCH_WARMUP = 300  # untimed calls per mode before measurement
BENCH_ROUNDS = 3  # passes over the benchmark inputs
BENCH_N_IMAGES = 10_000  # all official test images, in index order
