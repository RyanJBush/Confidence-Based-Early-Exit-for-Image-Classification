"""The committed cloud latency summary must match its committed raw timings."""

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
TAG = "cloud-linux-xeon-2vcpu"


@pytest.mark.skipif(not (ROOT / "results" / f"latency_{TAG}_raw.csv.gz").exists(), reason="no cloud evidence")
def test_cloud_latency_summary_matches_raw_timings():
    spec = importlib.util.spec_from_file_location("verify_latency", ROOT / "scripts" / "verify_latency.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.main(TAG) == 0
