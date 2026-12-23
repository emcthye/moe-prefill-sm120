"""pytest form of the correctness gate (FlashInfer's tests/ convention: skip by architecture).
Runs bench/check_prefill.py --quick on the final kernel, its in-server variant and K14c (must pass) and on a control
(must fail). Needs an sm_120 GPU and data/traces (data/fetch_traces.sh)."""
import subprocess
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sm120 = torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 0)
pytestmark = pytest.mark.skipif(not sm120, reason="needs an sm_120 GPU")


def gate(target):
    return subprocess.run([sys.executable, "bench/check_prefill.py", target, "--quick", "--skip-reported"],
                          cwd=ROOT, capture_output=True, text=True)


@pytest.mark.parametrize("kernel", ["K14a_prefill_skip_padding_rows.py", "K14a_prefill_given_layout.py",
                                    "K14c_prefill_skip_padding_rows.py", "K14c_prefill_given_layout.py"])
def test_kernel_passes(kernel):
    r = gate(f"kernels/cute_dsl/{kernel}")
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]


def test_control_fails():
    assert gate("impl:ctl_swap_gate_up").returncode != 0
