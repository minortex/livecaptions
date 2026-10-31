"""Paraformer encoder attention + FSMN shapes on the NPU.

MHA: 4 heads x 128, window of 18 frames (seq_pad 64), non-causal, heads interleaved
     as the qkv GEMM writes them.
FSMN: depthwise Conv1d, 11 taps, 512 channels -- reuses sensevoice-xdna's
      DepthwiseConv1d11 (needs patch_mlir_aie.py applied first).

Run inside the npu-whisper container after patching mlir-aie.
"""
import os
import sys

import aie.utils as aie_utils

from iron.common.testing import run_test, vectors
from iron.operators.mha import MHA

sys.path.insert(0, os.environ.get("IRON_ROOT", "/work"))
from dwconv11 import DepthwiseConv1d11  # noqa: E402

dev = aie_utils.get_current_device()
print("device:", dev)
failed = 0

mha_cases = [
    # Full 64-row allocation: standalone kernels bake the bounds at compile time,
    # so only a fully valid window can be judged by run_test.
    dict(num_heads=4, d=128, seq_len=64, kv_len=64, causal=False, heads_interleaved=True),
]
for kw in mha_cases:
    try:
        op = MHA(**kw).resolved(dev)
        errors = run_test(op, vectors(op), tolerance=op.tolerance())
        print("MHA", kw, "->", errors)
    except Exception as e:  # noqa: BLE001
        failed += 1
        print("MHA", kw, "-> FAILED:", type(e).__name__, str(e)[:400])

for kw in (dict(rows=64, channels=512, num_aie_columns=1), dict(rows=64, channels=512, num_aie_columns=4)):
    try:
        op = DepthwiseConv1d11(**kw).resolved(dev)
        errors = run_test(op, vectors(op, centered=(op.x, op.weight)), tolerance=op.tolerance())
        print("FSMN", kw, "->", errors)
    except Exception as e:  # noqa: BLE001
        failed += 1
        print("FSMN", kw, "-> FAILED:", type(e).__name__, str(e)[:400])

print("failed:", failed)
sys.exit(1 if failed else 0)
