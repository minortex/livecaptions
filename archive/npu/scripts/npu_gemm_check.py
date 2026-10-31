"""Paraformer encoder GEMM shapes on the NPU.

Real streaming window is M=18 (padded to 64), K=512/560/2048, N=512/1536/2048.
Phase 0 of SenseVoice found K=560 must be padded to 576.

Run inside the npu-whisper container:
  PYTHONPATH=/work/IRON:/usr/lib/python3/dist-packages \
  PEANO_INSTALL_DIR=.../llvm-aie ironenv/bin/python npu_gemm_check.py
"""
import sys

import aie.utils as aie_utils

from iron.common.declare.precision import Precision
from iron.common.testing import run_test, vectors
from iron.operators.gemm import GEMM

CASES = [
    dict(M=64, K=512, N=1536, precision=Precision.HIGH),   # qkv, layers 1..49
    dict(M=64, K=560, N=1536, precision=Precision.HIGH),   # qkv, layer 0
    dict(M=64, K=576, N=1536, precision=Precision.HIGH),   # qkv, layer 0 padded
    dict(M=64, K=512, N=2048, precision=Precision.HIGH),   # ff1
    dict(M=64, K=2048, N=512, precision=Precision.HIGH),   # ff2
]

dev = aie_utils.get_current_device()
print("device:", dev)
failed = 0
for kw in CASES:
    try:
        op = GEMM(**kw).resolved(dev)
        errors = run_test(op, vectors(op), tolerance=op.tolerance())
        print(kw, "->", errors)
    except Exception as e:  # noqa: BLE001
        failed += 1
        print(kw, "-> FAILED:", type(e).__name__, str(e)[:400])
print("failed:", failed, "/", len(CASES))
sys.exit(1 if failed else 0)
