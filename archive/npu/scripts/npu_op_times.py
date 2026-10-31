"""Per-operator latency at the Paraformer layer shapes, measured on NPU1.

  ./archive/npu/run_npu.sh archive/npu/scripts/npu_op_times.py
"""
import time

import numpy as np
import aie.utils as aie_utils

from iron.common import Precision
from iron.common.testing import vectors
from iron.operators.gemm import GEMM
from iron.operators.layer_norm import LayerNorm
from iron.operators.mha import MHA
from iron.operators.elementwise_add import ElementwiseAdd

import sys
sys.path.insert(0, "/work")
from dwconv11 import DepthwiseConv1d11

dev = aie_utils.get_current_device()
print("device:", dev)

CASES = [
    ("LN 64x512", LayerNorm, dict(rows=64, tile_size=512, weighted=True)),
    ("add 64x512", ElementwiseAdd, dict(rows=64, tile_size=512)),
    ("GEMM 64x512x1536", GEMM, dict(M=64, K=512, N=1536, precision=Precision.HIGHEST)),
    ("GEMM 64x512x512", GEMM, dict(M=64, K=512, N=512, precision=Precision.HIGHEST)),
    ("GEMM 64x2048x512", GEMM, dict(M=64, K=2048, N=512, precision=Precision.HIGHEST)),
    ("GEMM 64x512x2048", GEMM, dict(M=64, K=512, N=2048, precision=Precision.HIGHEST)),
    ("MHA 4x128 seq18", MHA, dict(num_heads=4, d=128, seq_len=18, kv_len=64,
                                  heads_interleaved=True, kv_interleaved=True,
                                  num_pipelines=1, causal=False)),
    ("dwconv11 74x512", DepthwiseConv1d11, dict(rows=74, channels=512, num_aie_columns=2)),
]


def bench(name, cls, kw, iters=30):
    op = cls(**kw).resolved(dev)
    t0 = time.perf_counter()
    op.compile()
    compile_s = time.perf_counter() - t0
    v = vectors(op)
    tc = aie_utils.DEFAULT_TENSOR_CLASS
    args = []
    for b in op.buffers:
        args.append(tc(v.inputs[b.name]) if b.fills else tc(b.host_shape, dtype=b.host_dtype))
    op(*args)
    ts = []
    for _ in range(iters):
        t = time.perf_counter()
        op(*args)
        ts.append((time.perf_counter() - t) * 1000)
    ts.sort()
    print(f"{name:<22} {ts[len(ts)//2]:6.3f} ms  (compile {compile_s:5.1f}s)", flush=True)


for name, cls, kw in CASES:
    try:
        bench(name, cls, kw)
    except Exception as e:  # noqa: BLE001
        print(f"{name:<22} FAILED {type(e).__name__}: {str(e)[:160]}", flush=True)
