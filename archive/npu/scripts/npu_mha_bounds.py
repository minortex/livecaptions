"""MHA at the real window: 18 valid rows inside IRON's 64-row allocation.

run_test() calls op(*args) with default (full) extents, so it cannot check the
bounded case. Here the bounds go in as call kwargs and the reference reads the
same extents.

  ./archive/npu/run_npu.sh archive/npu/scripts/npu_mha_bounds.py
"""
import os
import sys

import numpy as np
import aie.utils as aie_utils
import ml_dtypes

from iron.operators.mha import MHA

dev = aie_utils.get_current_device()
print("device:", dev)

SEQ, KV, HEADS, D = 18, 64, 4, 128
rng = np.random.default_rng(0)
dtype = ml_dtypes.bfloat16


def rand(*shape):
    return (rng.standard_normal(shape).astype(np.float32) * 1.0).astype(dtype)


# heads_interleaved: (seq_pad, heads, d); rows past SEQ are padding, left zero.
Q = np.zeros((KV, HEADS, D), dtype)
K = np.zeros((KV, HEADS, D), dtype)
V = np.zeros((KV, HEADS, D), dtype)
Q[:SEQ] = rand(SEQ, HEADS, D)
K[:SEQ] = rand(SEQ, HEADS, D)
V[:SEQ] = rand(SEQ, HEADS, D)

op = MHA(num_heads=HEADS, d=D, seq_len=SEQ, kv_len=KV, causal=False, heads_interleaved=True).resolved(dev)
op.compile()

tc = aie_utils.DEFAULT_TENSOR_CLASS
q, k, v = tc(Q), tc(K), tc(V)
o = tc((KV, HEADS, D), dtype=dtype)
op(q, k, v, o, valid=SEQ, kv_valid=SEQ)
got = o.numpy()

ref = op._at_extents(valid=SEQ, kv_valid=SEQ).reference(Q, K, V)
diff = np.abs(got[:SEQ].astype(np.float32) - ref[:SEQ].astype(np.float32))
print(f"valid rows: max_abs_err={diff.max():.4f} mean={diff.mean():.5f}")
print(f"padding rows max |out| = {np.abs(got[SEQ:].astype(np.float32)).max():.4f}")
