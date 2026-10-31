"""Where does IRON's MHA read Q/K/V rows when seq_len < kv_len?

seq_len=18 -> seq_pad=64, kv_len=64 (the smallest legal cache). Frames are put
in rows 0..17 (A) and again in rows 46..63 (B); the output tells which region
the kernel used, for queries and for keys.

  ./archive/npu/run_npu.sh archive/npu/scripts/npu_mha_layout.py
"""
import numpy as np
import aie.utils as aie_utils
import ml_dtypes

from iron.operators.mha import MHA

SEQ, KV, H, D = 18, 64, 4, 128
dev = aie_utils.get_current_device()
rng = np.random.default_rng(1)
bf = ml_dtypes.bfloat16


def att(q, k, v):
    sc = (q * (1 / np.sqrt(D))) @ k.transpose(1, 0, 2) if q.ndim == 2 else None
    q = q.transpose(1, 0, 2); k = k.transpose(1, 0, 2); v = v.transpose(1, 0, 2)
    sc = (q * (1 / np.sqrt(D))) @ k.transpose(0, 2, 1)
    e = np.exp(sc - sc.max(-1, keepdims=True))
    return ((e / e.sum(-1, keepdims=True)) @ v).transpose(1, 0, 2)


def draw(name):
    return rng.standard_normal((SEQ, H, D)).astype(np.float32).astype(bf)


A, B = draw("q"), draw("b")
Q = np.zeros((KV, H, D), bf); Q[:SEQ] = A; Q[KV - SEQ:] = B
K = np.zeros((KV, H, D), bf); K[:SEQ] = A; K[KV - SEQ:] = B
V = np.zeros((KV, H, D), bf); V[:SEQ] = A; V[KV - SEQ:] = B

op = MHA(num_heads=H, d=D, seq_len=SEQ, kv_len=KV, causal=False,
         heads_interleaved=True, kv_interleaved=True).resolved(dev)
op.compile()
tc = aie_utils.DEFAULT_TENSOR_CLASS
q, k, v = tc(Q), tc(K), tc(V)
o = tc((KV, H, D), dtype=bf)
op(q, k, v, o)
got = o.numpy().astype(np.float32)

for name, ref in (("A(first 18)", att(A, A, A)), ("B(last 18)", att(B, B, B))):
    g = got[:SEQ]
    cos = float((g.ravel() @ ref.ravel()) / (np.linalg.norm(g) * np.linalg.norm(ref)))
    print(f"out[0:18] vs {name}: cos={cos:.5f}")
for name, ref in (("A", att(A, A, A)),):
    g = got[KV - SEQ:]
    cos = float((g.ravel() @ ref.ravel()) / (np.linalg.norm(g) * np.linalg.norm(ref)))
    print(f"out[46:64] vs {name}: cos={cos:.5f}")
print("out absmean per region:",
      float(np.abs(got[:SEQ]).mean()), float(np.abs(got[18:46]).mean()), float(np.abs(got[46:]).mean()))
