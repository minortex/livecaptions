"""One SANM encoder layer on the NPU, compared with the numpy reference.

The real streaming window is 18 frames; IRON allocates 64 rows, so rows 18..63
are padding. Keys and V are zeroed past row 18 by a constant mask, and MHA gets
the run-time extents valid=18 / kv_valid=18.

  ./archive/npu/run_npu.sh archive/npu/scripts/graph_layer.py       # layer 1
  ./archive/npu/run_npu.sh archive/npu/scripts/graph_layer.py 25
"""
import sys
import time

import numpy as np
from ml_dtypes import bfloat16

sys.path.insert(0, "/work")
import iron
from iron import functional as F
from iron.common import Precision
from iron.operators.copy import Copy
from iron.operators.mha import MHA
from iron.operators.relu import ReLU

from dwconv11 import DepthwiseConv1d11

import np_ref

ROWS, REAL = 64, 18
MULT = 10
W = np.load("/p/archive/npu/models/paraformer_weights.npz")


def bf(a):
    return np.ascontiguousarray(np.asarray(a, np.float32).astype(bfloat16))


class Layer(iron.Graph):
    def __init__(self, i):
        p = f"enc.{i}."
        self.g1, self.b1 = iron.weight(bf(W[p + "norm1.weight"])), iron.weight(bf(W[p + "norm1.bias"]))
        self.g2, self.b2 = iron.weight(bf(W[p + "norm2.weight"])), iron.weight(bf(W[p + "norm2.bias"]))
        # ONNX MatMul weights are (in, out); F.linear wants (out, in).
        self.wq = iron.weight(bf(W[p + "linear_q_k_v.w"][:, :512].T))
        self.wk = iron.weight(bf(W[p + "linear_q_k_v.w"][:, 512:1024].T))
        self.wv = iron.weight(bf(W[p + "linear_q_k_v.w"][:, 1024:].T))
        self.bq = iron.weight(bf(W[p + "self_attn.linear_q_k_v.bias"][:512]))
        self.bk = iron.weight(bf(W[p + "self_attn.linear_q_k_v.bias"][512:1024]))
        self.bv = iron.weight(bf(W[p + "self_attn.linear_q_k_v.bias"][1024:]))
        self.wo = iron.weight(bf(W[p + "linear_out.w"].T))
        self.bo = iron.weight(bf(W[p + "self_attn.linear_out.bias"]))
        self.w1 = iron.weight(bf(W[p + "w_1.w"].T))
        self.bw1 = iron.weight(bf(W[p + "feed_forward.w_1.bias"]))
        self.w2 = iron.weight(bf(W[p + "w_2.w"].T))
        self.bw2 = iron.weight(bf(W[p + "feed_forward.w_2.bias"]))
        # (11, 512) taps x channels for the depthwise kernel.
        self.fsmn = iron.weight(bf(W[p + "fsmn.w"][:, 0, :].T))
        self.conv = DepthwiseConv1d11(rows=ROWS + MULT, channels=512, num_aie_columns=2)
        self.pad = iron.state((ROWS + MULT, 512), bfloat16, name="pad")
        self.vbuf = iron.state((ROWS, 512), bfloat16, name="vbuf")
        m = np.zeros((ROWS, 512), np.float32)
        m[:REAL] = 1
        self.mask = iron.weight(bf(m))

    def body(self, x):
        n1 = F.layer_norm(x, 512, self.g1, self.b1, eps=1e-12)
        q = F.linear(n1, self.wq, self.bq, precision=Precision.HIGHEST)
        k = F.linear(n1, self.wk, self.bk, precision=Precision.HIGHEST) * self.mask
        v = F.linear(n1, self.wv, self.bv, precision=Precision.HIGHEST) * self.mask
        Copy.step(v, self.pad[5:5 + ROWS])
        conv = self.conv.step(self.pad, self.fsmn)
        Copy.step(conv[10:10 + ROWS], self.vbuf)
        fused = v + self.vbuf
        ctx = MHA.step(q.reshape(ROWS, 4, 128), k.reshape(ROWS, 4, 128), v.reshape(ROWS, 4, 128),
                       num_heads=4, d=128, seq_len=REAL, kv_len=ROWS,
                       heads_interleaved=True, kv_interleaved=True,
                       num_pipelines=1, scale=1.0 / np.sqrt(128), causal=False)
        out = F.linear(ctx.reshape(ROWS, 512), self.wo, self.bo, precision=Precision.HIGHEST)
        res = x + out + fused
        n2 = F.layer_norm(res, 512, self.g2, self.b2, eps=1e-12)
        f1 = ReLU.step(F.linear(n2, self.w1, self.bw1, precision=Precision.HIGHEST))
        f2 = F.linear(f1, self.w2, self.bw2, precision=Precision.HIGHEST)
        return res + f2


def main(i):
    rng = np.random.default_rng(0)
    # Real rows from the reference encoder run on the golden window.
    d = np.load("/p/data/ref0.npz")
    x = d["window"].astype(np.float32)
    for j in range(i):
        x = np_ref.layer(x, j)
    expect = np_ref.layer(x, i)

    xp = np.zeros((ROWS, 512), np.float32)
    xp[:REAL] = x

    t0 = time.perf_counter()
    g = Layer(i)
    y = np.asarray(g(bf(xp)), np.float32).reshape(ROWS, -1)
    print(f"layer {i}: compile+first call {time.perf_counter() - t0:.1f} s", flush=True)
    for _ in range(3):
        t = time.perf_counter()
        y = np.asarray(g(bf(xp)), np.float32).reshape(ROWS, -1)
        print(f"  call {1000 * (time.perf_counter() - t):.1f} ms", flush=True)

    a, b = np.ravel(y[:REAL]), np.ravel(expect)
    cos = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
    print(f"real rows: cos={cos:.6f} max_abs={np.abs(a - b).max():.5f} "
          f"ref_rms={np.sqrt((b ** 2).mean()):.4f}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 1)
