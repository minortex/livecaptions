"""All 49 uniform SANM layers in one IRON graph.

Layer 0 is left to the host: its input is 560 wide and GEMM wants a multiple of
64 (pad to 576). Layers 1..49 are 512 wide and share every kernel shape.

  ./archive/npu/run_npu.sh archive/npu/scripts/graph_encoder.py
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

ROWS, REAL, MULT = 64, 18, 10
N0, N1 = 1, 50
W = np.load("/p/archive/npu/models/paraformer_weights.npz")


def bf(a):
    return np.ascontiguousarray(np.asarray(a, np.float32).astype(bfloat16))


MASK = np.zeros((ROWS, 512), np.float32)
MASK[:REAL] = 1


class Encoder(iron.Graph):
    def __init__(self, real=REAL, rows=ROWS):
        self.real, self.rows = real, rows
        self.w = {}
        for i in range(N0, N1):
            p = f"enc.{i}."
            qkv = W[p + "linear_q_k_v.w"]
            bqkv = W[p + "self_attn.linear_q_k_v.bias"]
            put = self._put
            # LayerNorm affine folded into the following GEMM:
            #   (n*g + b) @ W + c  ==  n @ (g*W) + (b @ W + c)
            # so the norm runs as one dispatch with no weight and no bias add.
            g1, b1 = W[p + "norm1.weight"], W[p + "norm1.bias"]
            g2, b2 = W[p + "norm2.weight"], W[p + "norm2.bias"]
            w1o = W[p + "w_1.w"]
            put(i, "wq", (qkv[:, :512] * g1[:, None]).T)
            put(i, "wk", (qkv[:, 512:1024] * g1[:, None]).T)
            put(i, "wv", (qkv[:, 1024:] * g1[:, None]).T)
            put(i, "bq", bqkv[:512] + b1 @ qkv[:, :512])
            put(i, "bk", bqkv[512:1024] + b1 @ qkv[:, 512:1024])
            put(i, "bv", bqkv[1024:] + b1 @ qkv[:, 1024:])
            put(i, "wo", W[p + "linear_out.w"].T)
            put(i, "bo", W[p + "self_attn.linear_out.bias"])
            put(i, "w1", (w1o * g2[:, None]).T)
            put(i, "bw1", W[p + "feed_forward.w_1.bias"] + b2 @ w1o)
            put(i, "w2", W[p + "w_2.w"].T)
            put(i, "bw2", W[p + "feed_forward.w_2.bias"])
            put(i, "fsmn", W[p + "fsmn.w"][:, 0, :].T)
        self.conv = DepthwiseConv1d11(rows=rows + MULT, channels=512, num_aie_columns=2)
        self.pad = iron.state((rows + MULT, 512), bfloat16, name="pad")
        self.vbuf = iron.state((rows, 512), bfloat16, name="vbuf")
        m = np.zeros((rows, 512), np.float32)
        m[:real] = 1
        self.mask = iron.weight(bf(m))

    def _put(self, i, name, arr):
        self.w[f"{i}.{name}"] = iron.weight(bf(arr))

    def body(self, x):
        for i in range(N0, N1):
            w = {k.split(".", 1)[1]: v for k, v in self.w.items() if k.startswith(f"{i}.")}
            n1 = F.layer_norm(x, 512, eps=1e-12)
            q = F.linear(n1, w["wq"], w["bq"], precision=Precision.HIGHEST)
            k = F.linear(n1, w["wk"], w["bk"], precision=Precision.HIGHEST)
            v = F.linear(n1, w["wv"], w["bv"], precision=Precision.HIGHEST) * self.mask
            Copy.step(v, self.pad[5:5 + self.rows])
            conv = self.conv.step(self.pad, w["fsmn"])
            Copy.step(conv[10:10 + self.rows], self.vbuf)
            fused = v + self.vbuf
            ctx = MHA.step(q.reshape(self.rows, 4, 128), k.reshape(self.rows, 4, 128),
                           v.reshape(self.rows, 4, 128),
                           num_heads=4, d=128, seq_len=self.real, kv_len=self.rows,
                           heads_interleaved=True, kv_interleaved=True,
                           num_pipelines=1, scale=1.0 / np.sqrt(128), causal=False)
            out = F.linear(ctx.reshape(self.rows, 512), w["wo"], w["bo"], precision=Precision.HIGHEST)
            res = x + out + fused
            n2 = F.layer_norm(res, 512, eps=1e-12)
            f1 = ReLU.step(F.linear(n2, w["w1"], w["bw1"], precision=Precision.HIGHEST))
            f2 = F.linear(f1, w["w2"], w["bw2"], precision=Precision.HIGHEST)
            x = res + f2
        return x


def main():
    d = np.load("/p/data/ref0.npz")
    x = d["window"].astype(np.float32)
    x = np_ref.layer(x, 0)                     # host: 560-wide input layer
    expect = x
    for i in range(N0, N1):
        expect = np_ref.layer(expect, i)

    xp = np.zeros((ROWS, 512), np.float32)
    xp[:REAL] = x

    t0 = time.perf_counter()
    g = Encoder()
    y = np.asarray(g(bf(xp)), np.float32).reshape(ROWS, -1)
    print(f"compile+first call {time.perf_counter() - t0:.1f} s", flush=True)
    for _ in range(3):
        t = time.perf_counter()
        y = np.asarray(g(bf(xp)), np.float32).reshape(ROWS, -1)
        print(f"  call {1000 * (time.perf_counter() - t):.1f} ms", flush=True)

    a, b = y[:REAL].ravel(), expect.ravel()
    cos = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
    print(f"layers {N0}..{N1 - 1}: cos={cos:.6f} max_abs={np.abs(a - b).max():.3f} "
          f"ref_rms={np.sqrt((b ** 2).mean()):.3f}")


if __name__ == "__main__":
    main()
