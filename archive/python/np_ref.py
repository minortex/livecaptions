#!/usr/bin/env python3
"""Numpy reference for the streaming Paraformer encoder, from exported weights.

Layer semantics (decoded from the ONNX graph):
  h   = LN1(x)                     # eps 1e-12, affine
  qkv = h @ Wqkv + b               # split q, k, v (512 each)
  v2  = (v + dwconv(v, 11 taps)) * mask     # FSMN, pad 5/5, no bias
  a   = (attn(q, k, v) @ Wo + bo) + v2      # attention reads raw v
  x'  = a + x  (layer >= 1)  |  a  (layer 0, input is 560 wide)
  x'' = x' + relu(LN2(x') @ W1 + b1) @ W2 + b2
  enc = LN_after(x50)
  alphas = sigmoid(conv1d_k3(enc) -> relu -> 512->1) * mask

Usage:
  uv run --with numpy python archive/python/np_ref.py data/ref0.npz
"""
import os
import sys

import numpy as np

H, D, SCALE, EPS = 4, 128, 1 / np.sqrt(128), 1e-12
W = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..",
                         "archive", "npu", "models", "paraformer_weights.npz"))


def ln(x, w, b):
    m = x.mean(-1, keepdims=True)
    v = ((x - m) ** 2).mean(-1, keepdims=True)
    return (x - m) / np.sqrt(v + EPS) * w + b


def fsmn(v, w):
    """Causal-ish depthwise conv, zero pad 5 each side, no bias."""
    t = v.shape[0]
    p = np.pad(v, ((5, 5), (0, 0)))
    y = np.zeros_like(v)
    for j in range(11):
        y += p[j: j + t] * w[:, 0, j]
    return y


def attn(q, k, v):
    """q,k,v: (T,512) -> (T,512), 4 heads x 128, no causal mask."""
    t = q.shape[0]
    q = q.reshape(t, H, D).transpose(1, 0, 2)
    k = k.reshape(t, H, D).transpose(1, 0, 2)
    v = v.reshape(t, H, D).transpose(1, 0, 2)
    s = (q * SCALE) @ k.transpose(0, 2, 1)
    e = np.exp(s - s.max(-1, keepdims=True))
    o = (e / e.sum(-1, keepdims=True)) @ v
    return o.transpose(1, 0, 2).reshape(t, H * D)


def layer(x, i):
    h = ln(x, W[f"enc.{i}.norm1.weight"], W[f"enc.{i}.norm1.bias"])
    qkv = h @ W[f"enc.{i}.linear_q_k_v.w"] + W[f"enc.{i}.self_attn.linear_q_k_v.bias"]
    q, k, v = qkv[:, :512], qkv[:, 512:1024], qkv[:, 1024:]
    v2 = v + fsmn(v, W[f"enc.{i}.fsmn.w"])          # residual branch only
    a = attn(q, k, v) @ W[f"enc.{i}.linear_out.w"] + W[f"enc.{i}.self_attn.linear_out.bias"] + v2
    if i > 0:
        a = a + x
    f = ln(a, W[f"enc.{i}.norm2.weight"], W[f"enc.{i}.norm2.bias"])
    f = np.maximum(f @ W[f"enc.{i}.w_1.w"] + W[f"enc.{i}.feed_forward.w_1.bias"], 0)
    return a + f @ W[f"enc.{i}.w_2.w"] + W[f"enc.{i}.feed_forward.w_2.bias"]


def after_norm(x):
    """The encoder's final LayerNorm (the graph stops at layer 49)."""
    return ln(x, W["encoder.model.after_norm.weight"], W["encoder.model.after_norm.bias"])


def encoder(x):
    for i in range(sum(1 for k in W if k.endswith(".w_1.w") and k.startswith("enc."))):
        x = layer(x, i)
    return ln(x, W["encoder.model.after_norm.weight"], W["encoder.model.after_norm.bias"])


def cif_alphas(enc):
    """sigmoid(relu(conv1d_k3(enc)) @ wo + bo); the conv pads one frame each side."""
    cw = W["predictor.cif_conv1d.weight"]            # (512, 512, 3): [out, in, tap]
    cb = W["predictor.cif_conv1d.bias"]
    p = np.pad(enc, ((1, 1), (0, 0)))
    y = np.zeros_like(enc)
    for j in range(3):
        y += p[j: j + enc.shape[0]] @ cw[:, :, j].T
    y = np.maximum(y + cb, 0)
    z = y @ W["cif.output.w"] + W["predictor.cif_output.bias"]
    return 1 / (1 + np.exp(-z[:, 0]))


if __name__ == "__main__":
    d = np.load(sys.argv[1] if len(sys.argv) > 1 else "data/ref0.npz")
    x = d["window"].astype(np.float32)
    ref = d["enc"]
    got = encoder(x)
    cos = float((got * ref).sum() / (np.linalg.norm(got) * np.linalg.norm(ref)))
    err = np.abs(got - ref)
    print(f"enc: cos={cos:.7f} max_abs={err.max():.5f} mean_abs={err.mean():.6f}")
    if "alphas" in d:
        a, b = cif_alphas(got), d["alphas"].astype(np.float32)
        print(f"alphas: max_abs={np.abs(a - b).max():.6f}")
