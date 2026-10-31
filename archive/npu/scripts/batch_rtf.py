"""Latency vs. audio per dispatch: is the NPU slow, or is the 600 ms window too small?

Each call runs the same 49-layer graph; only the number of *real* frames changes
(rows stay 64). Frames are 60 ms, and 8 of the real frames are left context, so
a window of R real frames advances (R - 8) * 60 ms of audio.

  ./archive/npu/run_npu.sh archive/npu/scripts/batch_rtf.py
"""
import time

import numpy as np

import np_ref
from graph_encoder import Encoder, bf, ROWS

WINDOWS = (18, 28, 64)   # 18 = sherpa's streaming window (600 ms step), 64 = full allocation
ctx = np.load("/p/data/ref0.npz")["window"].astype(np.float32)
x = np_ref.layer(ctx, 0)                       # layer-0 output for the golden window
real18 = x

print(f"{'real':>4} {'audio/call':>10} {'call':>8} {'RTF':>7} {'cos vs np_ref':>14}")
for real in WINDOWS:
    g = Encoder(real=real)
    # Padding rows repeat the real ones so every real frame has plausible data.
    xp = np.zeros((ROWS, 512), np.float32)
    xp[:real] = np.resize(real18, (real, 512)) if real != 18 else real18
    y = np.asarray(g(bf(xp)), np.float32).reshape(ROWS, -1)
    ts = []
    for _ in range(3):
        t = time.perf_counter()
        y = np.asarray(g(bf(xp)), np.float32).reshape(ROWS, -1)
        ts.append(time.perf_counter() - t)
    call = sorted(ts)[1]
    audio = (real - 8) * 0.06
    # reference for the same padded input (layer 0 is skipped here)
    ref = xp[:real].astype(np.float32)
    for i in range(1, 50):
        ref = np_ref.layer(ref, i)
    a, b = y[:real].ravel(), ref.ravel()
    cos = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
    print(f"{real:>4} {audio:>9.2f}s {call * 1000:>7.0f}ms {call / audio:>7.3f} {cos:>14.6f}", flush=True)
