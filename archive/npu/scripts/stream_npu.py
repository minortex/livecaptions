#!/usr/bin/env python3
"""Streaming Paraformer with the encoder on the NPU.

Pipeline per 600 ms window: fbank/LFR/CMVN/PE on host -> layer 0 on host
(560-wide input) -> 49 layers on the NPU as one graph -> enc on host for CIF
-> decoder on onnxruntime. Output should match archive/python/stream_ref.py.

  ./archive/npu/run_npu.sh archive/npu/scripts/stream_npu.py data/0.wav
"""
import sys
import time

import numpy as np
import onnxruntime as ort
from ml_dtypes import bfloat16

import np_ref
import stream_ref as S
from graph_encoder import ROWS, REAL, Encoder, bf

META = "/p/archive/npu/models"


def main(wav, new_frames=10):
    # Window = 8 context frames + new_frames of new audio; frames are 60 ms.
    chunk = S.LFR_SHIFT * new_frames + 1      # fbank frames per window
    step = S.LFR_SHIFT * new_frames           # fbank frames advanced
    real = S.LEFT + S.RIGHT + new_frames
    dec_sess = ort.InferenceSession(f"{META}/decoder.onnx", providers=["CPUExecutionProvider"])
    md = onnxruntime_meta()
    neg_mean = S.meta_floats(md, "neg_mean")
    inv_std = S.meta_floats(md, "inv_stddev") * np.sqrt(int(md["encoder_output_size"]))
    tokens = {}
    with open(f"{META}/tokens.txt") as f:
        for line in f:
            sym, idx = line.rstrip("\n").split()
            tokens[int(idx)] = sym

    feats = S.fbank(wav, 16000)
    total = feats.shape[0]

    graph = Encoder(real=real)
    cache = np.zeros((S.LEFT + S.RIGHT, 560), np.float32)
    hidden = np.zeros(512, np.float32)
    integrate = 0.0
    states = [np.zeros((1, 512, 10), np.float32) for _ in range(int(md["decoder_num_blocks"]))]
    ids = []

    pos, nwin, npu_time = 0, 0, 0.0
    warm = False
    while pos < total:
        start = pos
        avail = total - pos
        short = avail < chunk
        n = avail if short else chunk
        frames = feats[pos: pos + n]
        if short:
            frames = np.pad(frames, ((0, chunk - n), (0, 0)))
            pos += n
        else:
            pos += step

        w = S.lfr(frames)
        w = (w + neg_mean) * inv_std
        w = S.positional(w, start // S.LFR_SHIFT)
        w = np.concatenate([cache, w], axis=0).astype(np.float32)
        cache = w[-(S.LEFT + S.RIGHT):].copy()

        x = np_ref.layer(w, 0)                       # host: 560-wide layer
        xp = np.zeros((ROWS, 512), np.float32)
        xp[:real] = x
        t = time.perf_counter()
        enc = np.asarray(graph(bf(xp)), np.float32).reshape(ROWS, -1)
        if warm:
            npu_time += time.perf_counter() - t
        warm = True
        enc_out = np_ref.after_norm(enc[:real])
        alphas = np_ref.cif_alphas(enc_out)
        nwin += 1

        alphas = alphas.copy()
        # Every frame is decoded once: LEFT context frames decoded last time,
        # and RIGHT frames deferred to the next window (they are in its cache).
        alphas[: S.LEFT] = 0
        alphas[-S.RIGHT:] = 0
        embeds, hidden, integrate = S.cif(enc_out, alphas, hidden, integrate)
        if embeds.shape[0] == 0:
            continue
        outs = dec_sess.run(None, {
            "enc": enc_out[None],
            "enc_len": np.array([enc_out.shape[0]], np.int32),
            "acoustic_embeds": embeds[None],
            "acoustic_embeds_len": np.array([embeds.shape[0]], np.int32),
            **{f"in_cache_{i}": st for i, st in enumerate(states)},
        })
        states = list(outs[2:])
        ids.extend(int(t) for t in outs[1][0] if int(t) != 0)

    print("".join(tokens.get(i, "") for i in ids).replace("@@", ""))
    audio = total * 0.01
    print(f"new={new_frames}f ({new_frames * 0.06:.2f}s/window, {real} rows) windows={nwin} "
          f"npu={npu_time:.2f}s npu/window={npu_time / max(nwin, 1) * 1000:.0f}ms "
          f"RTF={npu_time / audio:.3f}")


def onnxruntime_meta():
    s = ort.InferenceSession(f"{META}/encoder.onnx", providers=["CPUExecutionProvider"])
    return s.get_modelmeta().custom_metadata_map


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("wav")
    ap.add_argument("--new-frames", type=int, default=10)
    ap.add_argument("--sweep", action="store_true")
    a = ap.parse_args()
    for n in ((10, 20, 56) if a.sweep else (a.new_frames,)):
        main(a.wav, n)
