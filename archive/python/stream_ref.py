#!/usr/bin/env python3
"""Streaming Paraformer reference, reimplemented from sherpa-onnx's C++ contract.

Everything the NPU port must reproduce is here in plain numpy + onnxruntime:
  fbank(80) -> LFR(7,6) -> CMVN -> sinusoidal PE -> 18-frame window
  -> encoder(50 layer SANM) -> CIF -> decoder(16 layer, FSMN cache 10)

Usage:
  uv run --with numpy --with kaldi-native-fbank --with onnxruntime \
      python archive/python/stream_ref.py data/0.wav [--dump out.npz]
"""
import argparse
import wave

import kaldi_native_fbank as knf
import numpy as np
import onnxruntime as ort

CHUNK = 61            # fbank frames per window (610 ms, 1 frame overlap)
STEP = 60             # frames advanced per decode (~600 ms)
LFR_WIN, LFR_SHIFT = 7, 6
LEFT, RIGHT = 5, 3    # context frames prepended / alphas zeroed at the edges
META = "models"


def read_wav(path):
    with wave.open(path) as f:
        assert f.getnchannels() == 1 and f.getsampwidth() == 2
        sr = f.getframerate()
        x = np.frombuffer(f.readframes(f.getnframes()), dtype=np.int16)
    return x.astype(np.float32), sr


def fbank(path, sr):
    o = knf.FbankOptions()
    o.frame_opts.samp_freq = sr
    o.frame_opts.dither = 0.0
    o.frame_opts.snip_edges = True
    o.frame_opts.window_type = "hamming"
    o.frame_opts.remove_dc_offset = True
    o.frame_opts.preemph_coeff = 0.97
    o.mel_opts.num_bins = 80
    o.mel_opts.low_freq = 20.0
    o.mel_opts.high_freq = 0.0
    fb = knf.OnlineFbank(o)
    samples, _ = read_wav(path)
    fb.accept_waveform(sr, samples)
    fb.input_finished()
    return np.stack([fb.get_frame(i) for i in range(fb.num_frames_ready)])


def meta_floats(md, key):
    return np.array([float(v) for v in md[key].split(",")], dtype=np.float32)


def lfr(x):
    t = (x.shape[0] - LFR_WIN) // LFR_SHIFT + 1
    return np.stack([x[i * LFR_SHIFT: i * LFR_SHIFT + LFR_WIN].reshape(-1) for i in range(t)])


def positional(x, t_offset):
    """x: (T, 560), sin on the first half, cos on the second, offset by t_offset+1."""
    t, dim = x.shape
    scale = -0.03301197265941284
    off = np.arange(t, dtype=np.float32) + 1.0 + t_offset
    d = np.arange(dim // 2, dtype=np.float32)
    phase = off[:, None] * np.exp(d * scale)[None, :]
    x = x.copy()
    x[:, : dim // 2] += np.sin(phase)
    x[:, dim // 2:] += np.cos(phase)
    return x


def cif(enc, alphas, hidden, integrate, threshold=1.0):
    """CIF: accumulate alphas, fire a weighted frame each time the mass hits 1."""
    embeds = []
    for i in range(enc.shape[0]):
        a = float(alphas[i])
        if integrate + a < threshold:
            integrate += a
            hidden += a * enc[i]
            continue
        hidden += (threshold - integrate) * enc[i]
        embeds.append(hidden.copy())
        integrate += a - threshold
        hidden = integrate * enc[i]
    return np.stack(embeds) if embeds else np.zeros((0, enc.shape[1]), np.float32), hidden, integrate


def main(path, dump):
    enc_sess = ort.InferenceSession(f"{META}/encoder.onnx", providers=["CPUExecutionProvider"])
    dec_sess = ort.InferenceSession(f"{META}/decoder.onnx", providers=["CPUExecutionProvider"])
    md = enc_sess.get_modelmeta().custom_metadata_map

    neg_mean = meta_floats(md, "neg_mean")
    inv_std = meta_floats(md, "inv_stddev") * np.sqrt(int(md["encoder_output_size"]))
    tokens = {}
    with open(f"{META}/tokens.txt") as f:
        for line in f:
            sym, idx = line.rstrip("\n").split()
            tokens[int(idx)] = sym

    feats = fbank(path, 16000)
    total = feats.shape[0]

    cache = np.zeros((LEFT + RIGHT, 560), np.float32)
    hidden = np.zeros(512, np.float32)
    integrate = 0.0
    states = [np.zeros((1, 512, 10), np.float32) for _ in range(int(md["decoder_num_blocks"]))]
    ids = []
    shapes = []
    golden = {}

    pos = 0
    while pos + CHUNK <= total or pos < total:
        start = pos
        avail = total - pos
        short = avail < CHUNK
        n = avail if short else CHUNK
        frames = feats[pos: pos + n]
        if short:
            frames = np.pad(frames, ((0, CHUNK - n), (0, 0)))
            pos += n
        else:
            pos += STEP

        w = lfr(frames)                       # (10, 560)
        w = (w + neg_mean) * inv_std          # CMVN
        w = positional(w, start // LFR_SHIFT)  # offset uses the pre-advance index
        w = np.concatenate([cache, w], axis=0).astype(np.float32)  # (18, 560)
        cache = w[-(LEFT + RIGHT):].copy()

        if not golden:
            golden = {"window": w, "speech_lengths": np.array([w.shape[0]], np.int32)}
        enc = enc_sess.run(None, {
            "speech": w[None],
            "speech_lengths": np.array([w.shape[0]], np.int32),
        })
        enc_out, enc_len, alphas = enc[0][0], enc[1][0], enc[2][0]
        if "enc" not in golden:
            golden.update(enc=enc_out, alphas=alphas, enc_len=enc_len)
        shapes.append((w.shape[0], enc_out.shape[0], int(enc_len)))
        alphas = alphas.copy()
        alphas[:LEFT] = 0
        alphas[-RIGHT:] = 0

        embeds, hidden, integrate = cif(enc_out, alphas, hidden, integrate)
        if embeds.shape[0] == 0:
            continue

        outs = dec_sess.run(None, {
            "enc": enc_out[None],
            "enc_len": np.array([enc_out.shape[0]], np.int32),
            "acoustic_embeds": embeds[None],
            "acoustic_embeds_len": np.array([embeds.shape[0]], np.int32),
            **{f"in_cache_{i}": s for i, s in enumerate(states)},
        })
        states = [o for o in outs[2:]]
        ids.extend(int(t) for t in outs[1][0] if int(t) != 0)

    text = "".join(tokens.get(i, "") for i in ids).replace("@@", "")
    print(text)
    print(f"windows: {shapes[:3]} ... {shapes[-2:]}  tokens={len(ids)}")
    if dump:
        np.savez(dump, ids=np.array(ids), **golden)
        print(f"saved {dump}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("wav")
    ap.add_argument("--dump")
    a = ap.parse_args()
    main(a.wav, a.dump)
