#!/usr/bin/env python3
"""Baseline: run the streaming Paraformer through sherpa-onnx python bindings.

Usage: uv run --with numpy --with sherpa-onnx python archive/python/ref_sherpa.py data/0.wav
"""
import sys
import wave

import numpy as np
import sherpa_onnx

M = "models"
SCALE = 1.0 / 32768.0  # sherpa normalize_samples=false: it multiplies by 32768 itself


def read_wav(path):
    with wave.open(path) as f:
        assert f.getnchannels() == 1 and f.getsampwidth() == 2
        sr = f.getframerate()
        x = np.frombuffer(f.readframes(f.getnframes()), dtype=np.int16)
    return x.astype(np.float32) * SCALE, sr


def main(path):
    samples, sr = read_wav(path)
    rec = sherpa_onnx.OnlineRecognizer.from_paraformer(
        tokens=f"{M}/tokens.txt",
        encoder=f"{M}/encoder.opt.onnx",
        decoder=f"{M}/decoder.opt.onnx",
        num_threads=2,
        sample_rate=sr,
        feature_dim=80,
        decoding_method="greedy_search",
    )
    s = rec.create_stream()
    s.accept_waveform(sr, samples)
    s.input_finished()
    while rec.is_ready(s):
        rec.decode_stream(s)
    r = rec.get_result(s)
    print(r)


if __name__ == "__main__":
    main(sys.argv[1])
