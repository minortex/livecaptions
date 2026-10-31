#!/usr/bin/env python3
"""Live microphone transcription with the streaming Paraformer (sherpa-onnx).

Reads 16 kHz mono PCM from PipeWire via parec, feeds 100 ms chunks, prints
partial text in place and a line per finalized sentence.

  uv run --with numpy --with sherpa-onnx python archive/python/live.py [seconds] [--threads N]

Threads default to 2: 1 thread is 7.5x real-time on one core, 2 threads are
14x on ~2.4 cores, and 4 threads add spin-wait cost (6 cores) for 1.3x.
"""
import subprocess
import sys
import time

import numpy as np
import sherpa_onnx

M = "models"
RATE = 16000


def main(seconds=60.0, threads=2):
    rec = sherpa_onnx.OnlineRecognizer.from_paraformer(
        tokens=f"{M}/tokens.txt",
        encoder=f"{M}/encoder.opt.onnx",
        decoder=f"{M}/decoder.opt.onnx",
        num_threads=threads,
        sample_rate=RATE,
        feature_dim=80,
        decoding_method="greedy_search",
        enable_endpoint_detection=True,
        rule1_min_trailing_silence=2.4,
        rule2_min_trailing_silence=1.2,
        rule3_min_utterance_length=20.0,
    )
    stream = rec.create_stream()
    proc = subprocess.Popen(
        ["parec", "--format=s16le", f"--rate={RATE}", "--channels=1",
         "--latency-msec=50", "--raw"],
        stdout=subprocess.PIPE,
    )
    chunk_bytes = int(RATE * 0.1) * 2        # 100 ms of s16le
    t0 = last = time.time()
    decode_s = 0.0
    audio_s = 0.0
    finals = []
    last_partial = ""
    try:
        while time.time() - t0 < seconds:
            raw = proc.stdout.read(chunk_bytes)
            if not raw:
                break
            x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            audio_s += len(x) / RATE
            stream.accept_waveform(RATE, x)
            while rec.is_ready(stream):
                t = time.perf_counter()
                rec.decode_stream(stream)
                decode_s += time.perf_counter() - t
            text = rec.get_result(stream)
            if text and text != last_partial:
                last_partial = text
                print(f"[{audio_s:5.1f}s] {text}", flush=True)
            if rec.is_endpoint(stream):
                if text:
                    finals.append(text)
                    print(f"[{audio_s:5.1f}s] \u2713 {text}", flush=True)
                rec.reset(stream)
                last_partial = ""
            if time.time() - last > 5:
                last = time.time()
                print(f"\n[{audio_s:5.1f}s audio, decode {decode_s:4.1f}s, "
                      f"RTF {decode_s / max(audio_s, 1e-9):.3f}]", flush=True)
    finally:
        proc.terminate()
    if rec.get_result(stream):
        finals.append(rec.get_result(stream))
    print(f"\n==== {audio_s:.1f}s audio, decode {decode_s:.2f}s, RTF {decode_s / max(audio_s, 1e-9):.3f} ====")
    for f in finals:
        print("  ", f)
    if not finals:
        print("  (no speech detected)")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("seconds", nargs="?", type=float, default=60.0)
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    main(a.seconds, a.threads)
