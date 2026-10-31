#!/usr/bin/env python3
"""Bake ORT graph optimizations into encoder/decoder so startup skips them.

    uv run --with onnxruntime python scripts/make_optimized_models.py

Writes models/{encoder,decoder}.opt.onnx next to the originals; the Qt client
loads the optimized files. The output contains CPU-specific fusions, so
regenerate it on the machine that will run the recognizer.
"""
from pathlib import Path

import onnxruntime as ort

MODELS = Path(__file__).resolve().parent.parent / "models"

for name in ("encoder", "decoder"):
    src = MODELS / f"{name}.onnx"
    dst = MODELS / f"{name}.opt.onnx"
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.optimized_model_filepath = str(dst)
    ort.InferenceSession(str(src), options, providers=["CPUExecutionProvider"])
    print(f"{dst.name}: {dst.stat().st_size / 2**20:.0f} MiB")
