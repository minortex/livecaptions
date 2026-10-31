#!/usr/bin/env python3
"""Dump a streaming Paraformer ONNX graph: I/O, caches, op histogram, shapes.

Usage: uv run --with onnx --with numpy python archive/npu/scripts/inspect_onnx.py models/encoder.onnx
"""
import sys
from collections import Counter, defaultdict

import numpy as np
import onnx
from onnx import TensorProto, numpy_helper

TYPES = {v: k for k, v in TensorProto.DataType.items()}


def shape_of(vi):
    tt = vi.type.tensor_type
    dims = [d.dim_value if d.HasField("dim_value") else (d.dim_param or "?") for d in tt.shape.dim]
    return TYPES.get(tt.elem_type, tt.elem_type), dims


def attrs(node):
    out = {}
    for a in node.attribute:
        if a.type == onnx.AttributeProto.INT:
            out[a.name] = a.i
        elif a.type == onnx.AttributeProto.INTS:
            out[a.name] = list(a.ints)
        elif a.type == onnx.AttributeProto.FLOAT:
            out[a.name] = round(a.f, 4)
        elif a.type == onnx.AttributeProto.STRING:
            out[a.name] = a.s.decode()
    return out


def main(path):
    m = onnx.load(path, load_external_data=False)
    g = m.graph
    print(f"# {path}")
    print("ir", m.ir_version, "opsets", [(o.domain or "ai.onnx", o.version) for o in m.opset_import])
    print(f"nodes {len(g.node)}  initializers {len(g.initializer)}")

    nparam = 0
    for t in g.initializer:
        nparam += int(np.prod(t.dims))
    print(f"initializer scalars: {nparam:,} ({nparam * 2 / 1e6:.1f} MB bf16, {nparam * 4 / 1e6:.1f} MB fp32)")

    print("\n## inputs")
    for i in g.input:
        if i.name in {t.name for t in g.initializer}:
            continue
        dtype, dims = shape_of(i)
        print(f"  {i.name:<40} {dtype:<10} {dims}")
    print("## outputs")
    for o in g.output:
        dtype, dims = shape_of(o)
        print(f"  {o.name:<40} {dtype:<10} {dims}")

    hist = Counter(n.op_type for n in g.node)
    print("\n## ops")
    for op, c in hist.most_common():
        print(f"  {op:<28} {c}")

    print("\n## op shapes (first 8 of each kind)")
    seen = defaultdict(int)
    for n in g.node:
        if seen[n.op_type] >= 8:
            continue
        seen[n.op_type] += 1
        a = attrs(n)
        keep = {k: v for k, v in a.items() if k in ("kernel_shape", "strides", "pads", "group", "dilations", "axis", "transA", "transB")}
        print(f"  {n.op_type:<22} {n.name[:44]:<44} {keep}")

    print("\n## boundary nodes")
    for n in g.node:
        if n.op_type in ("Conv", "ConvTranspose", "Gemm", "MatMul", "LayerNormalization", "Softmax", "Sigmoid", "Tanh", "Reshape", "Transpose", "Concat", "Split"):
            a = attrs(n)
            print(f"  {n.op_type:<12} {n.name[:40]:<40} in={list(n.input)[:3]} out={list(n.output)[:2]} {a}")


if __name__ == "__main__":
    main(sys.argv[1])
