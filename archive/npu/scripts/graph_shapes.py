#!/usr/bin/env python3
"""Resolve every tensor shape in the encoder with the real streaming window.

The model's dims are symbolic ('feats_length'), so run ONNX shape inference with
a concrete [1, 18, 560] input and group ops per encoder block.

Usage: uv run --with onnx --with numpy python archive/npu/scripts/graph_shapes.py models/encoder.onnx
"""
import re
import sys
from collections import Counter, defaultdict

import numpy as np
import onnx
from onnx import shape_inference


def dims(vi):
    return [d.dim_value if d.HasField("dim_value") else (d.dim_param or "?") for d in vi.type.tensor_type.shape.dim]


def main(path):
    m = onnx.load(path, load_external_data=False)
    for vi, dims_ in ((g_input := m.graph.input[0], (1, 18, 560)), (m.graph.input[1], (1,))):
        tt = vi.type.tensor_type
        del tt.shape.dim[:]
        for d in dims_:
            tt.shape.dim.add().dim_value = d
    m = shape_inference.infer_shapes(m)
    g = m.graph

    # op histogram grouped by block prefix: /encoder/<group>/...
    groups = Counter()
    for n in g.node:
        parts = n.name.split("/")
        groups["/".join(parts[:3])] += 1
    print("## node groups")
    for k, v in groups.most_common(30):
        print(f"  {k:<50} {v}")

    layers = sorted({int(x.group(1)) for n in g.node if (x := re.search(r"/encoders\.(\d+)/", n.name))})
    print(f"\n## encoder layers: {len(layers)} ({layers[:3]} ... {layers[-3:]})")

    info = {vi.name: vi for vi in list(g.value_info) + list(g.output) + list(g.input)}

    def sh(name):
        vi = info.get(name)
        return dims(vi) if vi else "?"

    print("\n## one full layer (encoders.0) node list with shapes")
    for n in g.node:
        if "/encoders.0/" not in n.name and not n.name.startswith("/encoder/encoders0"):
            continue
        if n.op_type in ("Constant", "Shape", "Gather", "Unsqueeze", "Concat", "Reshape", "Slice", "Cast", "Transpose", "Add", "Mul", "Sub", "div", "Div", "Sqrt", "Pow", "ReduceMean"):
            continue
        print(f"  {n.op_type:<10} {n.name[10:]:<55} out={sh(n.output[0])}")

    print("\n## matmuls in encoders.0 (M,K)x(K,N)")
    for n in g.node:
        if "/encoders.0/" in n.name and n.op_type == "MatMul":
            print(f"  {n.name[10:]:<60} A={sh(n.input[0])} B={sh(n.input[1])} -> {sh(n.output[0])}")

    for pat in ("/encoder/encoders0", "/encoder/encoders2"):
        print(f"\n## {pat} (non-standard blocks)")
        for n in g.node:
            if n.name.startswith(pat) and n.op_type not in ("Constant", "Shape", "Gather", "Unsqueeze", "Concat", "Reshape", "Slice", "Cast", "Transpose", "Add", "Mul", "Sub", "Div", "Sqrt", "Pow", "ReduceMean"):
                print(f"  {n.op_type:<10} {n.name[10:]:<55} out={sh(n.output[0])}")

    print("\n## Conv nodes")
    for n in g.node:
        if n.op_type == "Conv":
            a = {x.name: x.i for x in n.attribute}
            print(f"  {n.name[10:]:<60} in={sh(n.input[0])} out={sh(n.output[0])} group={a.get('group')} k={a.get('kernel_shape')}")


if __name__ == "__main__":
    main(sys.argv[1])
