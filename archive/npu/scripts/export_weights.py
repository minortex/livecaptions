#!/usr/bin/env python3
"""Extract per-layer weights from the streaming Paraformer ONNX into one npz.

The exporter left the Linear weights as anonymous `onnx::MatMul_*` initializers,
so resolve them through the nodes instead of by name.

Layer index: encoder `encoders0.0` is layer 0, `encoders.<i>` is i+1;
decoder uses `decoders.<i>`.

Usage: uv run --with onnx --with numpy python archive/npu/scripts/export_weights.py
"""
import re

import numpy as np
import onnx
from onnx import numpy_helper

ROLES = ("linear_q_k_v", "linear_q", "linear_k_v", "linear_out", "w_1", "w_2")
OUT = "archive/npu/models/paraformer_weights.npz"


def layer_of(name, kind):
    if kind == "enc":
        if "/encoders0/encoders0.0/" in name:
            return 0
        m = re.search(r"/encoders/encoders\.(\d+)/", name)
        return int(m.group(1)) + 1 if m else None
    m = re.search(r"/decoder/decoders\.(\d+)/", name)
    return int(m.group(1)) if m else None


def main():
    out = {}
    for kind, path, nlayers in (("enc", "models/encoder.onnx", 50), ("dec", "models/decoder.onnx", 16)):
        m = onnx.load(path, load_external_data=False)
        g = m.graph
        init = {t.name: t for t in g.initializer}
        seen = set()
        for n in g.node:
            i = layer_of(n.name, kind)
            if i is None:
                continue
            if n.op_type == "MatMul":
                role = next((r for r in ROLES if f"/{r}/" in n.name), None)
                if role is None:
                    continue
                w = init.get(n.input[1])
                if w is None:
                    continue
                out[f"{kind}.{i}.{role}.w"] = numpy_helper.to_array(w)
                seen.add(role)
            elif n.op_type == "Conv" and "/fsmn_block/" in n.name:
                out[f"{kind}.{i}.fsmn.w"] = numpy_helper.to_array(init[n.input[1]])
                seen.add("fsmn")
        # biases and norms keep their original names
        for i in range(nlayers):
            prefixes = [f"encoder.model.encoders0.0."] if (kind == "enc" and i == 0) else (
                [f"encoder.model.encoders.{i - 1}."] if kind == "enc" else [f"decoder.model.decoders.{i}."]
            )
            for p in prefixes:
                for k in ("norm1.weight", "norm1.bias", "norm2.weight", "norm2.bias",
                          "self_attn.linear_out.bias", "self_attn.linear_q_k_v.bias",
                          "self_attn.linear_q.bias", "self_attn.linear_k_v.bias",
                          "feed_forward.w_1.bias", "feed_forward.w_2.bias"):
                    if p + k in init:
                        out[f"{kind}.{i}.{k}"] = numpy_helper.to_array(init[p + k])
        if kind == "enc":
            for n in g.node:
                if n.name == "/cif_output/MatMul":
                    out["cif.output.w"] = numpy_helper.to_array(init[n.input[1]])
            for k in ("encoder.model.after_norm.weight", "encoder.model.after_norm.bias",
                      "predictor.cif_conv1d.weight", "predictor.cif_conv1d.bias",
                      "predictor.cif_output.bias"):
                if k in init:
                    out[k] = numpy_helper.to_array(init[k])
        print(f"{kind}: {nlayers} layers, roles {sorted(seen)}")
        for need in ("linear_q_k_v", "linear_out", "w_1", "w_2"):
            if kind == "enc" and need not in seen:
                raise SystemExit(f"missing role {need}")
    np.savez(OUT, **out)
    total = sum(v.size for v in out.values())
    print(f"saved {OUT}: {len(out)} arrays, {total:,} scalars ({total * 2 / 1e6:.1f} MB bf16)")


if __name__ == "__main__":
    main()
