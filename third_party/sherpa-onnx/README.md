# sherpa-onnx C API (vendored)

Prebuilt `v2.0.1` Linux x64 shared libraries plus `c-api.h` from the same tag,
used by `qt/asr_engine.cpp` so the caption client runs without Python.

Binaries are **not** tracked in git (31 MiB). Run:

```bash
./scripts/fetch_sherpa_onnx.sh
```

- Source: https://github.com/k2-fsa/sherpa-onnx/releases/tag/v2.0.1
  (`sherpa-onnx-v2.0.1-linux-x64-shared-lib.tar.bz2`)
- `lib/libsherpa-onnx-c-api.so` — C API (fetched)
- `lib/libonnxruntime.so` — runtime bundled by that release (fetched)
- `include/c-api.h` — API header (tracked)
- License: Apache-2.0 (see `LICENSE`)

`libsherpa-onnx-c-api.so` resolves `libonnxruntime.so` from its own directory,
so keep both files together.
