#!/usr/bin/env bash
# Fetch the sherpa-onnx C API shared libraries used by qt/asr_engine.cpp.
# Binaries are not stored in git; run this once before the first build.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
DEST="$ROOT/third_party/sherpa-onnx/lib"
VERSION=v2.0.1
ARCHIVE="sherpa-onnx-$VERSION-linux-x64-shared-lib"

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

curl -fL --progress-bar \
  "https://github.com/k2-fsa/sherpa-onnx/releases/download/$VERSION/$ARCHIVE.tar.bz2" \
  -o "$tmp/$ARCHIVE.tar.bz2"
mkdir -p "$DEST"
tar -xjf "$tmp/$ARCHIVE.tar.bz2" -C "$tmp"
cp "$tmp/$ARCHIVE/lib/libsherpa-onnx-c-api.so" "$tmp/$ARCHIVE/lib/libonnxruntime.so" "$DEST/"
echo "installed into $DEST:"
ls -l "$DEST"
