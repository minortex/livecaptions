#!/usr/bin/env bash
# Run a script on the NPU in the npu-whisper container.
#   ./archive/npu/run_npu.sh archive/npu/scripts/graph_layer.py 1
# Stops nothing; stop sv-npu first (NPU1 has 6 hw_contexts).
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/../.." && pwd)
WORKDIR=$(dirname "$ROOT")
IMAGE=${IMAGE:-ghcr.io/drakosha/npu-whisper:latest}

ulimit -l unlimited 2>/dev/null || sudo -n prlimit --pid $$ --memlock=unlimited:unlimited

podman run --rm \
  --device /dev/accel/accel0 --device /dev/dri \
  --group-add "$(getent group render | cut -d: -f3)" \
  --cap-add IPC_LOCK --ulimit memlock=-1 \
  -v "$WORKDIR/sensevoice-xdna:/work" -v "$ROOT:/p" "$IMAGE" bash -lc '
    export PYTHONPATH=/p/archive/npu/.pylibs:/p/archive/python:/work/IRON:/usr/lib/python3/dist-packages
    export PEANO_INSTALL_DIR=/work/ironenv/lib/python3.13/site-packages/llvm-aie
    export IRON_ROOT=/work
    cd /work && ./ironenv/bin/python patch_mlir_aie.py >/dev/null
    cd /p && exec /work/ironenv/bin/python "$@"
  ' bash "$@"
