# 归档

生产路径（Qt 客户端 + 进程内 C++ sherpa-onnx）不再依赖这里的代码。保留原因：对照、
基准、NPU 移植记录。

| 目录 | 内容 |
|---|---|
| [`npu/`](npu/README.md) | XDNA1 NPU 移植：IRON 图/算子测试、逐层权重、容器脚本、窗口扫描 |
| [`python/`](python/README.md) | 旧 Python CLI：`live.py`、`ref_sherpa.py`、`stream_ref.py`、`np_ref.py` |

依赖（仅归档脚本需要）：`archive/python/pyproject.toml`，`uv sync --project archive/python`
建 `archive/python/.venv`。NPU 脚本还需容器 `ghcr.io/drakosha/npu-whisper` 和宿主侧
`sensevoice-xdna/IRON`。

所有脚本都从**项目根目录**运行，例如：

```bash
uv run --project archive/python --with numpy --with sherpa-onnx \
    python archive/python/ref_sherpa.py data/0.wav
./archive/npu/run_npu.sh archive/npu/scripts/npu_gemm_check.py
```
