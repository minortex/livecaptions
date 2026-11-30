# 旧 Python 实现 — 归档

Qt 客户端的生产路径已经改成进程内 C++（`qt/asr_engine.cpp` 直接调 sherpa-onnx C API），
后端模型已切换到 X-ASR；这里的 Python 命令行实现与参考模型不再被应用使用，保留用于对照、
基准和 NPU 研究。仓库不再保留 Paraformer 权重，脚本运行需自备旧模型。

依赖：本目录的 `pyproject.toml`（numpy、sherpa-onnx）。
`uv sync --project archive/python` 建 `archive/python/.venv`；脚本都从**项目根目录**运行，
模型路径按 `models/` 解析。

| 文件 | 作用 |
|---|---|
| `live.py` | 麦克风/系统输出实时转录，逐 600 ms 出增量文本 |
| `ref_sherpa.py` | 文件转录，sherpa-onnx python 绑定基线 |
| `stream_ref.py` | 流式契约的 numpy + onnxruntime 复刻（NPU 移植的参考实现） |
| `np_ref.py` | 逐层权重 numpy 参考，验证整段 encoder（读 `archive/npu/models/paraformer_weights.npz`） |

## 用法

```bash
# 实时麦克风（2 线程约 14 倍实时）
uv run --project archive/python --with numpy --with sherpa-onnx \
    python archive/python/live.py 300 --threads 2

# 文件
uv run --project archive/python --with numpy --with sherpa-onnx \
    python archive/python/ref_sherpa.py data/0.wav

# 流式复刻（含 fbank/LFR/CMVN/PE/CIF）
uv run --project archive/python --with numpy --with kaldi-native-fbank --with onnxruntime \
    python archive/python/stream_ref.py data/0.wav

# 整段 encoder 的 numpy 参考
uv run --project archive/python --with numpy python archive/python/np_ref.py data/ref0.npz
```

## CPU 实测（10.1 s 音频，Ryzen 7 8845HS）

| 线程 | 解码耗时 | CPU 时间 | 平均核数 | RTF |
|---|---|---|---|---|
| 1 | 1.34 s | 1.33 s | 0.99 | 0.133 |
| **2（推荐）** | **0.73 s** | **1.77 s** | **2.42** | **0.073** |
| 4 | 0.50 s | 2.94 s | 5.89 | 0.050 |

2 线程约 14 倍实时；4 线程只能再快 30%，却因为 ORT 线程池自旋吃到 ~6 核。

`stream_ref.py` 与 `ref_sherpa.py` 的输出差异（sherpa 的 python 循环没设 `is_final`，
最后不足 61 帧的块未解码）：

```
sherpa : 昨天是 monday today is 零八二 the day after tomorrow 是星期
ours   : 昨天是mondaytodayis零八二thedayaftertomorrow是星期三
```

`np_ref.py` 结果：与 ONNX encoder 输出 `cos=1.0000000, max_abs=0`。
