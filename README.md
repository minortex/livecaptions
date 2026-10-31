# Streaming Paraformer 实时字幕（CPU / Qt6）

流式中英混说 Paraformer 字幕客户端。模型取
`sherpa-onnx-streaming-paraformer-bilingual-zh-en`（Apache-2.0，源自 ModelScope
`damo/speech_paraformer_asr_nat-zh-cn-16k-common-vocab8404-online`）。

识别在**进程内 C++** 完成：`qt/asr_engine.cpp` 直接调 sherpa-onnx C API +
ONNX Runtime（`third_party/sherpa-onnx/`，v2.0.1 预编译库）。运行时不启动 Python、
不走 IPC、不依赖 `.venv`。采集用 `parec` 子进程，标点用 sherpa-onnx 的
`OfflinePunctuation`。

## 构建与运行

```bash
./scripts/fetch_sherpa_onnx.sh    # 首次构建：拉取 C API 预编译库（31 MiB，不入库）
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build

./build/paraformer-caption                                  # 当前系统输出（默认）
./build/paraformer-caption --file data/0.wav --realtime      # 文件演示
```

| 选项 | 作用 |
|---|---|
| `--project DIR` | 项目根目录（默认自动向上找 `models/tokens.txt`） |
| `--file WAV` | 不采集设备，改喂 16 kHz 单声道 wav |
| `--realtime` | 文件按实时速度喂入，便于观察增量效果 |
| `--source ID` | 启动时选中某个 PipeWire 源（id 见下拉列表） |
| `--alpha A` | 面板初始不透明度，0–1.0，默认 0.86 |
| `--font-size N` | 初始字号（px），14–64，默认 20 |
| `--text STR` | 不加载模型，直接把文字填进窗口做布局/截图测试（`\n` 会转成换行） |
| `--threads N` | onnxruntime 线程数，默认 2 |
| `--shot PNG` | 无头截图后退出（CI/验证用） |
| `--run-seconds N` | N 秒后停止采集 |

无头验证：

```bash
QT_QPA_PLATFORM=offscreen ./build/paraformer-caption \
  --project . --file data/0.wav --realtime --run-seconds 7 --shot /tmp/shot.png

# 不跑模型，直接预览文字（字号/行数/阴影/按钮位置）
QT_QPA_PLATFORM=offscreen ./build/paraformer-caption \
  --text "昨天是monday。today is零八二。" --font-size 44 --shot /tmp/preview.png
```

## Qt 客户端（QML overlay）

参考 Windows 实时字幕：**一条文本流**，已定稿的深色、正在识别的灰色尾巴直接拼在后面，
定稿时原地变深、新文字继续追加；没有独立的“大字区/列表”两块。

- QML（`qt/Main.qml`）+ Qt6 Quick，无边框置顶，浅色半透明面板（不是黑底）。
- 控件用 KDE Breeze 风格（`qt/qtquickcontrols2.conf` → `org.kde.desktop`）；
  配色、字体、间距取自 Kirigami 主题，跟随桌面明暗配色。
- 整个窗口任意位置按住即可拖动；四条边和四角可拉伸缩放（`startSystemResize`，交给
  KWin 处理，最小宽度 640）。字号滑杆 14–64 px。
- 文本区高度按整行取整（多余像素留白），滚动位置也对齐整行，不会出现半行字；
  最小高度保证至少显示一整行；默认高度按初始字号精确取两整行（字号 20 时约 111 px）。
- 不透明度滑杆只调面板背景（0–1.0），文字与控制条保持不透明；alpha 0 时只剩带阴影的文字。
- 文字带一圈对比色描边（深色主题用黑、浅色主题用白），压在视频上也清楚；
  右侧给右上角按钮留出空档，满行文字不会钻到按钮下面。
- 底栏不占布局：右下角一个齿轮按钮，点击后窗口向下加高，控制面板出现在**框体下方**
  （音源、字号、不透明度、开始/停止、状态），关闭后窗口恢复原高度，文字始终不重排。
  右上角是锁定、置顶与关闭。
- 锁定按钮：锁定后悬停只出现不透明的锁定按钮，菜单不弹出；解锁后恢复完整菜单。
- 调大字号时若窗口高度不足，会自动抬到“至少一整行”的最小高度，旧文字不会被挤没。
- 「置顶」通过 KWin 脚本接口（`org.kde.KWin /Scripting`）设置 `keepAbove`——Wayland
  没有 keep-above 协议，所以直接请求 KWin；脚本执行后卸载删除。启动时默认置顶。
- 音源下拉分为「系统输出 · …」和「麦克风 · …」，默认选 `pactl get-default-sink`
  对应的系统输出（带「（当前）」），切换立即重开采集。
- 模型只加载一次：停止/再开始只重建采集流，权重始终驻留内存。
- 定稿句补标点，每句 3–8 ms；停止或音频读完时补 600 ms 静音冲刷尾字，最后一句不丢。
- 灰色未定稿文本不会无限变长：停顿 0.6 s 或累计 40 字就强制定稿，不再滚到看不见。
- 灰色未定稿采用「稳定部分结果」：同一假设连续约 300 ms 不变才显示，避免闪烁；
  标点模型只在该假设变化时重算（缓存），不会每个分片都跑。
- 语义断句：稳定文本里标点模型预测到靠近句尾的句末标点时提前定稿
  （对应 Azure 的 Semantic segmentation），不再只等静音或 40 字。

## 打包（Arch）

```bash
cd package && makepkg -f        # 产物进 $PKGDEST（默认 ~/.cache/makepkg/packages）
```

`package/PKGBUILD` 直接编译当前工作树（未提交的改动也算），只从上游下 31 MiB 的
sherpa-onnx 预编译库；通过 `-DSHERPA_ONNX_DIR` 指向 `$srcdir` 里的 staging 目录，
所以不会往仓库里塞 `.so`。安装后：

- `/usr/bin/paraformer-caption`：二进制本身（RUNPATH 指向 `/usr/lib/paraformer-caption`）；
- `/usr/lib/paraformer-caption/`：两个 sherpa 库（另外运行时只有 `parec`/`pactl`）；
- 模型不进包（1.6 GiB）。没传 `--project` 且当前目录没有 `models/` 时，程序用
  `$XDG_DATA_HOME/paraformer-caption`（默认 `~/.local/share/paraformer-caption`），
  并在提示里把它建好；`/usr/share` 属于包管理器，不放用户数据。

## 启动时间

启动成本几乎全在 ONNX Runtime 建 session：encoder 2.4 s、decoder 0.4 s、标点 0.2 s。
仓库带 ORT 预优化图（`models/{encoder,decoder}.opt.onnx`，`scripts/make_optimized_models.py`
生成），跳过每次启动的图优化：

```bash
uv run --with onnxruntime python scripts/make_optimized_models.py   # 换 CPU 后重跑
```

实测到就绪：进程内 C++ `2.3–2.5 s`，等价 Python 服务 `2.3–2.6 s`——差别只在是否起
解释器（<0.05 s），session 初始化占绝大部分。int8 动态量化能到 1.5 s，但实测会掉字
（`这这是…`、`后后它它`），不采用。

## 模型文件

| 文件 | 大小 | 用途 |
|---|---|---|
| `models/encoder.opt.onnx` / `decoder.opt.onnx` | 606 / 218 MiB | 客户端实际加载（ORT 预优化） |
| `models/encoder.onnx` / `decoder.onnx` | 607 / 218 MiB | 原始模型，预优化图的来源；没有 `.opt` 时直接加载这两个 |
| `models/tokens.txt` | 74 KiB | token 词表 |
| `models/punct/model.int8.onnx` | 73 MiB | 中英标点（ct-transformer int8） |

`models/` 不在版本控制里，需要自行下载：

- 识别模型：https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models
  （`sherpa-onnx-streaming-paraformer-bilingual-zh-en.tar.bz2`）
- 标点模型：https://github.com/k2-fsa/sherpa-onnx/releases/tag/punctuation-models
  （`sherpa-onnx-punct-ct-transformer-zh-en-vocab272727-2024-04-12-int8.tar.bz2`）

项目目录按 `--project` → 当前目录 → `../` → `$XDG_DATA_HOME/paraformer-caption`
（`~/.local/share/paraformer-caption`）的顺序确定。缺模型时窗口下方浮出带下载链接的
提示条（终端启动时同样打到 stderr），并把 `models/`、`models/punct/` 建好，把手里的
文件按上表放进去后重启即可：识别包里的 `encoder.onnx` / `decoder.onnx` /
`tokens.txt` 直接放到 `models/`，标点包里的 `model.int8.onnx` 放到 `models/punct/`。
`.opt` 只是启动优化，没有也能跑。

### 更新 / 更换模型

模型是纯数据，换版本就是换文件，但有三件事必须一起做：

1. 覆盖 `models/` 里的 `encoder.onnx`、`decoder.onnx`、`tokens.txt`；标点换
   `models/punct/model.int8.onnx`。
2. **删掉旧的 `models/*.opt.onnx`**。预优化图是按旧权重和本机 CPU 烘出来的，留着会被
   优先加载；不放心的直接 `rm models/*.opt.onnx`。
3. 想保住启动速度就在新权重上重新生成（换 CPU 也要重跑）：

   ```bash
   uv run --with onnxruntime python scripts/make_optimized_models.py
   ```

程序只在启动时读一次权重，`停止`/`开始` 不会重新加载——换完文件必须重启进程。改动哪份
`models/` 取决于项目路径的解析顺序，`-p DIR` 最不容易搞错。

换模型**架构**（比如 Zipformer）不能只换文件：`qt/asr_engine.cpp` 里
`cfg.model_config.paraformer.*` 和 `cfg.decoding_method` 要跟着改；标点路径固定是
`models/punct/model.int8.onnx`。

## 性能与模型特点

CPU（2 线程）10.1 s 音频解码 0.73 s，RTF 0.073（约 14 倍实时）；4 线程只快 30%，
却因 ORT 线程池自旋吃到 ~6 核。

模型没有 Conv2d 前端，也没有 encoder cache；50 层 SANM 在固定 18 帧窗口上整段重算。
英文不是强项（`data/jfk.wav` 里 `my fellow` 会识别成 `h my god`），英文占比高时
应换 Zipformer bilingual。

### 模型对比（4 条样本，2 线程）

| 模型 | 加载 | RTF | 表现 |
|---|---|---|---|
| Paraformer-opt（当前） | 2.1 s | 0.085–0.094 | 中英混说、数字更稳（`零八二`、`monday`） |
| Zipformer bilingual int8 | 0.8 s | 0.048–0.049 | 快约 2×，但数字/英文大小写与空格更差 |
| Zipformer bilingual beam4 | 0.8 s | 0.058–0.069 | 出现重复字（`昨天天`、`ALWAYS ALWAYS`） |

结论：保留 Paraformer。Zipformer 只作为备选，模型放在 `models/zipformer/`（未入库，可删）。

## 归档

- [`archive/npu/`](archive/npu/README.md) — XDNA1 NPU 移植实验（IRON 算子、图实现、
  窗口扫描、权重与容器脚本）。结论：NPU1 600 ms 窗口 RTF≈1.5，不实时，仅作参考。
- [`archive/python/`](archive/python/README.md) — 旧 Python 命令行实现
  （`live.py` / `ref_sherpa.py` / `stream_ref.py` / `np_ref.py`）与 CPU RTF 基准。

Python 工具链归在 `archive/python/`（`uv sync --project archive/python`）；仓库根是纯 CMake 工程，C++ 构建不需要 Python 或 uv。
