# 实时字幕（livecaption，X-ASR / CPU / Qt6）

流式中英混说实时字幕客户端。模型取 sherpa-onnx 官方发布的
`sherpa-onnx-x-asr-480ms-streaming-zipformer-transducer-zh-en-punct-int8-2026-06-05`
（Apache-2.0，源自 `Gilgamesh-J/X-ASR`：约 100 万小时训练、0.16B 参数、480 ms 分块），
自带标点与大小写，不再外挂标点模型。

识别在**进程内 C++** 完成：`qt/asr_engine.cpp` 直接调 sherpa-onnx C API +
ONNX Runtime（`third_party/sherpa-onnx/`，v2.0.1 预编译库）。运行时不启动 Python、
不走 IPC、不依赖 `.venv`。采集用 `parec` 子进程。

## 构建与运行

```bash
./scripts/fetch_sherpa_onnx.sh    # 首次构建：拉取 C API 预编译库（31 MiB，不入库）
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build

./build/livecaption                                  # 当前系统输出（默认）
./build/livecaption --file data/0.wav --realtime      # 文件演示
```

| 选项 | 作用 |
|---|---|
| `--project DIR` | 项目根目录（默认自动向上找 `models/x-asr/tokens.txt`） |
| `--file WAV` | 不采集设备，改喂 16 kHz 单声道 wav |
| `--realtime` | 文件按实时速度喂入，便于观察增量效果 |
| `--source ID` | 启动时选中某个 PipeWire 源（id 见下拉列表） |
| `--alpha A` | 面板初始不透明度，0–1.0，默认 0.86 |
| `--font-size N` | 初始字号（px），14–64，默认 20 |
| `--text STR` | 不加载模型，直接把文字填进窗口做布局/截图测试（`\n` 会转成换行） |
| `--threads N` | onnxruntime 线程数，默认 1 |
| `--nice N` | ASR 工作线程优先级（0–19），默认 10 |
| `--shot PNG` | 无头截图后退出（CI/验证用） |
| `--run-seconds N` | N 秒后停止采集 |

无头验证：

```bash
QT_QPA_PLATFORM=offscreen ./build/livecaption \
  --project . --file data/0.wav --realtime --run-seconds 7 --shot /tmp/shot.png

# 不跑模型，直接预览文字（字号/行数/阴影/按钮位置）
QT_QPA_PLATFORM=offscreen ./build/livecaption \
  --text "昨天是monday。today is零八二。" --font-size 44 --shot /tmp/preview.png
```

## Qt 客户端（QML overlay）

参考 Windows 实时字幕：**一条文本流**。当前假设一有输出就显示，与定稿同色、原地改写；
停顿或句末标点后固定为定稿，继续追加下一句。没有灰色样式——X-ASR 没有二次纠错，
用颜色区分假设与定稿没有意义。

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
- X-ASR 自带标点与大小写；停止或音频读完时补 1.0 s 静音冲刷尾字（480 ms 分块需要
  这段 lookahead），最后一句不丢。
- 输出里的 BPE 空格会被清理：中文之间、中文与全角标点之间不再留空格，英文单词之间
  的空格保留。
- 480 ms 分块一有输出就刷新当前句；停顿 1.2 s、句末标点或累计 120 字时把当前句固定下来。
- 语义断句：当前假设里出现靠近句尾的句末标点时提前提交
  （对应 Azure 的 Semantic segmentation），不再只等静音或 120 字。

## 打包（Arch）

```bash
cd package && makepkg -f        # 产物进 $PKGDEST（默认 ~/.cache/makepkg/packages）
```

`package/PKGBUILD` 直接编译当前工作树（未提交的改动也算），只从上游下 31 MiB 的
sherpa-onnx 预编译库；通过 `-DSHERPA_ONNX_DIR` 指向 `$srcdir` 里的 staging 目录，
所以不会往仓库里塞 `.so`。安装后：

- `/usr/bin/livecaption`：二进制本身（RUNPATH 指向 `/usr/lib/livecaption`）；
- `/usr/lib/livecaption/`：两个 sherpa 库（另外运行时只有 `parec`/`pactl`）；
- 模型不进包（161 MiB）。没传 `--project` 且当前目录没有 `models/` 时，程序用
  `$XDG_DATA_HOME/livecaption`（默认 `~/.local/share/livecaption`），
  并在提示里把它建好；`/usr/share` 属于包管理器，不放用户数据。

## 启动时间

启动成本几乎全在 ONNX Runtime 建 session：encoder + decoder + joiner 约 1.5 s
（Ryzen 7 8845HS）。模型是官方 int8 导出，不再需要生成或维护 ORT 预优化图。

## 模型文件

| 文件 | 大小 | 用途 |
|---|---|---|
| `models/x-asr/encoder.int8.onnx` | 149 MiB | zipformer2 流式 encoder |
| `models/x-asr/decoder.onnx` | 11 MiB | transducer decoder |
| `models/x-asr/joiner.int8.onnx` | 2.5 MiB | transducer joiner |
| `models/x-asr/tokens.txt` | 58 KiB | token 词表（含标点） |

`models/` 不在版本控制里，需要自行下载：

```bash
curl -L -o x-asr.tar.bz2 \
  https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-x-asr-480ms-streaming-zipformer-transducer-zh-en-punct-int8-2026-06-05.tar.bz2
mkdir -p models/x-asr
tar -xjf x-asr.tar.bz2 -C models/x-asr --strip-components=1
```

解压后目录里还有 `test_wavs/`、`test_onnx.py` 等文件，程序不读取，可删。

项目目录按 `--project` → 当前目录 → `../` → `$XDG_DATA_HOME/livecaption`
（`~/.local/share/livecaption`）的顺序确定。缺模型时窗口下方浮出带下载链接的
提示条（终端启动时同样打到 stderr），并把 `models/x-asr/` 建好，把手里的四个文件放进去
后重启即可。

### 更新 / 更换模型

模型是纯数据，换版本就是换文件：

1. 覆盖 `models/x-asr/` 里的 `encoder.int8.onnx`、`decoder.onnx`、
   `joiner.int8.onnx`、`tokens.txt`。
2. 重启进程。程序只在启动时读一次权重，`停止`/`开始` 不会重新加载。

换模型**架构**（例如换成非 zipformer2 transducer）不能只换文件：
`qt/asr_engine.cpp` 里的 `model_config.transducer.*` 和 `model_config.model_type`
要跟着改。

## 性能与模型特点

CPU 单线程 10.1 s 音频解码约 0.71 s，RTF 0.070（约 14 倍实时）；2 线程 RTF 0.058，
但实测平均 0.8 核、P95 2 核，和视频抢 CPU 会卡顿。默认单线程 + 工作线程 nice 10：
平均约 0.2 核、峰值约 1 核，输出与 2 线程一致；`--threads 2 --nice 0` 可恢复高吞吐。

与旧 streaming Paraformer 相比：体积 897 → 161 MiB，加载 2.8 → 1.5 s，RTF 相当或更低；
英文、大小写、标点明显更好，中文整体相近但并非每个词都更准。模型仍是中文同音字会错的
上限（例如「频繁/平凡」「现在时/现代时」），这是识别模型本身的取舍，不是采样或线程问题。

## 归档

- [`archive/npu/`](archive/npu/README.md) — XDNA1 NPU 移植实验（IRON 算子、图实现、
  窗口扫描、权重与容器脚本）。结论：NPU1 600 ms 窗口 RTF≈1.5，不实时，仅作参考。
- [`archive/python/`](archive/python/README.md) — 旧 Python 命令行实现
  （`live.py` / `ref_sherpa.py` / `stream_ref.py` / `np_ref.py`）与 CPU RTF 基准。
  后端已切到 X-ASR，仓库不再保留 Paraformer 权重，这些脚本仅作代码参考。

Python 工具链归在 `archive/python/`（`uv sync --project archive/python`）；仓库根是纯 CMake 工程，C++ 构建不需要 Python 或 uv。
