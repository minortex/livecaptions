# NPU (XDNA1) 移植 — 归档

Paraformer 流式编码器在 Ryzen 7 8845HS / HawkPoint（XDNA1，4 列 AIE）上的移植实验。
**不参与生产路径**：实时字幕已经是 CPU（sherpa-onnx）方案，本目录保留可运行的参考实现。

运行需要容器 `ghcr.io/drakosha/npu-whisper`、宿主侧的 `sensevoice-xdna/IRON`，以及 NPU
（`/dev/accel/accel0`）。跑之前先 `podman stop sv-npu`（hw_context 只有 6 个）。

## 目录

```
archive/npu/
  run_npu.sh                 # 容器 + memlock + mlir-aie patch 包装
  scripts/                   # 全部 NPU / 图工具
  models/paraformer_weights.npz   # 831 数组 / 209M 标量的逐层导出权重
  .pylibs/                   # kaldi_native_fbank（容器内 PYTHONPATH 使用）
```

`run_npu.sh` 把项目根挂到容器的 `/p`，并把 `/p/archive/python` 加入 PYTHONPATH，
供 `stream_npu.py` import `np_ref` / `stream_ref`。

`.pylibs/` 是 `kaldi_native_fbank` 的 `pip --target` 安装目录，不入库；首次运行前：

```bash
uv pip install --target archive/npu/.pylibs kaldi-native-fbank
```

```bash
./archive/npu/run_npu.sh archive/npu/scripts/npu_gemm_check.py
./archive/npu/run_npu.sh archive/npu/scripts/npu_mha_check.py
./archive/npu/run_npu.sh archive/npu/scripts/stream_npu.py data/0.wav
```

`data/ref0.npz` 是第一个窗口的黄金样本：`window (18,560)`、`enc (18,512)`、`alphas (18,)`、`ids`，
NPU 结果直接和它比。

## 状态

| 项 | 结果 |
|---|---|
| 图结构解析 | ✅ 50 层 SANM，无 Conv2d，无 encoder cache |
| 流式契约复刻（numpy + onnxruntime） | ✅ 与 sherpa-onnx 输出逐字一致（含结尾字） |
| IRON 算子映射 | ✅ 只缺 CIF 的 Conv1d |
| NPU GEMM 实测 | ✅ qkv/FFN 全部真实形状通过；K=560 需 pad 576 |
| NPU MHA / FSMN 实测 | ✅ MHA 4×128 全 64 行窗口、11-tap FSMN 均通过 |
| 权重导出 | ✅ `models/paraformer_weights.npz`（831 数组 / 209M 标量） |
| NPU 端到端文本 | ✅ 与 onnxruntime 参考逐字一致，849 ms/600 ms 窗口（参考实现，非生产） |

## 已验证的模型事实

命令：`uv run --with onnx --with numpy python archive/npu/scripts/inspect_onnx.py models/encoder.onnx`

```
encoder: speech [1,18,560] (fbank80 × LFR7) + speech_lengths  ->  enc [1,18,512], alphas [1,18]
decoder: enc [1,18,512] + acoustic_embeds [+ 16× FSMN cache (1,512,10)] -> logits, ids, caches
encoder: 50 层 (encoders0.0 + encoders.0..48), 158.7M 参数
decoder: 16 层, 57.0M 参数
```

**没有 Conv2d 前端，也没有 encoder cache**：输入已经是 60 ms 一帧的 560 维特征，
encoder 只在固定 18 帧窗口上整段重算。这一点比 SenseVoice 还简单。

每层（`encoders.<i>`）：

| 步骤 | 形状 | 说明 |
|---|---|---|
| LayerNorm | 560（仅第 0 层）/ 512 | 手写 ReduceMean/Sub/Pow，等价 `LayerNorm` |
| qkv GEMM | [18,560/512] × [560/512,1536] | 4 头 × 128 |
| FSMN | depthwise Conv1d, group=512, k=11 | 与 SenseVoice Phase 1 同款 |
| attention | QKV [4,18,128], softmax, **非因果**，scale=1/√128 | 窗口内全连接 |
| linear_out | [18,512] × [512,512] | |
| FFN | 512→2048→512, ReLU | |
| CIF 头 | Conv1d k=3 (512→512) → ReLU → 512→1 → Sigmoid → mask → alphas | 每层之外只一次 |

## 流式契约（sherpa-onnx 源码实测）

`online-recognizer-paraformer-impl.h`：

```
chunk_size_ = 61 fbank 帧 (610 ms), 每次前进 60 帧
LFR(7,6)          : 61 → 10 帧, 每帧 560 维
CMVN              : (x + neg_mean) * inv_stddev     # metadata 里
PE                : sin/cos, offset = 已处理帧数/6
上下文            : 前置 8 帧缓存 (left_chunk_size_=5 + right_chunk_size_=3) → 18 帧
alphas            : 前 5 帧、后 3 帧清零
CIF               : 阈值 1.0，跨块保留 integrate 与 hidden
decoder FSMN cache: 16 × (1,512,10) 跨块保留
```

复刻实现：`archive/python/stream_ref.py`；与 sherpa 基线 `archive/python/ref_sherpa.py` 对比：

```
sherpa : 昨天是 monday today is 零八二 the day after tomorrow 是星期
ours   : 昨天是mondaytodayis零八二thedayaftertomorrow是星期三   (多出最后一块)
```

sherpa 的 python 循环没设置 `is_final`，最后不足 61 帧的块未解码，所以 ours 更完整。

## IRON 算子映射

现有 `sensevoice-xdna/IRON/iron/operators/`：

| ONNX | 每层次数 | IRON | 状态 |
|---|---|---|---|
| MatMul (qkv/out/ff1/ff2) | 4 | `GEMM` | ✅ M=18→pad 64, K=512/2048, N=512/1536/2048 |
| FSMN Conv k=11 group=512 | 1 | `DepthwiseConv1d` | ⚠️ 11-tap 撞 BD 上限，复用 Phase 1 的打包权重方案 |
| LayerNorm | 2 | `LayerNorm` | ✅ |
| attention | 1 | `MHA(num_heads=4, d=128, seq_pad=64, causal=False)` | ✅ d=128 有现成测试用例 |
| ReLU | 1 | `ReLU` | ✅ |
| CIF Conv1d k=3 group=1 | 全局 1 | 无通用 Conv1d | 用 im2col+GEMM 或留在 host（一次，可忽略） |
| Sigmoid / Mul / Add | 少量 | ✅ | |

外部（host，numpy）：fbank、LFR、CMVN、PE、CIF 的 alpha 累积、tokenizer。
decoder 57M 参数、每块 ≤10 token：先留 host（几 ms），不阻塞实时性。

**与 SenseVoice 的差别**：没有相对位置编码、没有 Conv2d、没有自回归解码器，
算子集是本项目已验证过的子集。

## 计算预算（按 SenseVoice 实测外推，`[INFERENCE]`）

SenseVoice：70 层 / 1536 帧 / NPU busy 6.43 s → **M=64 的一次全层 dispatch ≈ 0.27 s**。

| 项 | Paraformer |
|---|---|
| 每窗口 encoder | 50 层，158.7M 参数；M pad 到 64 时与 SenseVoice 的 70 层同量级 → 0.2–0.3 s |
| 窗口间隔 | 600 ms |
| 结论 | RTF ≈ 0.3–0.5，**可行**；但必须用 graph API 把 50 层留在设备上，否则 300 次 host 往返会吃掉预算 |

padding 浪费严重（18 → 64），后续可考虑一次 dispatch 跑满 64 行（例如三个窗口拼批），
但会引入额外延迟。

## NPU 实测（容器 `ghcr.io/drakosha/npu-whisper`，NPU1）

```
{'M': 64, 'K': 512,  'N': 1536} -> pass   # qkv, 第 1..49 层
{'M': 64, 'K': 560,  'N': 1536} -> FAILED: K (560) must be a multiple of 64
{'M': 64, 'K': 576,  'N': 1536} -> pass   # 第 0 层，权重底部补 16 行零
{'M': 64, 'K': 512,  'N': 2048} -> pass   # FF1
{'M': 64, 'K': 2048, 'N': 512}  -> pass   # FF2

MHA {'num_heads': 4, 'd': 128, 'seq_len': 64, 'kv_len': 64, 'causal': False,
     'heads_interleaved': True} -> pass
FSMN {'rows': 64, 'channels': 512, 'num_aie_columns': 1/4} -> pass
```

MHA 的两个坑：

- `kv_len` 必须是 32 的倍数且 ≥ `seq_pad`（18 → 64），queries 被当作 cache 的最后几行。
- 18 有效行必须用 **graph API 的 extent**（`valid=18, kv_valid=18`）。standalone kernel
  没有 dispatch 参数，bounds 在编译期烧死为默认的 64，`run_test` 因此无法判定 18 行用例
  （`archive/npu/scripts/npu_mha_bounds.py` 记录了失败路径）。全 64 行窗口的数值已通过。

两个环境坑（都踩过）：

- 宿主必须先 `prlimit --memlock=unlimited`，否则 XRT 打开设备时 `mmap(64 MB)` 返回 EAGAIN。
- 现有 `sv-npu` 服务占着 hw_context 时，IRON 建上下文会 `CREATE_HWCTX err=-22`；跑 NPU 前先停服务。

## 移植进展

| 步骤 | 结果 |
|---|---|
| numpy 实现整段 encoder | 与 ONNX `enc` **cos=1.0000000，max_abs=0**（`archive/python/np_ref.py`） |
| 单层 IRON graph（第 1 层） | 与 numpy **cos=0.999996**，max_abs 11.5 / ref_rms 113.6，**19–24 ms/层** |
| 49 层整图（第 0 层 host） | cos=0.998656，**~950 ms/窗口** |
| 端到端（`stream_npu.py`） | 文本与 `stream_ref.py` 一致，898 ms/窗口（RTF≈1.5） |

### 从图里挖出来的两个关键语义

1. **注意力用原始 `v`，不是 FSMN 之后的 `v2`**。FSMN 只是残差分支：
   `a = linear_out(attn(q,k,v)) + (v + fsmn(v))`。一开始用 `attn(q,k,v2)`，
   全网络 cos 只有 0.1；改正后 numpy 与 ONNX 完全一致。
2. **残差加在上一层输出上，第 0 层没有残差**（输入 560 维，输出 512 维，加不了）：
   第 0 层 `x' = attn_part + fsmn_part`，之后每层 `x' = x + attn_part + fsmn_part`。

### IRON 行约定（实测，脚本 `npu_mha_layout.py`）

`seq_len=18, kv_len=64` 时 kernel 读 **前 18 行**，与 `reference()` 一致；
不需要 `valid/kv_valid`（那两个是 extent，只能在 graph 里由 handle 绑定，不能当构造参数传）。
`num_pipelines` 必须是 1（64 行不够 4 条流水线各 64 行）。
输入 64 行里只有前 18 行是真实帧，k/v 用常量 mask 把 18 行之后清零，
避免 FSMN 与注意力看到伪数据；第 0 层留在 host（563 维 GEMM 需补到 576）。

### 端到端结果

```
$ ./archive/npu/run_npu.sh archive/npu/scripts/stream_npu.py data/0.wav
昨天是mondaytodayis零八二thedayaftertomorrow是星期三
windows=17 npu_total=15.27s npu_per_window=898ms

$ ./archive/npu/run_npu.sh archive/npu/scripts/stream_npu.py data/1.wav
好这是第一种第二种叫呃与alwaysos什么意思啊
windows=9 npu_total=8.23s npu_per_window=914ms
```

两条音频的 NPU 结果与 `archive/python/stream_ref.py`（纯 onnxruntime）逐字一致
（sherpa python 的基线会把最后一块丢掉，因为没有设 `is_final`）。

**性能结论**：898 ms 处理 600 ms 音频，RTF≈1.5，还不能算实时。瓶颈是 dispatch 数：
每层约 19 次算子调用 × 49 层 ≈ 930 次，每次约 1.1 ms，而单次 GEMM 的计算只要 0.1 ms。
`full_elf=False`（NPU1 不支持整图单次派发），所以只能靠减少算子数/融合 kernel。

## 性能：瓶颈是每次派发的固定成本

每层算子实测（`npu_op_times.py`，64 行分配）：

| 算子 | 单次 |
|---|---|
| LayerNorm 64×512 | 0.208 ms |
| GEMM 64×512×1536 / 512×512 / 512×2048 / 2048×512 | 0.32 / 0.24 / 0.62 / 0.27 ms |
| MHA 4×128（18 行） | 0.373 ms |
| dwconv11 74×512 | 0.311 ms |

一层合计 **≈2.7 ms**，49 层 132 ms；实际每窗口 850–900 ms → **~85% 是派发开销**。
`can_dispatch_full_elf()` 只在 AIE2p 为真，NPU1 每个算子一次派发。

### 窗口扫描：同样的调用时间，音频越多越划算

`stream_npu.py --sweep`（8 帧上下文 + N 帧新音频，帧长 60 ms），`data/0.wav`：

| 新帧 | 窗口 | 每次调用 | RTF | 文本 |
|---|---|---|---|---|
| 10 | 0.60 s | 854 ms | 1.447 | 昨天是mondaytodayis零八二thedayaftertomorrow是星期三 |
| 20 | 1.20 s | 796 ms | **0.714** | 昨天是mondaytodaydayis零零八二thedayaftertomorrow是星期 |
| 56 | 3.36 s | 599 ms | **0.179** | 昨天是mondaytodaydayis礼拜二thedayaftertomorrow是星期三 |

- 调用时间几乎不变，音频却从 0.6 s 涨到 3.36 s：派发是常数，摊薄靠窗口。
- 质量是**两面**的（`data/1.wav`）：
  - 10 帧：`好这是第一种第二种叫呃与alwaysos什么意思啊`（正确）
  - 20 帧：`这是第一种第二种叫呃与oos什么意思啊`（丢首字、`always` 变 `oos`）
  - 56 帧：`这是第一种第二种叫呃与alwaysalwayss什么意思`（重复 `always`、丢尾字）
- 原因：模型只在 18 帧窗口（8 上下文 + 10 新帧）上训练过，attention 在窗口内是全连接、
  没有 chunk mask；喂 28/64 帧是分布外，吞吐换来的准确率损失不可控。
- 0 号音频上 3.36 s 窗口把「礼拜二」改对了，但 1 号音频同时出现重复词——
  样本太少，不能下结论；要上大窗口得重新训练/微调，或实现 chunk mask。
- alpha 清零必须是「前 5 帧 + 后 3 帧」；只清前 8 会让窗口右缘的不完整帧被提前解码
  （曾把基线文本打坏）。

结论：NPU 走**批量窗口**是可行的（1.2 s 窗口 RTF 0.71，3.36 s 窗口 RTF 0.18）；
600 ms 窗口因为每秒需要 1667 次派发（NPU 上限约 1200 次/s）而必然超时。

## 与 CPU 的对照

同一模型、同一台机器：

| 路径 | 每 600 ms 窗口 | RTF | 说明 |
|---|---|---|---|
| sherpa-onnx CPU（onnxruntime，4 线程） | **~35 ms** | **0.058** | 10.1 s 音频解码 0.58 s |
| 本移植：NPU 49 层 + host 首层/CIF/decoder | 849 ms | 1.4 | 文本与 CPU 完全一致 |
| numpy fp32 参考（BLAS） | ~800 ms | 1.3 | 纯 Python 开销 |

NPU 路径慢 24 倍，原因不是实现错误：

- 每层实测算力只有 2.7 ms（LN 0.2 / GEMM 0.24–0.62 / MHA 0.37 / conv 0.31），
  49 层合计 132 ms；其余 ~700 ms 是每步派发。
- `can_dispatch_full_elf()` 只在 AIE2p（XDNA2）为真；NPU1 每个算子一次派发。
- 把 LN 的 gamma/beta 折进下一层 GEMM（LN 从 3 次派发降到 1 次，含去掉 k mask）
  实测只快 5%（898 → 849 ms）——瓶颈是**算子类型切换**，不是单个算子数量。
  按此模型，即使再做 LN+残差融合（少 2–3 次切换/层），乐观也只到 ~720–750 ms。

结论：**实时字幕请用 CPU**（RTF 0.06，占用约 0.2 核）；NPU 版本保留为参考实现，
除非将来有融合 kernel 或 XDNA2。

## 下一步（未做）

1. 用 graph API 把 `valid=18 / kv_valid=18` 绑到 MHA，对齐 `data/ref0.npz`。
2. 把 50 层写成 IRON graph（第一阶段可以逐层 host 往返，先要正确性）。
3. 接入 `stream_ref.py` 的窗口/CMVN/PE/CIF 逻辑，与 onnxruntime 逐窗口比对。
4. decoder 先 host；之后再决定是否上 NPU。

## 归档时的移动

- `scripts/` → `archive/npu/scripts/`（`run_npu.sh` 的示例路径、容器内 `/p/...` 路径已同步）
- `models/paraformer_weights.npz` → `archive/npu/models/`
- `.pylibs/` → `archive/npu/.pylibs/`
- 容器内路径：权重 `/p/archive/npu/models/...`，Python 参考模块 `/p/archive/python`。
