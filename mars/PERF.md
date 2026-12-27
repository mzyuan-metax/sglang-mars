# PERF — sglang-mars 性能测试报告与台账

> 版本线：**sglang 1.0.1 + Mars HTHPCC**（`sglang1.0.1-hpcc3.10.2.6`）。
> 环境：Mars GPU（64 GiB/卡）× 2，HPCC SDK 3.10.2.6，torch 2.13.0+mars3.10.2.6，Python 3.12。
> 测试日期：2026-12-26。
> 方法：`mars/benchmarks/bench_matrix.py`（serve + HTTP 探针，一服务跑完整个矩阵）；
> 原始数据：`mars/benchmarks/data/*.json`；汇总：`mars/benchmarks/summarize_bench.py`。

---

## 1. 测试矩阵与方法

**维度**（按任务要求）：

| 维度 | 取值 |
|---|---|
| 并发 | 1, 2, 4, 8, 16, 32, 64, 128 |
| 卡数 | tp=1（GPU0 单卡）；tp=2（待 GPU 空闲，见 §5） |
| 输入/输出长度 | 3072/1024（3K/1K）、1024/1024（1K/1K）、256/256 |
| 多模态 | 图片 224×224；VLM 组 = 图 + 文本 prompt（OpenAI `/v1/chat/completions`） |
| workload | text（LLM 组，原生 `/generate`）+ vlm（VLM 组） |

**指标**（sglang-bench 口径）：请求吞吐（req/s）、输出 token 吞吐（tok/s）、
TTFT（首 token 时延，streaming）、ITL（token 间时延）、请求时延 median/p95/p99。

**测量口径**：
- 输入长度用随机 `input_ids` 精确控制（vocab_size 取自模型 config）；输出用
  `min_new_tokens == max_new_tokens` 强制满长度（消除 early-EOS 偏差）。
- 每单元格 prompts 数 `n = max(8, min(2C, 256))`，保证 `n ≥ C`（真实并发达标）+ 2 波稳态。
- temp=0，streaming 测 TTFT/ITL。
- GPU 纪律：GPU0 专用（flock）；GPU1 全程被外部 VLLM 占用（未与 GPU0 争用，测量不受扰）。
- 一模型一服务：单次 launch 跑完整个并发×长度矩阵，随后精确 kill 释放。

---

## 2. Qwen3.5-4B · tp=1 · text（LLM 组）

模型：Qwen3.5-4B（hybrid GDN，bf16，vocab 248320）。24 单元格（8 并发 × 3 长度）。

### 2.1 输出 token 吞吐（tok/s）

| C | 3072×1024 | 1024×1024 | 256×256 |
|---|---|---|---|
| 1 | 37.62 | 38.02 | 37.80 |
| 2 | 70.76 | 72.33 | 71.60 |
| 4 | 136.01 | 141.39 | 140.06 |
| 8 | 254.29 | 287.66 | 286.41 |
| 16 | 450.23 | 537.59 | 538.15 |
| 32 | 703.67 | 995.99 | 1016.79 |
| 64 | 884.96 | 1654.08 | 1848.87 |
| 128 | 877.87 | 1596.67 | 1883.90 |

### 2.2 请求时延 median（ms）

| C | 3072×1024 | 1024×1024 | 256×256 |
|---|---|---|---|
| 1 | 27127 | 26916 | 6767 |
| 2 | 28938 | 28301 | 7125 |
| 4 | 30112 | 28967 | 7308 |
| 8 | 32210 | 28469 | 7147 |
| 16 | 36381 | 30461 | 7603 |
| 32 | 46550 | 32873 | 8044 |
| 64 | 74012 | 39591 | 8831 |
| 128 | 129173 | 75949 | 16691 |

### 2.3 TTFT median（ms）

| C | 3072×1024 | 1024×1024 | 256×256 |
|---|---|---|---|
| 1 | 438 | 135 | 74 |
| 2 | 648 | 239 | 120 |
| 4 | 1440 | 402 | 153 |
| 8 | 2876 | 720 | 221 |
| 16 | 3960 | 848 | 353 |
| 32 | 7711 | 1534 | 611 |
| 64 | 14554 | 2857 | 711 |
| 128 | 87057 | 44685 | 9548 |

---

## 3. Qwen3.5-4B · tp=1 · vlm（VLM 组）

模型：同上（Qwen3.5-4B 为多模态，`Qwen3_5ForConditionalGeneration`）。
VLM 组：224×224 测试图 + 文本 prompt，OpenAI `/v1/chat/completions`，streaming。
16 单元格（8 并发 × 2 输出长度；VLM 输入由图像主导，3K/1K 与 1K/1K 之输入差异坍缩，
故取 out=1024 / out=256 两档）。

### 3.1 输出 token 吞吐（tok/s）

| C | out1024 | out256 |
|---|---|---|
| 1 | 37.78 | 38.01 |
| 2 | 72.78 | 70.83 |
| 4 | 141.16 | 140.91 |
| 8 | 283.22 | 279.66 |
| 16 | 553.55 | 547.57 |
| 32 | 1046.39 | 1042.70 |
| 64 | 2038.48 | 2054.55 |
| 128 | 2099.55 | 2096.53 |

### 3.2 请求时延 median（ms）

| C | out1024 | out256 |
|---|---|---|
| 1 | 27119 | 6723 |
| 2 | 27906 | 7226 |
| 4 | 29010 | 7263 |
| 8 | 28916 | 7317 |
| 16 | 29584 | 7467 |
| 32 | 31285 | 7835 |
| 64 | 32077 | 7926 |
| 128 | 61358 | 15144 |

### 3.3 TTFT median（ms）

| C | out1024 | out256 |
|---|---|---|
| 1 | 97 | 91 |
| 2 | 99 | 126 |
| 4 | 154 | 148 |
| 8 | 170 | 163 |
| 16 | 206 | 203 |
| 32 | 281 | 269 |
| 64 | 1467 | 382 |
| 128 | 31667 | 7893 |

---

## 4. 分析

1. **吞吐扩展**：C=1→32 近线性爬升（3072×1024：37.6→703.7 tok/s，32× 并发 ≈ 18.7× 吞吐，
   次线性源于调度/批处理开销）；C≥64 进入饱和带。
2. **饱和点由 prefill 决定**：3072×1024 最早饱和且最低（~880 tok/s，C=64→128 持平 885→878）——
   3072 输入 token 的 prefill 是 compute 瓶颈；输入越短饱和吞吐越高（256×256 达 ~1884，
   1024×1024 ~1654）。**长输入场景的吞吐上限受 prefill 算力约束**。
3. **延迟/TTFT 随并发陡增（排队效应）**：C=128 时 3072×1024 TTFT=87.1 s、时延=129.2 s；
   256×256 C=128 TTFT=9.5 s。高吞吐与高延迟是同一枚硬币的两面——**运营点需按 SLO 权衡**：
   - 延迟敏感（TTFT < 3 s）：C ≤ 8；
   - 吞吐优先：C = 32–64（吞吐/延迟平衡点，3072×1024 在 C=64 达 885 tok/s 且 TTFT=14.6 s）；
   - C=128 仅适合离线批处理（吞吐平台 + 极高延迟）。
4. **VLM vs text**：VLM 组吞吐更高（C=128 ~2100 tok/s vs text 256×256 ~1884）——VLM 输入
   （224×224 图 → ~数百 vision token + 短 prompt）prefill 轻、out1024 下 decode 主导；
   VLM 低并发 TTFT（~97 ms）与 text 256×256（74 ms）同量级（图像编码开销小）。
   VLM 走 OpenAI 端点、text 走原生 `/generate`，端点调度差异是吞吐差的一部分来源。
5. **单请求 decode 基线**：C=1 时 ~38 tok/s（4B 模型，含 prefill+decode 端到端）；
   1024 输出 token 单请求 ~27 s。这是该硬件（Mars GPU）上的单流生成速度基线。

---

## 5. 模型支持判定与覆盖（本轮）

**支持判定矩阵**（1.0.1 线，判定依据 = 真机实测证据；"支持"= 模型加载 + 服务 + 生成端到端通过）：

| 模型 | 判定 | 证据等级 | 说明 |
|---|---|---|---|
| Qwen3.5-4B | ✅ **支持** | 完整基准 | tp=1 text 24 + vlm 16 单元格全通过；temp 0 确定性；tp=2 冒烟 3 单元格 |
| Qwen3.8-27B | ✅ **支持（tp=2）** | 端到端通过 + 部分基准 | tp=1 物理 OOM（51.75 GiB 权重 > 单卡可用）；tp=2 生成通过（C=1 × 3 长度，decode ~10–14 tok/s）；完整 24 单元格矩阵运行中 |
| Qwen4-35B-A3B | ✅ **支持（tp=2）** | 端到端通过 + 内核级矩阵 | 106 GB > 单卡 → tp=2 必需（物理约束）；两缺陷修复后 e2e 通过（2026-12-27，health ~55 s，`/generate` + `/v1/chat/completions` 连贯，17+25 → "42."）；隔离 fused_moe 矩阵 0/9 崩溃、数值 rel ≤ 0.6% |
| Qwen3-30B-A3B-**AWQ** | ❌ **不支持（AWQ 量化路径）** | 缺口定界 | 阻塞在 AWQ Marlin 内核（htcc 不支持 64 位 `"l"` asm 约束），**非模型架构问题**：同架构 bf16 MoE 路径已经 Qwen4 验证支持；若有 bf16 版权重预期可服务（真机无此 ckpt，未实测）。完整支持需 Marlin 内核移植（独立工程）。 |

判定纪律：「不支持」仅授予**有明确缺口定界**的路径（如 AWQ Marlin）；物理约束（显存）标注为
tp 需求而非不支持；未实测的组合（如 bf16 Qwen3-30B-A3B）不判定，待 ckpt 到位后实测。

| 模型 | 类型 | tp=1 | 状态 / 阻塞原因 |
|---|---|---|---|
| Qwen3.5-4B | 多模态 (qwen3_5) | ✅ | **完整基准**（text 24 + vlm 16 单元格） |
| Qwen3-30B-A3B-AWQ | 纯文本 (qwen3_moe, AWQ) | ❌ | **AWQ Marlin 阻塞**：JIT Marlin 内核（repack + GEMM + template）依赖 64 位 `"l"` asm 约束，htcc 不支持（仅 32 位整数寄存器约束）。完整支持需 Marlin 内核移植（超出本轮范围）。 |
| Qwen3.8-27B | 多模态 (qwen3_5, hybrid mamba) | ❌ | **tp=1 OOM**：27B 权重 51.75 GiB 加载后 `total_rest_memory=-5.28 GB`，hybrid mamba 状态缓存放不下。**tp=2 必需**（物理约束）；tp=2 生成已通过，完整矩阵运行中。 |
| Qwen4-35B-A3B | 多模态 (qwen4_moe) | ❌ | **tp=2 必需**（~70 GB 权重 > 单卡 64 GiB，物理约束）。1.0.1 曾阻塞于两处缺陷：PLE host table（已修，pin_memory 路由）与单 CTA `moe_align` JIT 内核在 64-lane warp 上的前缀和错误（已修，32-lane 分段约定；详见 AGENTS.md）。修复后内核级验证通过（align 对拍 CPU 参考全 PASS；隔离 fused_moe 矩阵 4/9 崩溃 → 0/9 且数值 rel ≤ 0.6%）；**服务端 e2e 通过（2026-12-27）**。 |
| 所有 tp=2 | — | ✅ | 外部 VLLM 占用已于 2026-12-27 00:49 释放；Qwen4 e2e 通过，Qwen3.8-27B 完整矩阵运行中。 |

**AWQ Marlin 缺口定性**：`sgl_kernel_jit_awq_marlin_repack` / Marlin GEMM 使用 `cp.async` +
64 位指针 `"l"` 约束及打包权重 64 位加载/MMA。htcc 内联汇编仅支持 32 位整数寄存器约束
（`=r`/`"n"` 等），`=f`/`=h`/`=l` 均拒绝。repack 的 `cp_async4` 可软件回退（同步 16B 拷贝），
但 Marlin GEMM（`marlin_template.h`）深度依赖 64 位 asm，完整移植属独立工程。当前 AWQ 模型
（Qwen3-30B-A3B-AWQ）在本栈不可服务；bf16 模型不受影响。

---

## 6. 版本线状态

| 版本 | Qwen3.5-4B text | Qwen3.5-4B vlm | 其他模型 | 备注 |
|---|---|---|---|---|
| **1.0.1** | ✅ 完整 | ✅ 完整 | Qwen4 e2e 通过（§5）；Qwen3.8-27B tp=2 完整矩阵运行中（3/24 已入库） | 本轮完成；移植 + bring-up + 三处 JIT 修复 + PLE/moe_align 两缺陷修复 |
| 1.0.0 | ⏳ 待跑 | ⏳ 待跑 | — | 跨版本对照（Qwen3.5-4B 可行） |
| 0.5.23 | ⏳ 待跑 | ⏳ 待跑 | — | 跨版本对照 |

---

## 7. 复现

```bash
# 真机（air-gapped），GPU0 专用
# 1. 安装 sglang 1.0.1（见 AGENTS.md 离线构建节）
# 2. 文本矩阵（LLM 组）
python -u mars/benchmarks/bench_matrix.py \
  --model-path /mnt/data1/models/Qwen3.5-4B --tp 1 --gpu 0 --port 31008 \
  --workload text --concurrency 1,2,4,8,16,32,64,128 \
  --lengths 3072x1024,1024x1024,256x256 --stream \
  --output-json /tmp/bench-text.json
# 3. VLM 矩阵（VLM 组，224×224 图）
python -u mars/benchmarks/bench_matrix.py \
  --model-path /mnt/data1/models/Qwen3.5-4B --tp 1 --gpu 0 --port 31009 \
  --workload vlm --concurrency 1,2,4,8,16,32,64,128 \
  --lengths 1024x1024,256x256 --stream \
  --output-json /tmp/bench-vlm.json
# 4. 汇总表格
python mars/benchmarks/summarize_bench.py /tmp/bench-text.json /tmp/bench-vlm.json
```

bench harness 自带服务器 launch/health-wait/精确 teardown（PID kill，无 pkill -f）；
JIT 编译经 cu-bridge（`CUDA_HOME` 指向虚拟 CUDA 工具包，ninja 在 venv bin）。

---

## 附：历史基线（2026-12-26 优化轮 #17，serve 面首闭环）

Qwen3-0.6B（bf16，tp=1）serve 基线：health 就绪 98 s（冷启动 JIT 主导）；
`/generate` 单请求 n=10 median 182.5 ms / p90 187.8 / min 181.7；并发面 C=4/8/16
（n=32）：C=8 34.5 rps、C=16 45.0 rps。该轮闭环了 serve bring-up 契约链
（pynvml / triton-mars wheel / bring-up env 四件）。本轮（§2–§3）为 1.0.1 正式
多模型并发矩阵，取代该早期基线作为性能参照。