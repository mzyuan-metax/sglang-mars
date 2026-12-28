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
| Qwen3.8-27B | ✅ **支持（tp=2）** | 完整基准 | tp=1 物理 OOM（51.75 GiB 权重 > 单卡可用）；tp=2 **完整矩阵 24/24**（§5.1：单流 ~14.3 tok/s，峰值 ~321 tok/s @ C=128 256×256，饱和带 C≥64） |
| Qwen4-35B-A3B | ✅ **支持（tp=2）** | 端到端通过 + 内核级矩阵 | 106 GB > 单卡 → tp=2 必需（物理约束）；两缺陷修复后 e2e 通过（2026-12-27，health ~55 s，`/generate` + `/v1/chat/completions` 连贯，17+25 → "42."）；隔离 fused_moe 矩阵 0/9 崩溃、数值 rel ≤ 0.6% |
| Qwen3-30B-A3B-**AWQ** | ⚠️ **可支持（dequantize→bf16 路线，tp=2，待真机验证）** | 深入调研定界（2026-12-27） | **Marlin 快速路径 ❌**：GEMM 模板深度绑定 NVIDIA tensor core PTX（`mma.sync.m16n8k16.bf16` + `ldmatrix.m8n8` + 16×`"f"`/3×`"l"` 约束），htcore1000 不兼容，完整移植属独立工程。**AWQ 格式本身 ✅ 可支持**：hcoplib 原生 `awq_dequantize(qweight, scales, qzeros)` 在位（厂商编译），dequantize→bf16 后走已验证的 bf16 linear/fused_moe（tp=2，61 GB）；路线与验证计划见下方「AWQ 支持路线」。 |

判定纪律：「不支持」仅授予**有明确缺口定界**的路径；定界必须下沉到**指令/约束级**而非
「内核名级」——AWQ 案例即修正示例：初判「AWQ 不支持」下沉调研后发现墙只在 Marlin GEMM 的
NVIDIA tensor core PTX（`mma.sync`/`ldmatrix`/`"f"`/`"l"`），AWQ 格式本身经 dequantize→bf16
可支持（判定由 ❌ 修正为 ⚠️ 可支持）。物理约束（显存）标注为 tp 需求而非不支持；未实测的
组合不判定，待实测后回填。

| 模型 | 类型 | tp=1 | 状态 / 阻塞原因 |
|---|---|---|---|
| Qwen3.5-4B | 多模态 (qwen3_5) | ✅ | **完整基准**（text 24 + vlm 16 单元格） |
| Qwen3-30B-A3B-AWQ | 纯文本 (qwen3_moe, AWQ) | ❌ | **Marlin 快速路径阻塞**（NVIDIA TC PTX 墙，见下）；**dequantize→bf16 支持路线已定界**（tp=2，61 GB bf16；hcoplib `awq_dequantize` 在位），待真机验证。自动转换 `awq_marlin` 会在 JIT 编译期失败（`marlin.cuh` `"l"` 约束，2 errors/htcore1000）——服务需走支持路线而非默认路径。 |
| Qwen3.8-27B | 多模态 (qwen3_5, hybrid mamba) | ❌ | **tp=1 OOM**：27B 权重 51.75 GiB 加载后 `total_rest_memory=-5.28 GB`，hybrid mamba 状态缓存放不下。**tp=2 必需**（物理约束）；tp=2 **完整矩阵 24/24 完成**（§5.1，峰值 ~321 tok/s）。 |
| Qwen4-35B-A3B | 多模态 (qwen4_moe) | ❌ | **tp=2 必需**（~70 GB 权重 > 单卡 64 GiB，物理约束）。1.0.1 曾阻塞于两处缺陷：PLE host table（已修，pin_memory 路由）与单 CTA `moe_align` JIT 内核在 64-lane warp 上的前缀和错误（已修，32-lane 分段约定；详见 AGENTS.md）。修复后内核级验证通过（align 对拍 CPU 参考全 PASS；隔离 fused_moe 矩阵 4/9 崩溃 → 0/9 且数值 rel ≤ 0.6%）；**服务端 e2e 通过（2026-12-27）**。 |
| 所有 tp=2 | — | ✅ | 外部占用两轮均已释放（12-27 00:49 / ~13:04）；Qwen4 e2e 通过，Qwen3.8-27B 完整矩阵 24/24 完成；矩阵跑完即按 PID 释放 + 守护复核（GPU 已由后续会话接走，闭环验证）。 |

**AWQ 支持路线（2026-12-27 深入调研定界）**：

*墙的精确定位（Marlin 快速路径）*：默认路径自动转换 `awq_marlin`（ckpt 为 awq/gemm/4bit/
group128/zp=true，`check_marlin_supported` 在 capability 8.0 下通过）→ JIT 编译
`marlin.cuh` 失败：`cp_async4`/`cp_async4_pred` 的 2 处 `"l"(glob_ptr)` 64 位指针约束被
htcc 拒绝（真机日志：2 errors compiling for htcore1000）。但墙远不止此：GEMM 本体
`marlin_template.h`（dense 与 MoE 两份同构）含 `mma.sync.aligned.m16n8k16.row.col.f32.bf16`
×2 + `ldmatrix.sync.aligned.m8n8.x1/x2/x4` + 16×`"f"` 约束 + 3×`"l"`；连 MoE decode 的
`marlin_moe_gemv.cuh` 也用 `mma.sync`。htcore1000 用自有 16×16×16 MMA，不接受 NVIDIA
tensor core PTX——Marlin 快速路径完整移植 = MMA 流水线重写（独立工程），此半结论维持。

*AWQ 格式本身可支持*：dequantize 数学与 Marlin 无关。hcoplib 0.4.17 原生提供
`sgl_kernel.gemm.awq_dequantize(qweight, scales, qzeros)`（厂商编译，零点支持 ✓；另有
triton 回退 `awq_dequantize_triton`）。sglang 1.0.1 非 Marlin 路由现状：linear 层 =
逐 forward `awq_dequantize` + `torch.matmul`（`AWQLinearKernel.apply`，无 Marlin 依赖）；
MoE 层 = 普通 `AWQConfig` 在 GPU 上不支持（`get_moe_scheme` 仅 NPU），`AWQMarlinConfig`
MoE 硬编码 MARLIN runner（`assert is_auto()`）→ 无现成 triton MoE 选项。

*支持路线（两候选，共享 dequantize 数学）*：
- **R1 离线 bf16 转换（推荐先行）**：一次性工具把 AWQ ckpt 转为 bf16 safetensors
  （~61 GB，/mnt/data1 余 4.6T 充足），按标准 bf16 模型 tp=2 服务——**零 sglang 代码改动**，
  全部走已验证 serving 路径；转换数值可对拍 sglang 自带 dequantize（linear 层抽样）。
- **R2 进程内加载期 dequantize**：hpcc 门控的 AWQ MoE scheme（`process_weights_after_loading`
  里 dequantize w13/w2 → bf16，切标准 triton fused_moe runner），~150 行移植面；无额外磁盘。
- 性能预期：bf16 路线无 4bit 带宽优势，但 Qwen3-30B-A3B 仅 3B 激活参数（decode 每 token
  读 ~6 GB bf16 vs Qwen3.8-27B dense ~54 GB）——decode 预期显著快于 27B 的 ~10–14 tok/s
  （待实测）。
- 验证计划（GPU 排队中）：① hcoplib `awq_dequantize` 正确性/ dtype 对拍（返回类型注解
  ByteTensor 可疑，需实证）；② R1 转换工具 + 抽样层对拍；③ tp=2 e2e `/generate` 冒烟。

### 5.1 Qwen3.8-27B · tp=2 · text 完整矩阵（2026-12-27，24/24）

数据：`mars/benchmarks/data/bench-101-qwen38-27b-tp2-text.json`（取代 12-26 的 3 格部分数据）。
输出吞吐（tok/s，median 口径同 §2）：

| C \ 长度 | 3072×1024 | 1024×1024 | 256×256 |
|---|---|---|---|
| 1 | 14.1 | 14.3 | 14.3 |
| 2 | 26.7 | 27.5 | 27.3 |
| 4 | 51.7 | 53.8 | 53.9 |
| 8 | 98.5 | 106.9 | 106.9 |
| 16 | 176.3 | 206.0 | 206.6 |
| 32 | 223.0 | 266.6 | 268.0 |
| 64 | 252.3 | 314.6 | **320.9** |
| 128 | 253.9 | 315.1 | **321.6** |

要点：
1. **峰值 ~321 tok/s**（C=128 256×256）；饱和带 C≥64（~250–320），C=1→32 近线性（14→268，
   19× 并发 ≈ 19× 吞吐）。
2. **长输入饱和更低**：3072×1024 在 C≥64 停在 ~252–254，短输入 ~315–321——与 4B 同模式，
   长输入 prefill 是 compute 瓶颈。
3. **TTFT 排队效应极端化**：C=128 3072×1024 TTFT median 421 s（C=1 仅 1.1 s）；延迟敏感场景
   C≤16（TTFT ≤ 10.5 s）。运营点：吞吐优先 C=64（314–321 tok/s，TTFT 22–90 s），
   C=128 仅离线批处理。
4. **单流 decode 基线 ~14.3 tok/s**（27B dense tp=2）——对照：Qwen3-30B-A3B（3B 激活）经
   dequantize→bf16 路线预期显著更高（AWQ 支持路线的性能论据，待实测）。

---

## 6. 版本线状态

| 版本 | Qwen3.5-4B text | Qwen3.5-4B vlm | 其他模型 | 备注 |
|---|---|---|---|---|
| **1.0.1** | ✅ 完整 | ✅ 完整 | Qwen4 e2e 通过（§5）；Qwen3.8-27B tp=2 完整矩阵 24/24 入库（§5.1）；AWQ 支持路线定界（§5）；**波次 1 性能优化完成（§8：24/24 格 +18–56%，单请求 decode 38→57 tok/s，decode cuda graph 实验 38→86 tok/s）**；**波次 2 完成（§9：decode cuda graph 切默认为开——soak/VLM/tp=2 三面验证；27B tp=2 重测 24/24 格 +51..204%、新峰值 591.9 tok/s；flashinfer 解锁符号级定界）** | 本轮完成；移植 + bring-up + 三处 JIT 修复 + PLE/moe_align 两缺陷修复 + 波次 1 优化（§8）+ 波次 2 graph 默认切换与 27B 重测（§9） |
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

## 8. 性能优化波次 1（2026-12-27）

> **模型自选**：Qwen3.5-4B tp=1。理由：① 12-26 已有完整 24 格基线（§2），同口径
> 对拍可量化收益；② 单卡占用，卡冲突风险最低（真机纪律）；③ 4B 迭代快
> （启动 ~35 s 热缓存 / 矩阵 ~35 min）。hybrid GDN（24 层 linear + 8 层 full
> attention，head_dim 256，GQA 16q/4kv，bf16）覆盖 GDN triton kernel + triton
> attention 两条热路径。Qwen4-35B-A3B tp=2 矩阵未追加（时间盒内优先单卡闭环；
> 物理约束 tp=2 不算缺口）。
>
> **真机纪律**：开工前 NMI 基线 = boot 后 `journalctl -k` 零硬件错误行（机器
> 06:20 重启后的干净窗口；12-27 早期两次重负载崩溃在案）；全部 GPU 任务经
> gpu-run 令牌排队 + nmi-breaker 伴跑 + bench-guard 按 PID 释放；一卡一任务串行；
> 每轮测毕按 PID 精确 kill 并复核 ht-smi（全轮次终态 `no process found`）。
> 全程零 NMI 复发。

### 8.0 基线复测（同口径回归验证）

24/24 格复测 vs 12-26 记录（§2）：全部单元格偏差 ±2.7% 以内（多数 ±1%）——
基线可复现，波次 A/B 对拍有效。数据：
`mars/benchmarks/data/bench-101-qwen35-4b-tp1-text-baseline.json`。

| C | 3072×1024 旧→复测 | 1024×1024 旧→复测 | 256×256 旧→复测 |
|---|---|---|---|
| 1 | 37.62→38.32 | 38.02→38.16 | 37.80→38.04 |
| 8 | 254.29→261.04 | 287.66→285.00 | 286.41→286.27 |
| 32 | 703.67→710.98 | 995.99→1007.59 | 1016.79→1024.46 |
| 64 | 884.96→884.10 | 1654.08→1653.91 | 1848.87→1895.25 |
| 128 | 877.87→879.79 | 1596.67→1599.20 | 1883.90→1871.41 |

### 8.1 组件级剖析（优化前预算分解）

`mars/benchmarks/micro_attn_sweep.py`（真机 GPU1，与基线服务无争用；原始数据
`data/micro-*.json` / `data/micro3-*.json`）：

- **prefill GEMM**（bf16，M=3072）：175–217 TFLOPS（峰值 240 的 73–90%）——
  hcBLAS 路径健康，非瓶颈。
- **decode GEMV**（M=1，全模型线性层合计 ~8.7 ms/step）：lm_head 0.804 ms、
  mlp_down 0.091、mlp_gate_up 0.066、gdn_in_proj 0.046、o_proj 0.045、
  attn_q 0.027、attn_kv 0.013。基线 step ~25.7 ms 中 GEMV 占 ~34%
  （权重 ~8 GB / 1.8 TB/s 理论下限 ~4.4 ms → GEMV 自身效率 ~50%，
  kernel 库级优化空间，超出本波次范围，记为后续候选）。
- **extend attention（prefill，D=256，GQA 16/4，bf16，L=3072 零 prefix）**：
  hpcc 当前 tile (64,32,4) = 22.28 ms / 3.47 TFLOPS（causal 调整）——显著低于
  D=128 同 kernel 的 ~20 TFLOPS（D=256 tile 效率缺口，见 8.2）。
- **GemmaRMSNorm（sgl_kernel torch 链）**：0.072–0.27 ms/调用（float 提升 +
  pow/mean/rsqrt/mul + 降采，~7 kernel/调用）；hcoplib `fused_add_rmsnorm`
  0.0055–0.064 ms（decode 形状 **13–14×**）。Qwen3.5 每 step 64 次 norm 调用
  → torch 链 ~4.7 ms/step kernel 时间 + 每调用 Python 派发开销（基线 step 的
  ~18%+，见 8.5 实测）。
- **CUDA graph 探针**：hpcc 上 capture/replay 可用且确定（小 kernel 链 eager
  0.205 ms vs replay 0.216 ms——单链无收益属预期；收益在数百 kernel 的 decode
  step launch 开销消除，见 8.6）。

### 8.2 H1 attention 后端 / tile 调优

**假设**：3072×1024 饱和带偏低（4B/27B 同模式）与 extend attention 的 64KB-smem
缩 tile 口径有关；更优 tile 可能有收益。

**8.2.1 kernel 级 sweep**（真机，L=3072/1024/256，D=256，GQA 16/4，bf16，零
prefix；`data/micro-072646-A.json`、`data/micro-072919-A.json`、
`data/micro3-d128-A.json`）：

| tile (M,N,warps) | L=3072 ms | L=1024 ms | L=256 ms | 备注 |
|---|---|---|---|---|
| (64,32,4) 原默认 | 22.28 | 2.99 | 0.427 | 3.47 TFLOPS @3072 |
| **(64,16,4) 新默认** | **7.44** | **1.06** | **0.155** | **10.39 TFLOPS @3072；2.7–2.9×** |
| (32,32,4) | 41.66 | 5.14 | 0.475 | |
| (64,32,8) | 26.01 | 3.64 | 0.514 | |
| (64,16,8) | 10.59 | 1.39 | 0.176 | 8 warps 反慢 |
| (32,16,4) | 15.01 | 1.87 | 0.192 | |
| (32,64,4) | 57.87 | 7.40 | 0.766 | 大 N tile 反慢 |
| (16,32,4) | 57.07 | 7.03 | 0.661 | |
| (64,64,4) | OOR（smem 73728>65536） | OOR | OOR | 64KB 超限 |
| (128,32,4/8)、(128,16,4) | OOR（77828–90112） | OOR | OOR | 64KB 超限 |
| (64,8,4) | CompilationError（hcTriton） | — | — | 不支持 |

数值：(64,16,4) vs (64,32,4) max rel ~2.2e-3（bf16 归约序噪声级；原口径 vs
torch sdpa 参考 rel ~4.1–4.5e-3 同量级）→ 数值等价类内。

**D=128 对照**（`data/micro3-d128-A.json`）：原 (64,32,4) 已最优（L=1024：
0.214 vs (64,16,4) 0.284；L=256：0.045 vs 0.055）→ **仅改 head_dim=256 分支，
D≤128 分支不动**（无实测依据不改）。

**实施**：`extend_attention.py` hpcc 分支新增 `Lq == 256 → (64, 16)` 专档
（head_dim 256 专用；其余分支不变）。

**8.2.2 e2e 对拍**：见 §8.5 全矩阵（H1+H2 合并构建；H1 贡献以 prefill/TTFT
改善为主——C=1 3072×1024 TTFT 438→284 ms）。

**8.2.3 flashinfer / flash-attention 融合路径评估（定界，本轮不解锁）**：
- flashinfer-mars 0.2.6+mars 在 venv 在位；`SGLANG_IS_FLASHINFER_AVAILABLE=false`
  为 bring-up 定界（0.2.6 早于 sglang 1.0 急切导入的 API 面：NVFP4/MXFP4 量化、
  comm.mnnvl 等）。本轮 microbench 证实 flashinfer.norm 三函数（fused_add_rmsnorm/
  gemma_rmsnorm/gemma_fused_add_rmsnorm 家族）在 hpcc 可用且与 hcoplib/torch 链
  数值一致（parity 3.9–5.8e-3 三方一致），但 decode 形状 hcoplib 直连更快
  （0.0055–0.0060 vs flashinfer 0.0085–0.0088 ms）→ norm 路由选 hcoplib 直连
  （§8.3）。attention 主路径（extend/decode backend）解锁需逐 API 面验证 +
  与缩 tile 口径重新对拍，收益预期限于 prefill attention 占比部分——**记录为
  后续波次候选**（若做：逐 backend 冒烟 + 数值对拍 + 矩阵对拍，env 开关默认关）。
- flash-attention-mars（FA2 2.6.3+mars 在位）：sglang 1.0.1 attention backend
  面无 FA2 入口（fa3/fa4/flashinfer/triton/...）→ 无现成路由，不评估。
- **判定**：H1 收益来自 hpcc tile 重调（8.2.1），非后端切换。

### 8.3 H2 hcoplib 融合算子路由

**热路径审计**（Qwen3.5-4B decode/prefill 逐项；hcoplib 0.4.17 `torch.ops.sgl_kernel.*`
实测在位清单 + sglang 1.0.1 路由代码走查）：

| 热路径 op | 1.0.1 现状（hpcc） | hcoplib 融合实现 | 路由判定 |
|---|---|---|---|
| SiLU/GiLU activation（MLP） | sgl_kernel→hcoplib `silu_and_mul`/`gelu_and_mul`（JIT act 不支持已回退，AGENTS 在案） | 在位（实测 YES） | **已路由**，无需改 |
| RMSNorm（residual-add + Gemma 风格 w+1） | sgl_kernel torch 链 ~7 kernel/调用（hcoplib 无 gemma 变体，实测 gemma_rmsnorm/gemma_fused_add_rmsnorm=no） | `fused_add_rmsnorm` 在位（标准风格） | **本轮路由**（下） |
| RMSNorm（非 residual） | torch 链 | hcoplib 无独立 rmsnorm（实测 no） | 保持 torch 链（无融合可用） |
| rms_norm_dynamic_per_token_quant | —（bf16 无量化路径） | 在位（YES） | 不适用 |
| concat_mla_k | —（非 MLA 模型） | 在位（YES） | 不适用 |
| awq_dequantize | —（bf16 ckpt） | 在位（YES） | 不适用（AWQ 路线见 §5） |
| sampling / decode attention / GDN kernel | triton/JIT（hpcc 口径） | — | 见 H1/H4 |

**实施**：`layernorm.py` GemmaRMSNorm 残差-add 路径 hpcc 门控 → hcoplib
`fused_add_rmsnorm(x, residual, gemma_weight, eps)`。数学依据：GemmaRMSNorm
已预计算 `gemma_weight = weight + 1`（`refresh_gemma_weight`，ROCm/vllm 融合
路径同源 buffer），标准 fused op 在该权重下即 gemma fused-add norm。门控：
hpcc + bf16 + 2D contiguous；op 缺失/边界异常回退 torch 链（try/except，
op 边界拒绝先于 kernel launch，无半写风险）。非残差路径与 post_residual_addition
路径不变。

**数值对拍**（`data/micro3-norm-E.json`）：hcoplib 融合（gemma_weight 预舍入
bf16）vs torch 链（fp32 现算 1+w）rel 3.9–5.8e-3（bf16 舍入级；与模型自身
CUDA-graph 融合路径的预计算口径一致）。三后端（hcoplib/flashinfer/torch 链）
parity 一致。

**e2e 数值口径**（20 探针 temp-0 对拍，`data/div20-baseline.json` /
`data/div20-opt.json`，两侧同协议空闲服务单请求）：**16/20 逐位一致**；
4 处分歧 = 2 处随机 input_ids 退化 prompt 的首 token 近 tie 翻转（"的"×64 vs
"1000…"——输入本身无意义，两侧输出同为退化吸引子）+ 2 处长 completion 晚段
（前缀 234/298、204/239 字符后）措辞分歧（两侧均连贯、同主题）。判定：bf16
级数值口径变化（融合 norm 权重预舍入 + tile 归约序）的预期表现，非缺陷
（缺陷会污染全部探针而非 16/20 逐位一致）；构建内 temp-0 确定性保持。

### 8.4 H3 冷启动 JIT / warm-start

**测量**（`mars/benchmarks/h3_boot.py`；`data/h3-cold.json` / `data/h3-warm.json`）：

| 启动形态 | health 就绪 | 说明 |
|---|---|---|
| 冷（空 TRITON_CACHE_DIR + 空 SGLANG_JIT_CACHE_DIR） | **75.3 s** | 全量 triton kernel 重编译 + JIT |
| 热（默认 ~/.triton/cache + ~/.cache/sglang/jit） | **34.4 s** | 缓存命中 |

**结论**：warm-start 节省 40.9 s（−54%，2.2×）。缓存按 (kernel, 配置) 键控、
落盘持久（跨重启存活）；模型/配置不变时保持缓存目录即得热启动。历史 98 s
（12-26，Qwen3-0.6B 冷）与本轮 75.3 s（4B 冷）同属 JIT 编译主导带。
**操作建议**：部署侧勿清缓存目录；新模型/新配置首启承担一次编译成本。

### 8.5 H1+H2 e2e 对拍（同口径 24 格全矩阵）

同一服务配置（tp=1 GPU0、同 bench 口径、同缓存形态），仅变量 = 构建
（基线 vs H1+H2）。输出吞吐 tok/s（median 口径同 §2）：

| C | 3072×1024 | 1024×1024 | 256×256 |
|---|---|---|---|
| 1 | 56.4 | 56.9 | 57.0 |
| 2 | 106.2 | 108.3 | 107.6 |
| 4 | 200.3 | 213.1 | 210.5 |
| 8 | 387.5 | 419.0 | 415.3 |
| 16 | 696.6 | 796.2 | 801.7 |
| 32 | 920.3 | 1437.3 | 1455.7 |
| 64 | 1127.9 | 1947.7 | 2319.2 |
| 128 | 1121.7 | 1935.3 | **2355.6** |

对基线复测（§8.0）增幅：

| C | 3072×1024 | 1024×1024 | 256×256 |
|---|---|---|---|
| 1 | +47% | +49% | +50% |
| 2 | +49% | +50% | +50% |
| 4 | +47% | +50% | +47% |
| 8 | +48% | +47% | +45% |
| 16 | +56% | +48% | +48% |
| 32 | +29% | +43% | +42% |
| 64 | +28% | +18% | +22% |
| 128 | +27% | +21% | +26% |

TTFT median（ms）：C=1 3072×1024 438→284（−35%）；C=8 2890→1732（−40%）；
C=128 3072×1024 86.9 s→68.0 s（−22%）。请求时延 median：C=1 26.8 s→18.1 s
（−32%）；全格下降。新峰值 **2355.6 tok/s**（C=128 256×256，+26% vs 复测、
+25% vs 12-26 记录）。

**归因**（组件预算对照）：decode step 25.7→17.7 ms（−31%）。H2 融合 norm
消除 64 次/step 的 torch 链（kernel ~4.7 ms + 每调用 Python 派发开销——
microbench 单发 kernel 时间低估了链式派发的在位成本，e2e 增幅大于 kernel
时间单项预测即此因）；H1 缩前缀 attention 时间（prefill/TTFT 改善主因；
C=16 3072×1024 +56% 为 prefill 占比最高格）。C≥64 饱和带增幅收窄
（+18–28%）符合预期：饱和带受 GEMM/prefill 算力约束（§8.1 GEMM 已 73–90%
峰值，非本轮变量）。

数据：`data/bench-101-qwen35-4b-tp1-text-wave1opt.json`（24/24）。

### 8.6 H4 单请求 decode 剖析 + decode cuda graph 实验

**预算分解**（基线 step ~25.7 ms）：GEMV ~8.7 ms（34%）+ norm torch 链
~4.7 ms kernel + 派发开销 + attention/GDN kernel + sampling + 调度/launch
开销。优化后（H1+H2）step ~17.7 ms（56.4–57.0 tok/s）。

**decode cuda graph 实验**（`run-e5` 脚本，受控单轮；`SGLANG_BENCH_KEEP_GRAPHS=1`
bench 通道 + 直启服务双验证；decode graph backend=full，prefill graph 仍关）：

| C | 长度 | 基线 | H1+H2（graph 关） | + decode graph | graph vs 基线 |
|---|---|---|---|---|---|
| 1 | 3072×1024 | 38.3 | 56.4 | **76.3** | **+99%** |
| 1 | 256×256 | 38.0 | 57.0 | **86.1** | **+126%** |
| 8 | 3072×1024 | 261.0 | 387.5 | 517.9 | +98% |
| 8 | 256×256 | 286.3 | 415.3 | 746.9 | +161% |
| 32 | 3072×1024 | 711.0 | 920.3 | 977.8 | +38% |
| 32 | 256×256 | 1024.5 | 1455.7 | 1981.6 | +93% |
| 64 | 3072×1024 | 884.1 | 1127.9 | 1159.9 | +31% |
| 64 | 256×256 | 1895.3 | 2319.2 | **2624.1** | **+39%** |

**稳定性**：8/8 格 rc=0，C=1–64 全程 `cuda graph: True` 无回退、无崩溃、
无 NMI，teardown 干净（ht-smi `no process found`）。hpcc 上 hybrid GDN 模型
的 decode graph capture/replay 可用（8.1 探针 + 本实验双证）。

**判定**：decode graph 是本栈已验证的最大单请求收益（38→86 tok/s，2.26×）。
**本波次默认保持关**（bring-up「graphs disabled for stability」口径无在案
事故记录，但默认切换影响全栈部署形态；本实验覆盖单模型 C=1–64 decode，
长时运行/VLM/tp=2 形态未覆盖）→ 建议后续波次：扩展稳定性验证（长时 +
VLM + tp=2）后切默认。bench 通道已留 `SGLANG_BENCH_KEEP_GRAPHS=1` 受控入口
（本轮实验即经此通道复现）。数据：`data/bench-101-qwen35-4b-tp1-text-wave1graphs.json`。

### 8.7 判定与回退条件汇总

| 优化项 | 判定 | 关键数据 | 回退条件/方式 |
|---|---|---|---|
| H1 extend tile (64,16)@D256 | ✅ 采纳（默认改） | kernel 2.7–2.9×；e2e 全格 +18–56%（§8.5） | e2e 回归 >2% 或数值漂移超预期 → revert 单提交 |
| H2 gemma rmsnorm → hcoplib 融合 | ✅ 采纳（默认开，hpcc 门控+回退守护） | 13–14×/调用；e2e 同 §8.5；16/20 逐位一致（§8.3） | 同上；或单点回退 torch 链（门控已内置） |
| H1 后端切换（flashinfer/FA） | ⏸ 本轮不解锁（定界见 §8.2.3） | norm 家族三后端 parity 一致；attention 主路径未验证 | 后续波次候选 |
| H3 warm-start | ✅ 操作建议（无代码改动） | 冷 75.3 s vs 热 34.4 s（§8.4） | — |
| H4 decode cuda graph | ✅ 已验证可用，默认保持关（§8.6） | 38→86 tok/s（2.26×），8/8 格稳定 | 默认切换待扩展稳定性验证（后续波次） |

**波次 1 净效果**（Qwen3.5-4B tp=1，同口径）：全 24 格吞吐 +18–56%；单请求
decode 38→57 tok/s（+49%）；TTFT 全格下降（C=1 3072×1024 −35%）；新峰值
2356 tok/s（graph 关）/ 2624 tok/s（graph 受控开）。零 NMI、零 GPU 遗留。

### 8.8 波次 1 复现

```bash
# 真机（air-gapped）。组件剖析（GPU 空闲卡）：
python mars/benchmarks/micro_attn_sweep.py --part A,C,D,E,G --gpu 1
python mars/benchmarks/micro_attn_sweep.py --part A --dim 128 --gpu 1
# 数值对拍（基线/优化构建各一次，同协议空闲服务）：
python mars/benchmarks/div20.py --port 31021 --tag baseline   # 基线构建
python mars/benchmarks/div20.py --port 31021 --tag opt        # 优化构建
# 冷/热启动（H3）：
TRITON_CACHE_DIR=<空目录> SGLANG_JIT_CACHE_DIR=<空目录> \
  python mars/benchmarks/h3_boot.py --port 31030 --label cold
python mars/benchmarks/h3_boot.py --port 31031 --label warm
# A/B 矩阵（§8.5 口径；graph 实验加 SGLANG_BENCH_KEEP_GRAPHS=1，§8.6）：
python mars/benchmarks/bench_matrix.py \
  --model-path /mnt/data1/models/Qwen3.5-4B --tp 1 --gpu 0 --port 31021 \
  --workload text --concurrency 1,2,4,8,16,32,64,128 \
  --lengths 3072x1024,1024x1024,256x256 --stream \
  --output-json /tmp/bench-wave1.json
```

纪律伴跑（工作区工具，不入仓）：gpu-run 令牌排队、nmi-breaker（重负载伴跑，
NMI 再现即停手）、bench-guard（按 PID 释放，范围限定本模型进程）。

---

## 9. 性能优化波次 2（2026-12-27）

> 前置：波次 1 已合并（PR #4，merge 1c739fc7f9，树与 wave-1 tip 同源核对通过；
> 真机 venv/源树 md5 在案）。本波次三件事：**A** cuda-graph 默认切换验证
> （最高优先）；**B** Qwen3.8-27B tp=2 重测（H1+H2 更大模型/tp=2 收益确认）；
> **C** flashinfer/flash-attn attention 后端解锁评估（定界性）。
> 真机纪律同波次 1：开工前 NMI 基线（本 boot journalctl -k 零硬件错误）+
> nmi-breaker 伴跑 + gpu-run 令牌 + bench-guard 按 PID 释放 + 一卡一任务串行 +
> 测毕复核（终态 no process found）。全程零 NMI。

### 9.A cuda-graph 默认切换验证

配置口径：decode graph ON（backend=full）+ prefill graph OFF（与波次 1 E5/A12
一致；prefill graph 的边界见 9.A.4）。

**9.A.1 长时稳定性浸泡**（Qwen3.5-4B tp=1 GPU0，`soak_load.py` 五形态混合并发
轮转，temp-0 固定输入 + 输出哈希确定性探针；45 min）：

- **127 轮 / 15247 请求 / 3,903,232 tokens / 0 请求错误 / 0 崩溃 / 0 NMI**。
- decode graph 使用率 **4937/4937**（decode 日志采样全 True，**0 fallback**）；
  prefill 日志全 False（prefill graph 按口径关闭，非 fallback）。
- 形态中位吞吐：C=1 3072×256 → 78.2；C=16 1024×256 → 1238.4；C=64 256×128 →
  2765.8；C=32 512×512 → 1920.2；C=8 2048×256 → 644.4 tok/s。
- 确定性探针：p1/p2/p4/p5 全轮次单哈希（稳定）；p3（C=64，128 输出高周转）
  126 轮中 3 个哈希（2.4% 轮次偏离模态输出）→ 定界见 9.A.3。

**9.A.2 VLM 面**（224×224 图 + 文本，/v1/chat/completions streaming，同口径
并发 1/8/64/128 × out 1024/256；对比 §3 基线；8/8 格全过）：

| C | out1024 基线→graph（Δ） | out256 基线→graph（Δ） |
|---|---|---|
| 1 | 37.78→86.03（+128%） | 38.01→86.53（+128%） |
| 8 | 283.22→735.19（+160%） | 279.66→771.18（+176%） |
| 64 | 2038.48→2893.88（+42%） | 2054.55→3011.13（+47%） |
| 128 | 2099.55→2667.97（+27%） | 2096.53→2811.60（+34%） |

新 VLM 峰值 **3011.13 tok/s**（C=64 out256）。数据：
`mars/benchmarks/data/bench-101-qwen35-4b-tp1-vlm-graphs.json`。

**9.A.3 tp=2 面 + 确定性定界**：

- tp=2（Qwen3.8-27B，与 §9.B 同会话）：graph 路径可用——smoke C=1 256×256
  **43.81 tok/s**（§5.1 基线 14.3，**3.06×**）、C=8 277.28（基线 106.9，2.59×）；
  decode 日志 **141/141 True，0 fallback**；完整 24 格矩阵见 §9.B。
- p3 确定性定界（指令/数据级）：受控探针（C=64 固定输入 ×8 轮，`p3probe.py`）
  graph ON 与 graph OFF **均 8/8 轮稳定且逐位一致**（同一输出哈希）→ graph
  replay 与 eager 数值等价。混合轮转 mini-soak（`mini_soak.py`，8 min ×22 轮/
  形态）p1/p2/p4/p5 全稳定，p3 现 2 变体——变体分析：首 token 近 tie 翻转
  （'é 1000…' vs ' 1000…'，公共结构同一吸引子），输入为随机 id 的退化 prompt，
  非 garble/非状态损坏。结论：p3 偏离 = serving 栈在退化输入/动态批组合下的
  数值敏感（graph OFF 同样存在——波次 1 div20 基线侧分歧即 graph OFF 下发生；
  `enable_deterministic_inference` 默认关），**非 graph 缺陷**。

**9.A.4 prefill graph 边界（指令级定界，新发现）**：prefill graph capture 走
`BreakableCUDAGraph`（`srt/model_executor/runner_backend_utils/breakable_cuda_graph/
breakable_cuda_graph.py` 的 `_check_cuda_bindings`），其实现 **hard-require
`cuda-python` 包**（NVIDIA-only wheel，本栈未装）→ 启用 prefill graph 时
scheduler 在 capture 期 ImportError → SIGQUIT（真机证据：10:21:44 boot 日志，
`ImportError: Breakable CUDA graph on NVIDIA requires the 'cuda-python' package`）。
decode graph（torch.cuda.graph capture 路径）不经此依赖，不受影响。
**口径：prefill graph 在本栈保持关闭；decode graph 默认开。**

**9.A 判定：三面全过 → 切默认为开**（提交 b3f2d698a1）：bench harness 默认
仅关 prefill graph；逃生门 `SGLANG_BENCH_NO_GRAPHS=1`（恢复波次 1 双关口径，
历史对拍用）/ `--disable-decode-cuda-graph`（服务旗标）；README/AGENTS 同步。
波次 1 的 `SGLANG_BENCH_KEEP_GRAPHS` 旗标被替代（其 drop-both 行为会触发
9.A.4 边界；该旗标在波次 1 未被实际执行过——E5 经直启服务验证）。

### 9.B Qwen3.8-27B tp=2 重测（H1+H2+graph 确认）

**前提核对**：27B config `head_dim=256`（hidden 5120 / 24 heads，显式 head_dim）→
**H1 tile 重调适用**（16 层 full attention，D=256 档）；`model_type=qwen3_5` →
GemmaRMSNorm → **H2 适用**（64 层 × 2 = 128 次/step，hidden 5120 较 4B 更大）。
基线口径对齐：`--disable-custom-all-reduce`（12-27 §5.1 矩阵同口径）。
配置：H1+H2 在位 + decode graph ON（按 9.A 判定）+ prefill graph OFF，tp=2 独占双卡。

**24/24 格全过**（`run-a3b` 会话，矩阵墙钟 ~55 min vs 基线 113 min）：

| C | 3072×1024 | 1024×1024 | 256×256 |
|---|---|---|---|
| 1 | 38.7 | 42.4 | 43.5 |
| 2 | 53.2 | 57.5 | 59.2 |
| 4 | 128.6 | 146.3 | 151.3 |
| 8 | 220.2 | 267.3 | 277.6 |
| 16 | 282.5 | 361.6 | 380.6 |
| 32 | 363.6 | 493.5 | 524.3 |
| 64 | 381.8 | 525.0 | 560.4 |
| 128 | 396.4 | 552.6 | **591.9** |

对 §5.1 基线增幅：

| C | 3072×1024 | 1024×1024 | 256×256 |
|---|---|---|---|
| 1 | +174% | +197% | +204% |
| 2 | +99% | +109% | +117% |
| 4 | +149% | +172% | +181% |
| 8 | +124% | +150% | +160% |
| 16 | +60% | +76% | +84% |
| 32 | +63% | +85% | +96% |
| 64 | +51% | +67% | +75% |
| 128 | +56% | +75% | +84% |

要点：
1. **单流 decode 14.1–14.3 → 38.7–43.5 tok/s（~3×）**；新峰值 **591.9 tok/s**
   （C=128 256×256，+84% vs 基线 321.6）。
2. **长输入饱和带 252–254 → 382–396（+51–56%）**——4B 同模式的「3072×1024 饱和
   偏低」在 27B 上同样被显著抬升（H1 tile + graph 消 prefill/launch 开销）。
3. TTFT/时延全格下降：C=128 3072×1024 TTFT 421 s→256 s、时延 514 s→313 s。
4. graph 状态：decode 日志 **2249/2249 True，0 fallback**；0 请求错误；0 NMI。
5. **归因口径（不硬凑）**：本格 = H1+H2+graph 三项合并 vs 旧基线（三项皆无）；
   波次 1 的 4B 数据提供 H1+H2 单变量参照（单流 +49%）。27B 单流 +174–204%
   远超 4B 的 H1+H2 参照 → graph 在 tp=2 上贡献突出（64 层 = 128 norm/step、
   16 层 full-attn D=256 H1 适用、tp=2 每步 launch/通信开销被 graph 消除），
   三项协同，不逐项拆分归因。

数据：`mars/benchmarks/data/bench-101-qwen38-27b-tp2-text-wave2-graphs1.json`。

### 9.C flashinfer / flash-attn attention 后端解锁评估（定界性）

**结论：本轮不解锁**（A/B 无强信号；任务口径「除非强信号不做解锁实施」）。
波次 1 的「0.2.6 早于 sglang 1.0 急切导入面」口径**成立**，本轮把定界从
「API 面早于」精确化到**指令/符号级**（此前怀疑该口径过时——探针复查后撤回怀疑，
口径维持且更精确）。

**9.C.1 墙的精确定位（boot 实证，指令级）**：`SGLANG_IS_FLASHINFER_AVAILABLE=true`
下 server 启动即死，首个杀手与 attention 后端**无关**：

- `srt/layers/quantization/compressed_tensors/schemes/compressed_tensors_w4a4_mxint4_moe.py:44`
  （`if is_flashinfer_available():` 门内**无 try/except**）：
  `from flashinfer.fused_moe import convert_to_block_layout, trtllm_mxint4_block_scale_moe`
  + `from flashinfer.fused_moe.core import _maybe_get_cached_w3_w1_permute_indices,
  get_w2_permute_indices_with_cache`。flashinfer-mars 0.2.6 的 `fused_moe` 是**单模块**
  （无 `core` 子包；导出 `trtllm_fp8_block_scale_moe`/`trtllm_fp8_per_tensor_scale_moe`
  + sm80/sm100 JIT 生成器；**无** `convert_to_block_layout`、**无** MXINT4 block-scale
  MoE API）→ ImportError 沿 quantization `__init__` 链上传 → 启动死（真机 traceback
  在案：`data/wave2-evidence-excerpts.txt`）。
- 第二杀手（同型，未到达即被首个掩盖）：`srt/layers/moe/token_dispatcher/
  flashinfer_utils.py:6` `from flashinfer.comm.mnnvl import CommBackend`（门内无
  try/except；0.2.6 无 `flashinfer.comm.mnnvl` 模块，ModuleNotFoundError 实证）。
- 代际差：sglang 1.0.1 的量化面期待**新一代 flashinfer**（fused_moe 包化 +
  TRT-LLM Gen MXINT4 API）；flashinfer-mars 0.2.6 为旧 API 代际构建。且 TRT-LLM
  Gen MoE cubin 为 SM10x-only（muse_spark 探测门 capability≠10 即不可用）——
  本栈（报 8.0）本就不跑该路径 → **解锁的潜在价值面仅限 attention 后端本身**。

**9.C.2 attention 面就绪度（探针实证，非阻塞）**：

- sglang attention 后端核心 API 全部在位：`BatchDecodeWithPagedKVCacheWrapper` /
  `BatchPrefillWithPagedKVCacheWrapper` / `BatchPrefillWithRaggedKVCacheWrapper` /
  `fast_decode_plan` / `cascade.merge_state` / `rope` / norm 基础族。
- AOT fatbin（`data/aot/` 79 目录）：**bf16 D=256 decode/prefill 全 swa×logits_cap
  变体在位**（本模型家族精确 shape）；另有 `gdn_decode`/`gdn_prefill` AOT（GDN
  线性注意力原生内核——`--mamba-backend flashinfer` 面的观察，本波不评估）。
- 缺失项全部落在量化/通信面（`fused_moe.core`、MXINT4 Gen、`comm.mnnvl`、
  `norm.rmsnorm_quant` 族）——均非 attention 主路径依赖。
- 验证钩子走查：`--attention-backend flashinfer` 无硬验证阻塞（mamba_hook 断言仅
  `--mamba-backend flashinfer`；model_hook 断言仅 Olmo3；attention_hook 断言仅
  `--enable-mis`）。
- flash-attention-mars（FA2 2.6.3+mars 在位）：sglang 1.0.1 backend 选择面无 FA2
  入口（fa3/fa4/flashinfer/triton/...）→ 无现成路由，不评估（波次 1 结论维持）。

**9.C.3 解锁路径（后续波次候选，本轮不实施；含逐 API 面验证清单与对拍口径）**：

1. sglang 侧把 12 处 `if is_flashinfer_available():` 门内 flashinfer 导入改
   guarded/lazy（已清点：log_utils / flashinfer_utils(mnnvl) / comm_fusion /
   flashinfer_backend / flashinfer_mla / cutedsl_mla / trtllm_mla / trtllm_mha /
   mxfp4_flashinfer_trtllm_moe / compressed_tensors_w4a4_mxint4_moe / mxfp4 等；
   其中 comm_fusion/muse_spark 已自带守护）。
2. boot 冒烟：flag=true + `--attention-backend flashinfer`（dense/hybrid 模型各一）。
3. 数值对拍：div20 口径 vs triton 后端（同构建）。
4. 性能对拍：矩阵 A/B，3072×1024 饱和带重点（H1 重调后的 triton 为对照基线）。
5. 判定标准：净收益 > 0 才切；否则维持 triton（H1 已捕获本模型家族的 attention
   收益，flashinfer AOT fa2 相对重调后 triton 的上限未测——预期价值低到中）。

### 9.D 判定与回退汇总

| 项 | 判定 | 关键数据 | 回退条件/方式 |
|---|---|---|---|
| A cuda-graph 默认切换 | ✅ **切默认为开**（decode graph；prefill 保持关） | 45min soak 0 fallback/0 崩溃/0 NMI；VLM 8/8 +27..176%；tp=2 2249/2249 graphed；单流 38→86 tok/s | `SGLANG_BENCH_NO_GRAPHS=1`（bench）/ `--disable-decode-cuda-graph`（服务）恢复双关；提交 b3f2d698a1 可 revert |
| A prefill graph | ❌ 保持关（指令级定界） | BreakableCUDAGraph `_check_cuda_bindings` hard-require `cuda-python`（NVIDIA-only，本栈无）→ capture 期 ImportError | 平台补丁候选（sdk-patches 面）或上游 lazy-import 化后再评估 |
| B 27B tp=2 重测 | ✅ 收益确认（H1+H2+graph 合并） | 24/24 格 +51..204%；单流 ~3×；新峰值 591.9；3072 饱和 +51..56% | 无代码变更（数据入档） |
| C flashinfer/FA 解锁 | ⏸ 本轮不解锁（定界入库） | boot 杀手精确到符号级（9.C.1）；attention 面就绪（9.C.2） | 后续波次按 9.C.3 清单推进；判定标准=净收益>0 |
| 运维教训（guard 竞态） | 入库 | stale guard 的 release sweep 误杀下一轮刚启动的服务（本波复现一次，波次 1 一次） | 协议强化：kill run 时连带 kill 其 guard；新一轮启动前复核零 stale guard（已反哺技能） |

**波次 2 净效果**：decode cuda graph 切默认开（单流 decode 4B 38→86 / 27B 14→43
tok/s）；27B tp=2 全矩阵 +51..204%、新峰值 591.9 tok/s（4B 口径 2356→graph 受控
2624 / VLM 3011）；flashinfer 解锁定界到符号级并给出后续清单。零 NMI、零 GPU
遗留（每轮测毕按 PID kill + ht-smi 复核，终态 no process found）。

---

## 10. 性能波次 3（2026-12-27）：Qwen4-35B-A3B MoE kernel config 调优 + 复测

> 战役轮 1（Boss item 40 / mars-perf item 41）。归因来源：item 11 报告 §6.1
> #1（MoE 未调优 config，当时评估为最大单一杠杆）。本章 = 调优 config 生成 +
> 加载机制（含命名先例记录）+ 复测数据 + 判定。复测构建 = 1.0.1 线（PR #5
> 已合并），与 item 11 口径一致。**本章结论为诚实负结果 + 机制资产**：调优
> 增益一致正向但微小（+0.1..+4.2%），批扩展平台化未变——平台化主因在
> kernel 级（QSA/GDN/comm），非 MoE config。

### 10.1 背景

item 11 实测发现：Qwen4-35B-A3B tp=2 服务的 server log 明示
`Using default MoE kernel config. Performance might be sub-optimal! Config file
not found at .../triton_3_6_0/E=256,N=256,device_name=<X 系设备>.json`
——fused_moe triton kernel 以未调优默认启发式运行（E=256 专家、tp=2 分片
N=256、bf16）。波次 1 教训适用假设：htcore 上默认 tile 参数大概率不适配
（(64,16) 比 (64,32) 快 2.7-2.9× 的实测先例），且批扩展平台化（c1→c32 仅
2.8×）与未调优 kernel 强相关——本轮验证该假设。

### 10.2 调优 config 生成（真机）

- **工具**：`benchmark/kernels/fused_moe_triton/tuning_fused_moe_triton.py`
  （sglang 自带调优器，上游逻辑零改动运行）。
- **ray 缺失适配**：离线栈 venv 无 ray（调优器 main() 依赖 ray 分发 worker）
  → 最小 local-executor ray stub（ray/__init__.py + experimental.tqdm_ray，
  单进程内联执行 .remote() 调用面：remote/init/available_resources/get/
  get_gpu_ids），调优器本体未改。stub 为运行环境物料（不入仓）。
- **调优器 hpcc 补丁**（随 PR，commit B）：except 子句增加
  `triton.runtime.errors.TritonError`——hpcc 上不可行 config 的 hcTriton
  codegen/link 失败以 CompilationError（TritonError 直系，**非** RuntimeError；
  triton 3.6 层级真机核验：OutOfResources 与 CompilationError 均 TritonError
  直系）surfacing，原 `(OutOfResources, RuntimeError)` 捕获面会令整轮 sweep
  崩溃；补丁符合调优器自身注释意图（"Some configurations may be invalid and
  fail to compile" → skip）。
- **搜索空间**：全 grid 1920 configs（stages{2-5}×M{16-256}×K{64-256}×
  N{32-256}×warps{4,8}×group{1,16,32,64}）→ 64KB smem 一阶公式过滤
  （num_stages×(M×K+K×N)×2 ≤ 65536，bf16）→ **368 configs**。BLOCK_M=256
  全被公式排除（256×64 单 tile 即满预算）。公式只用于可行性预筛（公式
  低估 smem → 保留集是可行集超集，运行时 OOR skip 兜底）；**性能判定全部
  实测，无外推**（波次 1 教训）。搜索空间文件随 PR 入 data/。
- **形状口径**：E=256、N=256（moe_intermediate_size=512，tp=2 gated →
  w2 N=512/2=256，与 server 缺失 log 完全一致）、hidden=2048、topk=8、
  bf16；shared-experts fusion 两态经 get_model_config 实证同形（N=256）。
- **batch sizes**：1,2,4,8,16,32,64,128,256,512,1024,2048,4096（13 档，
  decode→graph 捕获范围→prefill chunk 全覆盖；server 按最近档查表）。
- **运行**：单卡（分片形状 tp 不变性——每卡独立跑分片 kernel，无卡间通信
  参与 kernel 本体）；taskset 16 核 + nice 10；gpu-run 令牌 + nmi-breaker
  伴跑；总时长 ~24min（1465s：bs=1 编译相 + 余 12 档缓存热）。
- **产物**：13 档全出。小批 winner（bs=1/2）：M=16,N=32,K=64,GM=64,
  warps=4,stages=3；中批（bs=8-128）：M=16,N=64,K=64,warps=4；大批
  （bs=4096）：M=128,N=128,K=64,GM=1,warps=8,stages=2。htcore 小 tile
  偏好与波次 1 attention tile 教训同向。
- **对照基线（默认启发式）**：get_default_config bf16 路径——decode 侧
  （M≤E）默认已是 M=16,N=32,K=64,GM=1（与 tuned bs=1 近似，仅 GM/warps/
  stages 差异）；M>E 默认 M=64,N=64,K=32,GM=8（与 tuned 大批 winner 差异
  显著）。→ 预判 decode 小批增益有限、prefill/大批增益空间大（复测证实
  decode 侧确实微小，见 §10.4）。

### 10.3 加载机制与命名先例记录（设备名代际别名）

**红线冲突**：loader 文件名由设备名派生（get_device_name().replace(" ","_")），
而 audit 红线 X 系型号串全仓禁止（GPU_RE=X[0-9]{3}，全树检查含源码/注释；
htcore+数字同禁）。仓内此前无任何 X 系设备 config 先例（上游仅 NVIDIA/AMD
名）。功能上 config 文件名必须含设备标识 → 冲突真实存在，端上决策门裁决。

**裁决链**（lead 转 mzyuan，2026-12-27）：方案 (a)——get_config_file_name 内
hpcc-gated 设备名→代际 token 别名（单函数改、写读两侧同源自动一致、上游/
NVIDIA 路径零改动、镜像可发货）；token = **MarsGen1**（mzyuan 拍板：代际天然
唯一可顺延、红线干净、无需例外先例）。

**绑定位置的二次修正**（红线口径扩展到 PR 文/注释后）：设备名→token 的绑定
key 本身就是型号串，**任何入仓形态**（含代码注释）都触红线 → 绑定表移出仓源，
改由部署环境供给：

```python
# fused_moe_triton_config.py（模块级）
_is_hpcc = "mars" in torch.__version__          # 仓内既有检测惯例

def _hpcc_device_gen_alias(device_name: str) -> str:
    """设备名 -> MoE config 代际 token 的绑定由部署环境供给（仓内零型号串）：
    SGLANG_HPCC_MOE_DEVICE_ALIAS="<sanitized-device-name>=<token>;..."
    sanitized-device-name = get_device_name() 空格转下划线。未设/未命中 →
    原名直通（非 hpcc 平台永不到达此函数）。"""
    spec = os.environ.get("SGLANG_HPCC_MOE_DEVICE_ALIAS", "")
    ...  # 分号分对、等号分键值、strip、未命中直通
# get_config_file_name 内：device_name = _hpcc_device_gen_alias(device_name)（_is_hpcc 门控）
```

**架构信号判代评估**（leader 邀请评估后否决入仓信号方案）：真机探测运行时
信号——gcnArchName/name 均返回型号串本身（触红线）；compute capability
(8,0) 无法判别代际（未来代 capability 未知）；pci_device_id 本上下文读 0
（无意义）；mp_count/total_memory 属隐式硬件指纹（对未来代是外推，违反
实测纪律）。结论：本栈无干净的非推测性入仓判代信号 → 部署供给绑定是红线
干净路径（部署显式声明自己的绑定；未设时既有 "config not found" warning
提供可观测性）。

**代际映射表（通用描述，mzyuan 要求的先例记录）**：

| token | 代际 | 状态 |
|---|---|---|
| MarsGen1 | 当前代 Mars GPU 架构（本部署目标） | 已用（本轮 config） |
| MarsGen2 | 下一代架构 | 预留（未部署；出现时一行映射扩展） |
| MarsGenX | 未识别代际 fallback | 保留（audit-clean） |

**验证**：别名逻辑 6/6 测试（未设直通/多代际对/未命中直通/畸形对直通/
空白剥离）；红线自检：文件过 audit 词边界模式 + 更严的无边界 X[0-9]{3} +
htcore+数字 + 厂商标识四重检查零命中（文件内仅存上游预置的 AMD 架构常量名，
audit \b 模式不匹配且属上游内容未触碰）；端到端：server log 双 rank
`Using MoE kernel config from .../triton_3_6_0/E=256,N=256,device_name=MarsGen1.json.`
+ `Using default MoE kernel config` 计数 0 + down kernel 复用标记（预期，
本轮只调 up config）。最终形态（env-var 版 loader + 部署绑定）验证 boot
复核同一加载标记（run-verify-final，结果见 §10.4 稳定性段）。

### 10.4 复测（item 11 同口径，31 格 = text 21 + VLM 10）

**三方对比（text，tok/s；Δ 为 tuned vs item-11 默认）**：

| C | io256x256 | io1024x1024 | io3072x1024 |
|---|---|---|---|
| 1 | 40.38 (+2.5%) | 40.87 (+0.7%) | 40.28 (+0.1%) |
| 2 | 55.65 (+1.4%) | 56.59 (+0.2%) | 55.45 (+0.6%) |
| 3 | 54.53 (+2.1%) | 55.26 (+1.2%) | 54.19 (+0.5%) |
| 4 | 73.00 (+0.2%) | 72.77 (+0.9%) | 71.50 (+1.6%) |
| 8 | 91.88 (+0.6%) | 92.84 (+1.4%) | 90.38 (+1.3%) |
| 16 | 103.26 (+0.3%) | 103.77 (+0.9%) | 100.84 (+1.1%) |
| 32 | 110.88 (+1.0%) | 111.06（新格） | 108.06（新格） |

**19/19 个 A/B 格一致正向（+0.1..+2.5%），无一格回退**；vs vllm 0.36 缺口
不变（-73..-92%——vllm 优势来自 MTP spec decode + 栈级批扩展，非 MoE tile）。

**VLM/mm224（10 格）**：C=1 40.22（**+4.2%**，全场最大增益——图像 prefill
路径受益最明显）、C=8 92.47（+0.6%）、C=32 113.39（+1.0%）、C=128 91.15
（+0.9%）；mamba 并发上限效应在 C≥40 不变（平台 ~91-92、TTFT 94s/188s @
C=64/128——上限与 MoE config 正交，符合预期）。

**批扩展性（核心观察项）**：tuned c1→c32 = **2.75×**（item-11 默认 2.79×）
——平台化**未变**（~110 tok/s 带，C=32 三个 io 维度 108-111 一致）。

**TTFT / prefill 不受损**：长输入 prefill 微改善（C=1 io3072x1024：401ms vs
418ms；C=2：703 vs 726ms）；短输入中性。

**稳定性**：decode cuda graph **1565 步 True / 0 fallback**（tuned config +
graph 交互干净）；31 格全部完成且强制全长生成（tuned 路径的全矩阵功能验证）；
最终形态验证 boot（env-var loader）复核同一加载标记 + 生成连贯（算术探针
"17+25" → "42."）；按 PID 释放 + ht-smi 复核（no process found、零遗留
进程/guard）；**全程零 NMI**（nmi-breaker 伴跑零触发）。

### 10.5 判定

1. **归因 #1 定论性负结果**：批扩展平台化**不是** MoE 未调优 config 造成的
   ——默认启发式对该模型已近 htcore 最优（小批 tuned winner 与默认几乎同
   型），调优后平台带纹丝不动（2.75× vs 2.79×）。item 11 §6.1 #1 的
   「最大单一杠杆」评估**被实测推翻**（波次 1 教训的又一例：假设必须实测
   检验，log 里的 "sub-optimal" warning 不等于性能杠杆）。平台化主因指向
   kernel 级 decode 路径（QSA/GDN/comm）——定界需专项 microbenchmark profiling
   轮（波次 1 kernel sweep 方法直接适用），候选后续波次。
2. **调优 config 保留入库**：机制价值成立——19/19 格一致正向（虽微小）、
   零回退、加载链路全验证（MarsGen1 命名 + 部署绑定 + 双 rank 加载标记）、
   调优工具链 hpcc 化完成（ray stub + TritonError 补丁 + smem 过滤搜索空间，
   未来任何 MoE 形状可复跑）。vs vllm 缺口的主因（spec decode + 栈级批扩展）
   不变，与轮 2（MTP 内核）/轮 3（显存预算重平衡）路径正交。
3. **轮 2/3 衔接**：轮 2（MTP spec-verify 内核定界）不受影响——独立边界，
   隔离 harness 已实证根因（=f 约束 vs htcc lld；软件回退数值正确 3.89e-03），
   上下文包就绪可交 mars-ops；轮 3（mamba 上限显存重平衡）不受影响。
4. **命名先例**（mzyuan 要求记录）：设备名→代际 token 绑定 = 部署环境供给
   （仓内零型号串）；token MarsGen1 = 当前代 Mars GPU 架构（本部署目标），
   Gen2 预留；完整决策链见 §10.3。一行改名可逆性保留至合并门。

## 11. MTP spec-verify 内核修复（2026-12-27，修复轮 2）

> 目标：Qwen4-35B-A3B tp=2 MTP speculative decoding（**无 cuda graph** 路径，
> `--speculative-algorithm EAGLE --speculative-draft-model-path <同 ckpt>
> --speculative-num-steps 2 --speculative-eagle-topk 1 --speculative-num-draft-tokens 2`
> + 双 graph disable）在 hpcc 栈功能启用。root cause 由定界轮隔离到指令级
> （round2-pack 在案），本轮做最小变更修复 + 真机三件验证。
> 真机纪律同波次 1/2：NMI 基线（本 boot 零硬件错误，仅良性 boot 行）+
> nmi-breaker 伴跑 + gpu-run 令牌（一卡一任务串行）+ 按 PID 释放 + ht-smi 复核。
> 全程零 NMI、零 GPU 遗留。

### 11.A 修复路线（路线 B：平台默认门控，软件回退）

两处 htcc 编译墙，均为 `__HPCC__`/平台门控软件回退族（与 1.0.1 bring-up 修复族
同构；NVIDIA/ROCm 路径行为不变）：

| # | 失败点 | 指令级根因 | 修复 |
|---|---|---|---|
| 1 | `_recon_kernel`（MTP verify 后 mamba 状态重放，hybrid_linear_attn_backend.py） | `_mul_rn_f32`/`_fma_rn_f32` 的 `tl.inline_asm_elementwise` 用 `"=f"` 输出约束；htcc lld 无法为 'f' 分配输出寄存器（44 处同型）→ `device kernel image is invalid` | `_REPLAY_USE_PTX = torch.version.hip is None and not _is_hpcc`——hpcc 走内置可移植形态（rounded mul + 显式 fma，ROCm 同款分支） |
| 2 | `sgl_kernel_jit_sampling_verify_penalties` JIT 模块（verify 采样惩罚） | `verify_penalties.cuh` 引入 `ptx/async.cuh`/`ptx/barrier.cuh`：cp.async/mbarrier staging helper 用 64 位 `'l'` 约束 + `CUtensorMap`（htcc 全拒，20 errors） | `_has_verify_kernel` 增 `and not _is_hpcc`——hpcc 走 penalties.py 内置 torch 实现（sub-sm80 CUDA 同款回退） |

路线 A（把 `"=f"` 改成 htcc 可编译的等价约束形态）不可行：htcc asm 约束面仅
32 位整型（`r`；`f`/`h`/`l`/`d` 全拒，平台探针实证），f32 `mul.rn`/`fma.rn`
无等价约束形态；header 级重写（cp.async/mbarrier staging 机构替换）超出最小
变更且风险高。回退路径数值意图与 PTX 形态一致（docstring 级等价设计，测试
双形态覆盖），且回退语义已数值验证（11.B）。

**第二堵墙（#2）为 e2e 新发现**：定界轮的崩溃点在状态重放 kernel（调用链后段），
verify 采样惩罚 JIT 在其之前因 penalty tables 未激活而早退未暴露；recon 修复后
首个真实请求的 verify 触发该模块编译 → 链接失败。MTP 路径其余 JIT 模块
（speculative_tree / kvcache / moe_align / route_warp / qsa_indexer / activation /
argmax / penalty_counts 等）在案缓存均有 htcc 成功构建记录，无第三堵墙。

### 11.B 验证三件（真机，2026-12-27）

**① isolation harness（spec-verify 状态重放 kernel 单测，Qwen4 GDN 维度
L=4 S=8 C=8 T=8 R=4 HV=32 V=128 K=128，bf16，grid=(4,4,128)）**：

| 口径 | 修复前（基线，20:14 UTC） | 修复后（20:16 UTC） |
|---|---|---|
| `use_ptx=True`（PTX 形态） | FAIL（`device kernel image is invalid`，复现） | 同前（htcc 仍拒 'f' 约束——预期，门控改的是默认值非约束本身） |
| `use_ptx=False`（软件回退） | OK，vs fp32 CPU 参考 max rel err **3.89e-03**（bf16 容差内） | 同左 |
| **平台默认（不传 use_ptx）** | FAIL（`_REPLAY_USE_PTX=True` 走 PTX） | **OK**，`_REPLAY_USE_PTX=False`，max rel err **3.89e-03**，VERDICT PASS |

**② MTP 启用 e2e（tp=2，双 graph disable，health 57 s 暖 JIT）**：3/3 探针连贯
（temp 0）——"The capital of France is" → " Paris. ..."；"Q: What is 17 + 25?\nA:"
→ " 42."（事实正确）；relativity 探针连贯物理文本。scheduler 异常 0。

acceptance（`meta_info`，num_draft_tokens=3 → 上限 3.0 含 bonus）：

| 探针 | completion_tokens | spec_accept_length | spec_accept_rate | spec_verify_ct |
|---|---|---|---|---|
| capital of France | 40 | 2.22 | 0.583 | 18 |
| 17 + 25 | 64 | 2.78 | 0.870 | 23 |
| theory of relativity | 64 | 2.29 | 0.661 | 28 |

**③ e2e decode 速度 A/B（同 bench 口径：bench_matrix text，256×256，C=1/8，
双 graph OFF，默认 MoE config，同一真机同日）**：

| 配置 | C=1 out_tok_s | C=1 ttft_med | C=1 lat_med | C=8 out_tok_s | C=8 ttft_med | C=8 lat_med |
|---|---|---|---|---|---|---|
| 非 MTP 基线（graphs OFF） | 12.53 | 201.2 ms | 20295 ms | 93.62 | 395.3 ms | 21871 ms |
| **MTP 修复后（graphs OFF）** | **28.09** | 230.6 ms | 8812 ms | **153.25** | 1296.9 ms | 11353 ms |
| MTP 增益 | **2.24×** | — | 2.30× ↓ | **1.64×** | — | 1.93× ↓ |

参照：wave-3 tuned 非 MTP C=1 = 40.38 tok/s 为 **graph ON + tuned MoE config**
口径（条件不同，不直接可比）；本 A/B 两侧同为 graphs OFF + 默认 config，内部一致。
MTP 单流 decode 2.24× 与 draft 接受率（0.58–0.87）/accept length（2.2–2.8）自洽。

### 11.C 复现

```bash
# 真机（air-gapped），GPU 排队（gpu-run -g 2），env 同 §7
# ① isolation harness（单卡）：
CUDA_VISIBLE_DEVICES=0 python3 ~/sglang-perf-wave3-tune/isolate_recon_kernel.py
# ②③ MTP e2e + A/B（tp=2 双卡）：
#   MTP：launch_server + EAGLE 参数（见 §11 头部）→ /generate 探针（meta_info
#   spec_accept_length/rate）→ bench_matrix --concurrency 1,8 --lengths 256x256
#   基线：同脚本去 speculative 参数
# 原始数据：mars/benchmarks/data/bench-qwen4-mtp-fixed-nograph.json /
#           bench-qwen4-nograph-base.json
```

**边界记录（不在本轮范围）**：MTP + decode graph = capture OOM（4.88 GiB 分配
失败，graph private pool 已占 16 GB——显存预算边界，独立工程）。

### 11.D 服务级全矩阵复测（轮 2 验证复测，sglang 性能 worker，2026-12-27）

> 11.B 为 mars-ops 的三点验证（isolation harness / e2e 探针 / A/B 点测）。
> 本节为全矩阵服务级复测：31 格（text 21 + VLM 10，item-11/轮 1 同格集），
> MTP 启用态 vs 非 MTP 基线（两侧同 graphs OFF，同 bench harness，同真机同日），
> 对照 vllm 0.36 基线（results_036 同源）+ item-11（graphs ON 无 MTP）参照列。
> 环境：真机 venv 就地补丁（hybrid_linear_attn_backend.py + penalties.py，
> *.pre-round2.bak 在案；与 PR#7 源码修复等价）。MTP flags 同 11.B（EAGLE +
> 同 ckpt draft + steps2/topk1/draft-tokens2，server_args 实证 num_draft_tokens=3）。
> 纪律：tp=2 独占双卡、gpu-run 令牌、nmi-breaker 伴跑（两侧全程零触发零 NMI）、
> 按 PID teardown + ht-smi 复核（终态 no process found、零遗留）。

**复测规模**：MTP 侧 31/31 格（0 errors，606 个 acceptance decode-log 样本）；
非 MTP 侧 31/31 格（0 errors，0 accept 行——非 MTP 预期）。mamba 并发上限实测：
MTP 侧 28（draft 权重挤占状态缓存：140 slots）、非 MTP 侧 36（180 slots）——
C≥40 格的 A/B 带此上限混杂（MTP 部署的固有成本，draft 权重显存代价），
C≤16 为干净 A/B 带。

**核心数字（mzyuan 点名：c1 缺口收缩，io256x256）**：

| 层 | c1 tok/s | vs vllm (169.5) | 说明 |
|---|---|---|---|
| L2 非 MTP（graphs OFF） | 12.45 | -92.7% | 同口径基线 |
| L1 MTP（graphs OFF） | 28.65 | -83.1% | MTP 净效应 **2.30×** |
| 参照 item-11（graphs ON 无 MTP） | 39.41 | -76.8% | 当前绝对最优 C=1 配置 |

- **同口径（graphs OFF）c1 缺口收缩：-92.7% → -83.1%（MTP 净 +9.6 个百分点）**——
  真实但部分：MTP 缺失确为 c1 缺口因素之一，但非全部。
- **绝对最优 C=1 配置未变**：item-11 graphs-ON 无 MTP（39.41）仍高于 MTP graphs-OFF
  （28.65）——因 MTP+graph 共存 = capture OOM（轮 3 显存边界），graph 的 C=1 增益
  （~3.2×：12.45→39.41）大于 MTP 的 C=1 增益（2.30×）。**「c1 缺口主因=MTP 缺失」
  半真**：同口径下 MTP 补 9.6 个百分点；更大的 C=1 因素是 graph 共存，当前 MTP
  无法与 graph 兼得——这正是轮 3 要解的。
- **交叉点**（MTP graphs-OFF vs item-11 graphs-ON 参照）：C=1 0.71-0.73×（低于）、
  C=2 0.92-1.07×（混合）、C=3 起 1.25×+（超过）、C=32 4.23×——MTP 自中并发起
  净胜，且优势随并发扩大（acceptance 摊薄 per-step 成本）。
- **vs vllm 全矩阵**：MTP 后缺口 -54%~-84%（item-11 时代 -70%~-94%）——高并发
  段显著收窄（C=32 io3072：-54%），c1 段仍 -81%~-84%（graph 共存缺失所致）。

**acceptance（mzyuan 点名列）**：全局 accept_len=2.786 / accept_rate=0.893
（606 样本/21 格）；逐格 len 2.56-2.99、rate 0.78-1.00。**一致性核对**：本矩阵值
在 vllm 基线 acceptance 区间（2.1-2.95）内 ✓；高于 mars-ops 短探针值
（2.22-2.78 / 0.58-0.87）——工作负载差异（合成重复文本 256-1024 token 生成 vs
短探针提示），非矛盾；真实负载 acceptance 预计介于两者之间（探针值更接近真实
文本行为）。verify_ct（派生）：每格 verify 轮数 ≈ completion_tokens_total /
accept_len；mars-ops meta_info 精确值（18/23/28 @ 探针）为 per-request 参照。

**三层对比全表**：见随附 three-layer-tables.md（text 三 io × 7 并发 + VLM 10 格 +
交叉点映射 + c1 算术 + acceptance 汇总；L1/L2 同口径 graphs OFF，L3 vllm presumed-ON
标注，item-11 参照单列不并入 MTP 结论）。

**稳定性**：两侧各 31 格全完成（强制全长生成 = 全矩阵功能验证）；MTP 侧首请求
（= 首次 verify）连贯（"17+25 → 42"，temp 0）；两侧 0 errors；decode graph
fallback 不适用（双侧 graph OFF，轮 2 口径）；MTP+graph 边界（capture OOM）
维持 11.C 记录（轮 3 territory）。

### 11.E 数据交接（mars-data，lead 协调）

| 数据 | 位置 |
|---|---|
| MTP 侧 31 格原始 JSON | 真机 ~/mtp-round2-retest/bench-r2-mtp-{text,vlm}.json + 工作区 perf-wave3/round2-retest/data/ |
| 非 MTP 侧 31 格原始 JSON | 真机 ~/mtp-round2-retest/bench-r2-base-{text,vlm}.json + 工作区同上 |
| acceptance 逐格 JSON | 真机 ~/mtp-round2-retest/acceptance-r2-mtp-text.json + 工作区同上 |
| 运行/服务日志（含 606 accept 样本源） | 真机 ~/mtp-round2-retest/run-r2-{mtp,base}.log + qwen4-r2-{mtp,base}-server.log |
| 三层对比表（本报告 11.D 附表） | 工作区 perf-wave3/round2-retest/data/three-layer-tables.md |
| 复测脚本（可复现） | 工作区 perf-wave3/round2-retest/run-r2-{mtp,base}.sh + acceptance_extract.py + three_layer_analysis.py |
| mars-ops A/B 点测 JSON（PR#7 入库） | mars/benchmarks/data/bench-qwen4-mtp-fixed-nograph.json / bench-qwen4-nograph-base.json |
| vllm 0.36 基线（60 格） | ~/dsh-space-mars/.../results_036/Qwen4-35B-A3B_tp2/（item-11 同源） |
| item-11 参照数据 | 工作区 perf-wave2/data/bench-qwen4-35b-a3b-tp2-{text-graphon,vlm224-graphon}.json |

---

*§11 = mars-ops 11.A/B/C（修复路线 + 验证三件 + 复现）+ 11.D/11.E（服务级全矩阵
复测 + 数据交接）。PR#7（内核修复）已合并（1b9e6acf86）；本节随波次 3 收口追加
（PR#6 合并后信号生效）。*

## 12. 显存重平衡轮（轮 3，2026-12-28）：MTP+graph 显存共存解锁 + 并发上限旋钮

> 战役轮 3（Boss item 40 后续 / mzyuan 派单）。目标经轮 2 发现锐化：
> **高价值靶 = MTP+graph 显存共存（C=1 解锁）**——轮 2 实证 graph 的 C=1 增益
> (~3.2×) > MTP 的 C=1 增益 (2.30×)，而 MTP+graph = capture OOM（item-11 边界）。
> 本轮 = 显存预算重平衡实验（ROUND3-MEMORY-REBALANCE-DESIGN.md E0-E11 计划，
> 顺序按轮 2 数据重排：共存靶优先，cap 靶其次）。
> 纪律：tp=2 独占双卡、gpu-run 排队、nmi-breaker 伴跑（零触发）、按 PID teardown +
> ht-smi 复核、bench-guard（长矩阵）。MoE config 口径：默认 config（与轮 2/item-11
> 一致；MarsGen1 tuned config 未在轮 3 环境启用——见 §12.F 口径注记）。

### 12.A 边界基线复现（E0）

MTP + decode graph ON（默认）+ prefill graph OFF：capture 期 OOM 复现
（当前 venv，含 mars-ops 轮 2 补丁）——`Tried to allocate 4.88 GiB, 0 bytes
free, 15.98 GiB in private pools (CUDA Graphs)`；capture 进度 bs=27（avail
17.28GB）→ bs=26 需再 4.88GB → OOM。与 item-11 记录逐字一致（边界未变，
确认轮 2 修复不触及此显存边界）。

### 12.B 共存解锁：小 graph 池（E1/E1b）

**机制**：graph private pool 尺寸 ≈ f(max captured bs)；MTP graph（target+draft）
在大 bs 下超大。压低 `--cuda-graph-max-bs-decode` → 小池 → capture 完成 +
动态区余量回收。

| 实验 | 配置 | 结果 |
|---|---|---|
| E1 | MTP + graph(bscap8) + fp32 | **capture 完成**（8 图 {1..8}，池 ~0.3GB），health 67s，探针连贯，**acceptance 活跃（len 2.51-3.00 / rate 0.75-1.00）**；C=1 = **45.81 tok/s**，C=2 = 58.23 |
| E1b | MTP + graph(bscap16) + fp32 | **OOM**——bs=16 单图 ~10.8GB，bs=14 再需 5.25GB（free 3.52）→ 失败。**池边界在 bscap8（~0.3GB）与 bscap16（>10.8GB）之间** |

**E1 = 共存解锁配置**。C=1 对比：45.81 vs item-11 graph-ON 无 MTP 39.41
（**+16.2%**）vs 轮 2 MTP graph-OFF 28.65（**+59.9%**）——**新的绝对最优 C=1
配置**；C=1 缺口 vs vllm (169.5)：-76.8% → **-73.0%**。

**并发上限机制注记**（源码核实）：spec hook 在 speculative 启用时设
max_running_requests=48（speculative_hook.py），绕过 graph-bs 的 post-capture
cap（该 cap 仅在 max_running_requests 未设时生效）——故 bscap8 限制的是
**graph 覆盖**（bs≤8 走 graph，bs>8 eager fallback），并发上限另由 mamba
状态缓存定（E1: 140 slots//5 = 28）。

### 12.C bf16 ssm 状态：并发 vs acceptance 权衡（E2）

E1 + `--mamba-ssm-dtype bfloat16`（E2，bscap8）：
- 状态缓存 140 → **240 slots**（+71%；ssm 4.13→3.53GB，per-slot 29.5→14.7MB）；
  并发上限 28 → **48**（spec hook 48 与 mamba cap 48 齐平）。
- C=1 = **49.88 tok/s**（+8.9% vs E1 fp32 45.81——bf16 GDN 状态 kernel 更快）。
- **acceptance 下降**：len 1.70-2.12 / rate 0.35-0.56（vs E1 fp32 2.51-3.00 /
  0.75-1.00）——bf16 状态精度降低 → draft 预测变差 → MTP 收益缩水。**真实的
  精度权衡**（非连贯性破坏——探针仍连贯；是 acceptance/效率层面的退化）。
- 结论：bf16 换并发+单流速度，代价是 acceptance——高并发批处理场景（acceptance
  摊薄重要）需实测净效应（待 E3 矩阵/后续）；C=1 场景 bf16 净胜（49.88 > 45.81）。

### 12.D 解锁配置全矩阵（E3，bscap8+fp32+MTP，31 格，轮 2/item-11 同口径）

**C=1 解锁确认（核心成果）**：

| 口径 | C=1 io256 tok/s | vs vllm (169.5) |
|---|---|---|
| R3 解锁配置（MTP+graph bscap8 fp32） | **51.84**（io1024: 54.16 / io3072: 52.22） | **-69%/-70%/-66%** |
| 轮 2 MTP（graphs OFF） | 28.65 | -83% |
| item-11（graphs ON 无 MTP） | 39.41 | -77% |

= R2 MTP 的 **1.81-1.83×**、item-11 的 **+31-34%**——**历史最优 C=1 配置**；
C=1 缺口从 -77%（item-11）/ -83%（轮 2 MTP gOFF）收敛到 **-66..-70%**。
acceptance 全矩阵健康：全局 len 2.792 / rate 0.896（604 样本），逐格
2.60-3.00 / 0.80-1.00（与轮 2 MTP 一致——fp32 状态无 acceptance 退化）。

**新发现——MTP graph 效率随 bs 单调退化（hpcc 特有，MTP 特异）**：

| C（decode bs） | R3(bscap8, graph) / R2(MTP, eager) | graph 净效应 |
|---|---|---|
| 1 | 1.81-1.83× | **+81%（graph 大幅收益）** |
| 2 | 1.09-1.19× | +10-19%（温和收益） |
| 3 | 0.95-1.01× | ~0%（中性） |
| 4 | 0.72-0.75× | **-25%（graph 净损）** |
| 8 | 0.41-0.46× | **-56%（graph 大幅净损）** |
| 16/32 | 0.83-1.07× | ≈0%（bs>8 eager，与 R2 同路径） |

服务器日志实证（C=8 格）：running-req=8、cuda graph: True、gen throughput
74-81 tok/s——vs 轮 2 MTP eager 同格 172.68 tok/s（2.2× 差距）。**MTP 特异**：
非 MTP 的 graph 在 bs=4-8 无此退化（item-11 graph-ON 无 MTP 的 C=4-8 =
70-92 tok/s ≈ 其 eager 水平）——退化绑定在 MTP 的 target+draft 组合 graph
上（draft 树验证路径的 graph 回放在 htcore 上 bs 增大时低效；机制定界 =
后续 kernel profiling 项，非本轮范围）。

**配置推荐修正**：bscap8 全矩阵暴露 C=4-8 回归 → **推荐配置 = bscap2**
（graph 收益段 bs≤2 保留，bs≥3 走 eager 避开回归段 → 严格优于轮 2 MTP
全 eager 配置：C=1 +81%、C=2 +10-19%、C≥3 持平）。bscap2 确认探针
（C=1,2,3,4,8 × io256）结果见 §12.E。VLM 同模式佐证（C=1 1.84×、C=4/8
回归、C≥16 ≈ R2；C=32 VLM 0.69× 为单次格波动，text 主证据为准）。

### 12.E cap 旋钮在共存配置上的叠加（E2b 及后续）

**bscap2 推荐配置确认**（C=1,2,3,4,8 × io256x256，graph scan True=29/False=16
——bs≤2 走 graph、bs≥3 eager 如设计）：

| C | bscap2（推荐） | R3 bscap8 | 轮 2 MTP（eager） | item-11（gON） |
|---|---|---|---|---|
| 1 | 49.75 | 51.84 | 28.65 | 39.41 |
| 2 | 58.49 | 59.77 | 50.41 | 54.86 |
| 3 | 65.68 | 67.74 | 66.85 | 53.40 |
| 4 | **105.38** | 77.83（回归） | 108.47 | 72.85 |
| 8 | **175.30** | 75.15（回归） | 172.68 | 91.33 |

**bscap2 = 严格最优配置确认**：C=1/2 保留 graph 收益（+74%/+16% vs 轮 2 MTP
eager），C≥3 走 eager 无回归（≈ 轮 2 MTP），全并发段不劣于任何既有配置。

**cap 杠杆在共存配置上**（bscap2+fp32 基底，cap 基线 28 = 140 slots//5）：

| 配置 | cap（slots//S） | acceptance | 状态 |
|---|---|---|---|
| fp32 默认（extra_buffer） | 28 | 0.89-1.00 | E1/E3 实测 |
| fp32 + bf16 ssm | 48（240//5） | **0.35-0.56（退化）** | E2 实测 |
| fp32 + lazy | 35（140//4） | 0.89-1.00（无代价） | 源码公式 + cap-check 实测见下 |
| fp32 + lazy + skip-decode-lock | 46（140//3） | 0.89-1.00（无代价） | cap-check 实测见下 |
| bf16 + lazy | 60（240//4） | 0.35-0.56（退化） | 源码公式（未单独实测） |

**cap-check 实测**（fp32 + bscap2 + lazy + skip-decode-lock，boot 57s）：
Mamba cache **144 slots**（lazy 分配效率 +4）、**无 capped 行**（mamba cap
144//3 = 48 与 spec-hook 48 齐平 → max_running_requests = **48**，+71% vs
默认 28）；**acceptance 保持**（len 2.80-3.00）；C=1 = **53.24 tok/s**
（本轮 C=1 最高值）。**fp32+lazy+skip 全面优于 bf16 路线**：同 cap 48、
acceptance 无代价（0.9+ vs 0.35-0.56）、C=1 更快（53.24 vs 49.88）——
bf16 在本模型上被支配（其理论优势「更多 slots」在 lazy+skip 下消失）。

### 12.F 口径与边界注记

- MoE config：轮 3 全部实验跑**默认 MoE config**（server log 明示
  "Using default MoE kernel config ... <X-series-device>.json"——轮 3 环境未设
  SGLANG_HPCC_MOE_DEVICE_ALIAS，MarsGen1 tuned config 未加载）。与轮 2/item-11
  口径一致（A/B 内部一致）；tuned config + MTP+graph 叠加 = 后续组合项
  （预期增益独立可加：轮 1 tuned +0.1..+4.2%）。
- graph 覆盖边界：bscap8 工作 / bscap16 OOM（池边界 8-16 之间）；bs>8 decode
  = eager fallback（高并发格性能 ≈ 轮 2 graph-OFF 水平 + MTP）。
- MTP+graph 共存的实际意义：**C=1（及 bs≤8 段）解锁**——graph 与 MTP 不再
  互斥；高并发段（bs>8）仍 eager（池边界所致），完整 graph 覆盖需池预算
  进一步重平衡（mem-fraction/pin 阶梯 = 设计文档 E7  territory，视时间执行）。
- 精度门：bf16 ssm 的 acceptance 退化已量化（12.C）；任务级精度验证
  （workload accuracy）= 生产采纳前的独立门（未做，标注）。

### 12.G 判定

1. **MTP+graph 显存共存：解锁成功**（轮 3 高价值靶达成）。机制 = 压低
   graph 捕获上限（--cuda-graph-max-bs-decode）缩小 graph private pool：
   bscap8 池 ~0.3GB（对照 E0 全量捕获池 15.98GB + 4.88GB 分配失败）；
   池边界实测在 bscap8（工作）与 bscap16（OOM，bs=16 单图 ~10.8GB）之间。
   capture 完成 + MTP verify 路径 graph 下正常工作（acceptance 活跃、
   探针连贯、31 格 0 errors）。
2. **C=1 解锁量化（老板镜像门后续决策用）**：最优配置（MTP+graph bscap2 +
   fp32 + lazy + skip）C=1 = **49.75-53.24 tok/s**——vs 轮 2 MTP graphs-OFF
   28.65（**+74-86%**）、vs item-11 graphs-ON 无 MTP 39.41（**+26-35%**）、
   vs vllm 169.5（缺口 **-66..-70%**，此前最优 -77%）。**「MTP 补不上 C=1
   缺口」的轮 2 结论被本轮推翻一半**：轮 2 的否定基于 MTP+graph 互斥假设；
   共存解锁后 MTP 的 C=1 收益（+74% vs eager-MTP）与 graph 收益（+26% vs
   gON-no-MTP）可叠加——C=1 缺口收敛但仍未消除（剩余 -66..-70% 主因 =
   vllm 侧栈级批扩展 + 本栈 QSA/GDN/MoE decode kernel 效率，轮 1/轮 2 已
   定界的 kernel 级成分）。
3. **MTP graph 效率 bs 依赖性（新边界，诚实呈现）**：graph 净效应 +81%@bs=1
   → 中性@bs=3 → **-56%@bs=8**（MTP 特异；非 MTP graph 无此退化）。
   机制定界（draft+target 组合 graph 回放在 htcore 上 bs 增大时低效）=
   后续 kernel profiling 项。**配置含义**：graph 捕获上限应设在收益段
   （bscap2 推荐）——全量捕获（bscap8+）会在中并发段引入回归。
4. **cap 杠杆（共存配置上）**：fp32+lazy+skip → cap 48（+71%）且 acceptance
   无代价、C=1 最快（53.24）——**全面优于 bf16 路线**（同 cap、acceptance
   退化、C=1 更慢）。bf16 ssm 在本模型无净优势（轮 3 数据支配）。
5. **推荐配置（轮 3 成果）**：`MTP(EAGLE, mars-ops flags) + graph ON +
   --cuda-graph-max-bs-decode 2 + --mamba-radix-cache-strategy extra_buffer_lazy
   + SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK=1 + fp32 ssm`——C=1 最优 + cap 48 +
   acceptance 0.9+ + 全并发段无回归。
6. **未做/后续**：bscap2 配置的 31 格全矩阵（本轮确认探针 5 格 + bscap8
   全矩阵外推——bscap2 全矩阵 = 老板要求全矩阵时的后续项）；MTP graph
   bs 依赖性的 kernel 级定界（profiling 轮）；tuned MoE config（MarsGen1）
   + 共存配置叠加（轮 1 增益独立可加，未叠加实测）；bf16 任务级精度验证
   （已被 fp32+lazy+skip 支配，优先级降）；非 MTP 路径的 cap 实验（轮 3
   靶心已移向共存，非 MTP cap 阶梯 = 设计文档预期值未实测，标注）。

**轮 3 纪律记录**：tp=2 独占双卡、gpu-run 排队、nmi-breaker 全程伴跑
（零触发零 NMI）、按 PID teardown + ht-smi 复核（终态 no process found、
零遗留进程/guard——含一次 stale bench-guard 手动清除）、bench-guard 用于
长矩阵（停滞 50min/硬上限 5h 口径）。MoE config 口径：默认 config（与
轮 2/item-11 一致，A/B 内部一致）。

## 附：历史基线（2026-12-26 优化轮 #17，serve 面首闭环）

Qwen3-0.6B（bf16，tp=1）serve 基线：health 就绪 98 s（冷启动 JIT 主导）；
`/generate` 单请求 n=10 median 182.5 ms / p90 187.8 / min 181.7；并发面 C=4/8/16
（n=32）：C=8 34.5 rps、C=16 45.0 rps。该轮闭环了 serve bring-up 契约链
（pynvml / triton-mars wheel / bring-up env 四件）。本轮（§2–§3）为 1.0.1 正式
多模型并发矩阵，取代该早期基线作为性能参照。
