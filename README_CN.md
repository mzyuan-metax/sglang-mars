# sglang-mars

[English](README.md)

## 1. 概述

**SGLang** 是高性能 LLM 推理与服务框架，提供高吞吐的推理内核、连续批处理调度与 OpenAI 兼容服务接口。本仓是 SGLang 的 **Mars HTHPCC（hpcc）源码移植版**：保持 SGLang 算法与接口，完成到 hpcc 工具链（`htcc` 编译器 + `cu-bridge` CUDA 兼容层）的适配，并已在真实 Mars GPU 上完成编译与功能验证。

> 上游源：[sgl-project/sglang](https://github.com/sgl-project/sglang)（Apache-2.0）。
> 版本线与发布标识（含 SDK 版本）见 [AGENTS.md](AGENTS.md) 与 tags。

### 版本与分支

| 分支 | 版本 | 特性要点 |
|---|---|---|
| `main` | 1.0.1 | 最新移植版本线（2026-12-31 分支策略对齐 `1.0.1`） |
| `1.0.1` | 1.0.1 | 官方源码移植：JIT/htcc 兼容、64KB-smem attention tiles、Qwen4-MoE checkpoint 映射 |
| `1.0.0` | 1.0.0 | 官方源码移植：JIT/htcc 兼容、64KB-smem attention tiles、Qwen4-MoE checkpoint 映射 |
| `0.5.14` / `0.5.21` / `0.5.23` | 0.5.x 线 | 厂商适配谱系（边界感知命名转换） |

## 2. 特性

**支持**：

1. hpcc 上完整服务栈：`/generate`、`/v1/chat/completions`（OpenAI 兼容）、health/metadata 端点；
2. JIT CUDA 内核经 cu-bridge（`nvcc`→`cucc`→htcc）编译，htcc 拒绝的内联 PTX 辅助函数（`=f`/`=h` 约束、libdevice `__nv_*` 符号）带 `__HPCC__` 软件回退；
3. 低共享内存 attention（64 KB/block）：extend/decode attention、QSA 稀疏 GQA prefill、GDN 分块递推的 hpcc 门控 tile/流水分支；
4. Qwen4-MoE checkpoint 映射到原生 Qwen4-Exp 实现（`qwen4_moe` → `qwen4_exp`，typed 子配置保留）；
5. `sgl_kernel` 算子命名空间由 hcoplib 提供（编译算子基底）+ 纯 Python `sgl_kernel` 前端包；
6. 离线气隙安装闭包（显式 wheel 清单、无依赖解析）。

**不支持 / 已知限制**（详见 AGENTS.md）：

1. hpcc flashinfer（0.2.6）早于 sglang 1.0 急切导入的部分 API → `SGLANG_IS_FLASHINFER_AVAILABLE=false` 将相关路径路由到 Triton/torch；
2. CUDA graphs：decode graph 默认开启（真机验证：长稳 + VLM + tp=2）；prefill graph 在本栈保持关闭（其 capture 路径依赖 NVIDIA 专用包）；逃生口 `--disable-decode-cuda-graph`；
3. Fast（torchvision）图像处理器阻塞前端 GPU 传输 → 用 `--image-processor-backend pil`。

## 3. 功能

核心能力：LLM 服务（连续批处理、OpenAI 兼容 API）、MoE/专家并行服务、投机解码（MTP）、多模态入口。

**测试覆盖**（真机验证；四态清单在 [mars/reports/](mars/reports/)、经 [mars/tests/run_all.sh](mars/tests/run_all.sh) 可复现）：

1. 服务 API（门禁探测面）：`/health`、`/generate`、`/v1/chat/completions` **3/3 = 100%**（Qwen3.5-4B tp=1 与 Qwen4-35B-A3B tp=2：连贯、temp 0 确定性）；其余端点 ⏳；
2. 算子 / 函数 API：triton-mars 广度套件 16/16 maxdiff=0；hcoplib `torch.ops.sgl_kernel.*` 命名空间就位（fused_add_rmsnorm / gelu_and_mul / silu_and_mul / concat_mla_k / rms_norm_dynamic_per_token_quant_custom）；
3. CLI：1.0 启动参数变更已记录（`--disable-cuda-graph` 移除等）；入口点探针入 runner。

## 4. 提示词

```text
Port SGLang to Mars HTHPCC.
Install: offline wheel stack + pip install --no-build-isolation --no-deps .
Verify: bash mars/tests/run_all.sh  (contract probes; SG_LANG_MODEL=... for serve smoke)
```

完整提示词与约束：[AGENTS.md](AGENTS.md)。

## 5. 编译

前置条件：HPCC SDK（`htcc` + cu-bridge 工具链）+ Mars 版 torch 及栈内 wheel（hcoplib / hctlassEx / flash_attn / flashinfer 等，离线 wheelhouse 安装）。

```bash
# 离线：先装栈依赖（torch/triton SDK build、hcoplib、hctlassEx 等）
cd python && SETUPTOOLS_SCM_PRETEND_VERSION=<ver> SGLANG_BUILD_RUST_EXTS=none \
  pip install --no-build-isolation --no-deps .
```

细节（离线闭包、运行时环境）：[AGENTS.md](AGENTS.md)。

## 6. 验证

```bash
bash mars/tests/run_all.sh
```

测试条件：Mars GPU 真卡 + 上述运行时环境（必需 flags 与运行期环境变量见 AGENTS.md）。

## 7. 运行 Demo

```bash
export SGLANG_IS_FLASHINFER_AVAILABLE=false SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK=1
python -m sglang.launch_server --model-path <hf-model> --tp 1 \
  --image-processor-backend pil --disable-prefill-cuda-graph
curl http://127.0.0.1:30000/generate -H 'Content-Type: application/json' \
  -d '{"text":"The capital of France is","sampling_params":{"temperature":0,"max_new_tokens":16}}'
```

1. 必需 flags 与运行期环境变量见 AGENTS.md；
2. 真机验证模型：Qwen3.5-4B（tp=1）、Qwen4-35B-A3B（MoE，tp=2，checkpoint 自动映射）。

## 8. Requirements

1. 硬件：Mars GPU（小模型 tp=1；Qwen4-35B-A3B 级 tp=2）；
2. 软件底线：HTHPCC SDK ≥ 3.10.2.6；torch 2.13+mars；Python 3.12；
3. 关键依赖：

| 依赖 | 版本 | 说明 |
|---|---|---|
| torch（hpcc 构建） | 2.13.0+mars | torch.cuda 兼容面 |
| hcoplib | 栈匹配 | torch.ops.sgl_kernel.* 命名空间 |
| triton（hpcc 构建） | 3.6+mars | JIT 内核 |
| transformers | 5.19.0 | 离线闭包 |

依赖清单：[AGENTS.md](AGENTS.md)（离线构建节）。

## 9. Release 情况

1. 已发布 tag：`v0.5.14` / `v0.5.21` / `v0.5.23` / `v0.5.23.1` / `v1.0.0` / `v1.0.0.1`；Releases 页：https://github.com/mzyuan-metax/sglang-mars/releases；
2. `v1.0.1`：tag 已建、Release 待版本线裁决（main 已按 2026-12-31 分支策略对齐 1.0.1 线）；
3. 许可：Apache-2.0（上游 SGLang）；若对您的研究有帮助，请引用原始工作（见上游仓库引用说明）。

## 10. 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.
