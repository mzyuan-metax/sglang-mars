# sglang-mars

[English](README.md)

## 概述

**SGLang** 是高性能 LLM 推理与服务框架，提供高吞吐的推理内核、连续批处理调度与 OpenAI 兼容服务接口。本仓是 SGLang 的 **Mars HTHPCC（hpcc）源码移植版**：保持 SGLang 算法与接口，完成到 hpcc 工具链（`htcc` 编译器 + `cu-bridge` CUDA 兼容层）的适配，并已在真实 Mars GPU 上完成编译与功能验证。

> 上游源：[sgl-project/sglang](https://github.com/sgl-project/sglang)（Apache-2.0）。
> 版本线与发布标识（含 SDK 版本）见 [AGENTS.md](AGENTS.md) 与 tags。

## 特性

**支持**：
- 官方源码谱系（非厂商分支）完整移植到 hpcc 栈，服务栈经 CUDA 兼容面运行于 hpcc torch 构建；
- JIT CUDA 内核经 cu-bridge（`nvcc`→`cucc`→`htcc`）工具链编译，htcc 不支持的 CUDA 特性均有软件回退（内联 PTX 辅助函数、libdevice 数学函数、act-and-mul 激活内核路由到栈内 sgl_kernel）；
- 低共享内存 attention 适配：extend/decode attention、QSA 稀疏 GQA prefill、GDN 分块递推按 hpcc 共享内存上限收缩 tile/流水；
- Qwen4-MoE checkpoint 映射：`qwen4_moe` 配置自动映射到原生 Qwen4-Exp 实现（含 MTP）；
- sgl_kernel 由 Mars 栈（hcoplib）供包，无需从本树构建；
- `/generate` 与 OpenAI 兼容接口（`/v1/chat/completions`）端到端服务；
- 真卡验证模型：Qwen3.5-4B（hybrid GDN，bf16，tp=1）、Qwen4-35B-A3B（MoE+GDN+QSA，bf16，tp=2）。

**不支持 / 已知限制**：
- flashinfer attention 后端未使用（hpcc flashinfer 版本早于上游急切导入的部分 API，相关路径路由到 Triton/torch）；
- 少量 JIT CUDA 辅助内核在 htcc 下编译失败，自动回退 Triton/torch 实现（生成结果不受影响）；
- 上游 CLI 变更需适配：`--disable-cuda-graph` 已移除（改用 `--disable-decode-cuda-graph --disable-prefill-cuda-graph`），`--disable-fast-image-processor` 已移除（改用 `--image-processor-backend pil`）。

**分支与版本特性**：

| 分支 | 版本 | 特性要点 |
|---|---|---|
| `main` | 跟随上游 main | 跟官方 main 线；hpcc 适配沿用已验证的 1.0.1 移植基线 |
| `1.0.1` | 1.0.1 | 官方源码 + hpcc 适配（JIT/htcc 兼容、低共享内存 attention、Qwen4-MoE 原生） |
| `1.0.0` | 1.0.0 | 官方源码 + hpcc 适配（JIT/htcc 兼容、低共享内存 attention、Qwen4-MoE 映射） |
| `0.5.23` | 0.5.23 | 历史版本线 |
| `0.5.21` | 0.5.21 | 历史版本线 |
| `0.5.14` | 0.5.14 | 历史版本线 |

## 编译

前置条件：HPCC SDK（`htcc` + cu-bridge 工具链）+ Mars 版 torch 及栈内 wheel（hcoplib / hctlassEx / flash_attn / flashinfer 等，离线 wheelhouse 安装）。

```bash
# 离线安装栈依赖（torch / triton / hcoplib 等，清单见 AGENTS.md）
pip install --no-index --find-links <wheelhouse> torch triton hcoplib hctlassEx flash_attn flashinfer apache-tvm-ffi
cd python
SETUPTOOLS_SCM_PRETEND_VERSION=<version> SGLANG_BUILD_RUST_EXTS=none \
    pip install --no-build-isolation --no-deps .
```

完整构建环境、依赖与实机注意事项见 [AGENTS.md](AGENTS.md)。

## 验证

```bash
python -c "import sglang"   # 依赖安装与导入冒烟
```

测试条件：Mars GPU 真卡 + 上述运行时环境（必需 flags 与运行期环境变量见 AGENTS.md）。端到端功能测试通过：bf16 模型加载后经 `/generate` 与 OpenAI 兼容接口生成，输出连贯正确（temp 0 确定性）；逐项实测数据见 [AGENTS.md](AGENTS.md)。

## 运行

```bash
python -m sglang.launch_server --model-path <model-path> --tp <N> \
    --image-processor-backend pil \
    --disable-decode-cuda-graph --disable-prefill-cuda-graph
```

- 必需 flags：`--image-processor-backend pil`（图像预处理避开前端 GPU 路径）与 `--disable-decode-cuda-graph --disable-prefill-cuda-graph`（本栈稳定性）；Qwen4 系真实权重另需 `--trust-remote-code`；运行期环境变量（flashinfer 开关、sgl_kernel 版本检查、GDN 分块等）见 AGENTS.md。
- 模型：Qwen3.5-4B（tp=1）、Qwen4-35B-A3B（MoE，tp=2，checkpoint 自动映射）真卡验证通过。
- 算子性能：未开展专项基准（如实标注）；前向覆盖 attention / GDN 线性注意力 / 归一化等 triton-mars 内核路径。

## Release 情况

各版本以 tag 发布，预编译 wheel 见附件；见 [Releases](../../releases) 页。
许可与引用：见 [LICENSE](LICENSE)（Apache-2.0，保留上游许可证）；若对您的研究有帮助，请引用原始工作（见上游 [sgl-project/sglang](https://github.com/sgl-project/sglang) 仓库的引用说明）。

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.
