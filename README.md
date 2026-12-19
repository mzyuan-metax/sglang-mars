# sglang-mars

## 概述

**SGLang**（高吞吐、低延迟的 LLM 与多模态模型推理服务框架）的 **Mars HTHPCC（hpcc）源码移植版**：
自上游官方源码完成到 hpcc 工具链（`htcc` 编译器 + `cu-bridge` CUDA 兼容层）的适配，
并已在真实 Mars GPU 上完成编译与功能验证。本分支为对应版本线存档。

> 上游源：[sgl-project/sglang](https://github.com/sgl-project/sglang)（Apache-2.0）。
> **Mars 版本**：`sglang0.5.23-hpcc3.10.2.6`——
> 本仓发布版本标识；其余版本线信息见 tags 与 [AGENTS.md](AGENTS.md)。

## 特性

**支持**：
- 上游服务能力：OpenAI 兼容 HTTP 服务、RadixAttention + continuous batching、
  结构化（grammar/JSON）输出、投机解码、MoE expert parallelism、多种 attention 后端与量化格式
- Qwen4-MoE checkpoint 服务：`qwen4_moe` 类型 checkpoint 映射到原生 Qwen4-Exp 实现（含 MTP 变体）
- 低共享内存 attention：目标设备每 block 仅 64 KB 共享内存，extend / decode / QSA 稀疏
  attention 与 GDN chunked kernel 自动收缩 tile、削减流水级数以纳入预算
- JIT CUDA kernel 兼容：运行时 JIT 经 cu-bridge（nvcc→cucc→htcc）编译；htcc 不支持的
  限定符/约束重定向到数值等价的软件路径或 hcoplib / Triton 实现
- `sgl_kernel` 由 hpcc 栈提供（hcoplib 注册 `torch.ops.sgl_kernel.*`，薄 Python 包前置），非本树编译

**不支持 / 已知限制**：
- 部分 JIT CUDA 路径（如 warp 级激活 kernel）在本栈不启用，改走 hcoplib 实现
- 本栈服务启动需 `--disable-cuda-graph` 与 `--disable-fast-image-processor`（启动示例另指定
  triton attention 后端）；Qwen4-MoE checkpoint 自带 tokenizer/processor 代码，需 `--trust-remote-code`
- 本栈必需的运行时集成开关（flashinfer 兼容 / sgl_kernel 版本检查 / GDN stages）见 [AGENTS.md](AGENTS.md)

**分支与版本特性**：

| 分支 | 版本 | 特性要点 |
|---|---|---|
| `main` | 1.0.0 | 当前版本线；见主分支 README 与 AGENTS.md |
| `0.5.23` | 0.5.23 | 版本线存档：官方源适配；Qwen4-MoE 映射、低共享内存 attention、JIT-CUDA/htcc 兼容 |

## 编译

前置条件：离线（air-gapped）环境；预先在联网机器准备 Mars HTHPCC 栈 wheel
（torch / triton / hcoplib 等）与 Python 依赖闭包，完整清单见 [AGENTS.md](AGENTS.md)。

```bash
# 栈 + Python 依赖，全离线安装
pip install --no-index --find-links <wheelhouse> torch triton hcoplib hctlassEx flash_attn flashinfer apache-tvm-ffi <python-deps>

# sglang 本体（纯 Python wheel，无 build isolation、无依赖解析）
cd python
SETUPTOOLS_SCM_PRETEND_VERSION=<version> SGLANG_BUILD_RUST_EXTS=none \
    pip install --no-build-isolation --no-deps .
```

完整构建环境、依赖与实机注意事项见 [AGENTS.md](AGENTS.md)。

## 验证

Mars GPU 真卡功能验证通过：稠密/混合模型（tp=1）与 Qwen4-MoE（tp=2）的模型加载、服务启动与
文本生成全部通过，输出连贯、事实正确；前向端到端走 triton-mars kernel（attention / GDN /
QSA 稀疏 attention / normalization），JIT CUDA 激活路径路由到 hcoplib。
逐项测试数据与方法见 [AGENTS.md](AGENTS.md)。

## 运行

运行环境设置（SDK 路径、库搜索路径、cu-bridge，及本栈必需的集成开关）见 [AGENTS.md](AGENTS.md)；
确保 venv 的 `bin` 在 PATH 上（triton JIT 依赖 `ninja`）。

```bash
# 稠密 / 混合模型，单卡：
python -m sglang.launch_server --model-path <model-dir> \
    --host 127.0.0.1 --port 30000 --tp 1 \
    --mem-fraction-static 0.75 --context-length 4096 \
    --disable-cuda-graph --disable-fast-image-processor --attention-backend triton

# Qwen4-MoE，双卡（checkpoint 自带 tokenizer/processor 代码，需 --trust-remote-code）：
CUDA_VISIBLE_DEVICES=0,1 python -m sglang.launch_server \
    --model-path <model-dir> \
    --host 127.0.0.1 --port 30001 --tp 2 \
    --mem-fraction-static 0.90 --context-length 2048 \
    --disable-cuda-graph --disable-fast-image-processor --attention-backend triton \
    --trust-remote-code
```

- Demo 案例：OpenAI 兼容 `/v1/chat/completions` 与原生 `/generate` 端点
- 模型：Qwen3.5-4B（hybrid GDN，bf16，tp=1）；Qwen4-35B-A3B（MoE+GDN+QSA，bf16，tp=2）
- 算子性能：前向端到端走 triton-mars kernel，无独立算子基准

## Release 情况

各版本以 tag 发布，预编译 wheel 见附件；见 [Releases](../../releases) 页。
许可与引用：见 [LICENSE](LICENSE)（Apache-2.0，保留上游许可证）；
若对您的研究有帮助，请引用原始工作（见上游仓库的引用说明）。

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.
