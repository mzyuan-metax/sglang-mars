# sglang-mars

## 概述

**SGLang**（高吞吐、低延迟的 LLM 与多模态模型推理服务框架）的 **Mars HTHPCC（hpcc）源码移植版**：
保持 SGLang 算法与接口，完成到 hpcc 工具链（`htcc` 编译器 + `cu-bridge` CUDA 兼容层）的适配，
并已在真实 Mars GPU 上完成编译与功能验证。本分支为对应版本线存档。

> 上游源：[sgl-project/sglang](https://github.com/sgl-project/sglang)（Apache-2.0）。
> **Mars 版本**：`sglang0.5.14-hpcc3.10.2.6`——
> 本仓发布版本标识；其余版本线信息见 tags 与 [AGENTS.md](AGENTS.md)。

## 特性

**支持**：
- RadixAttention：跨请求自动 KV-cache 前缀复用
- 结构化输出：语法约束解码（xgrammar 后端）
- Chunked prefill + 零开销 CPU 调度器（continuous batching）
- 量化：W8A8（INT8 权重 + 激活）等方案
- 多 GPU 并行：tensor / pipeline / data / expert parallelism
- 多模态支持（视觉语言模型、音频等）
- OpenAI 兼容 HTTP 服务与原生 `/generate` API

**不支持 / 已知限制**：
- FP8 / FP4 量化在本栈暂不支持
- `sgl-kernel` 为纯 Python API 层：编译算子由 `hcoplib` 提供（注册 `torch.ops.sgl_kernel.*`
  命名空间），sglang / sgl-kernel 本身无 C++/CUDA 编译；Triton kernel 运行时 JIT 编译
- 可选融合算子库（hctlassEx / hcoplib 自定义算子 / deep_gemm）默认守护，缺包时相关路径保持休眠
- 本栈服务启动需 `--disable-fast-image-processor`；triton JIT 依赖 venv 内的 `ninja`（须在 PATH）

**分支与版本特性**：

| 分支 | 版本 | 特性要点 |
|---|---|---|
| `main` | 1.0.0 | 当前版本线；见主分支 README 与 AGENTS.md |
| `0.5.14` | 0.5.14 | 版本线存档：离线安装加固；sgl-kernel 纯 Python API 层 |

## 编译

前置条件：离线（air-gapped）环境；预先在联网机器准备 Mars HTHPCC 栈 wheel
（torch / triton / hcoplib 等）与 Python 依赖闭包，完整清单见 [AGENTS.md](AGENTS.md)。

```bash
# 栈 + Python 依赖，全离线安装
pip install --no-index --find-links <wheelhouse> torch triton hcoplib hctlassEx flash_attn flashinfer <python-deps>

# sgl-kernel（纯 Python API 层，编译算子由 hcoplib 提供）
pip install --no-build-isolation --no-deps sgl-kernel/

# sglang 本体（纯 Python wheel，无 C++/CUDA 编译）
cd python
SETUPTOOLS_SCM_PRETEND_VERSION=<version> SGLANG_BUILD_RUST_EXTS=none \
    pip install --no-build-isolation --no-deps .
```

完整构建环境、依赖与实机注意事项见 [AGENTS.md](AGENTS.md)。

## 验证

Mars GPU 真卡功能验证通过：依赖离线安装、导入、服务启动、模型加载与文本生成
（`/generate` 与 OpenAI 兼容接口）全部通过，输出连贯且在 temperature 0 下确定性复现；
triton 功能套件全数通过。逐项测试数据与方法见 [AGENTS.md](AGENTS.md)。

## 运行

运行环境设置（SDK 路径、库搜索路径、cu-bridge）见 [AGENTS.md](AGENTS.md)；
确保 venv 的 `bin` 在 PATH 上（triton JIT 依赖 `ninja`）。

```bash
python -m sglang.launch_server \
    --model-path <model-dir> \
    --host 127.0.0.1 --port 30000 --tp 1 \
    --mem-fraction-static 0.75 \
    --context-length 4096 \
    --disable-cuda-graph \
    --disable-fast-image-processor
```

`--disable-fast-image-processor` 在本栈为必需项（原因见 [AGENTS.md](AGENTS.md)）；
启动示例同时禁用 cuda-graph。

```bash
curl http://127.0.0.1:30000/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "default",
  "messages": [{"role": "user", "content": "What is 2+3? Answer briefly."}],
  "max_tokens": 32,
  "temperature": 0
}'
```

- Demo 案例：OpenAI 兼容 `/v1/chat/completions` 与原生 `/generate`、`/health` 端点
- 模型：Qwen3.5-4B（hybrid GDN，bf16，tp=1）已验证端到端生成
- 算子性能：前向端到端走 triton kernel（attention / MoE / GDN / normalization），无独立算子基准

## Release 情况

各版本以 tag 发布，预编译 wheel 见附件；见 [Releases](../../releases) 页。
许可与引用：见 [LICENSE](LICENSE)（Apache-2.0，保留上游许可证）；
若对您的研究有帮助，请引用原始工作（见上游仓库的引用说明）。

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.
