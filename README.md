# sglang-mars

## 概述

**SGLang**（高吞吐、低延迟的 LLM 与多模态模型推理服务框架）的 **Mars HTHPCC（hpcc）源码移植版**：
保持 SGLang 算法与接口，完成到 hpcc 工具链（`htcc` 编译器 + `cu-bridge` CUDA 兼容层）的适配，
并已在真实 Mars GPU 上完成编译与功能验证。本分支为对应版本线存档。

> 上游源：[sgl-project/sglang](https://github.com/sgl-project/sglang)（Apache-2.0）。
> **Mars 版本**：`sglang0.5.21-hpcc3.10.2.6`——
> 本仓发布版本标识；其余版本线信息见 tags 与 [AGENTS.md](AGENTS.md)。

## 特性

**支持**：
- RadixAttention 调度器 + continuous batching
- 结构化（grammar/JSON）输出
- 投机解码（speculative decoding）
- MoE 模型的 expert parallelism
- 多种 attention 后端与量化格式
- OpenAI 兼容 HTTP 服务与原生 `/generate` API
- `sgl_kernel` 由 hpcc 栈提供（hcoplib 注册 `torch.ops.sgl_kernel.*`，薄 Python 包前置），非本树编译

**不支持 / 已知限制**：
- `sgl-kernel` 为纯 Python API 层，sglang / sgl-kernel 本身无 C++/CUDA 编译；Triton kernel 运行时 JIT 编译
- 可选融合算子库（hctlassEx / hcoplib 自定义算子 / deep_gemm）默认守护，缺包时相关路径保持休眠
- `mars_sol_attn`（仅 multimodal_gen）构建在本栈优雅跳过（其架构 id 非合法 htcc 目标），文本生成不受影响
- 本栈服务启动需 `--disable-cuda-graph` 与 `--disable-fast-image-processor`（启动示例另指定 triton attention 后端）

**分支与版本特性**：

| 分支 | 版本 | 特性要点 |
|---|---|---|
| `main` | 1.0.0 | 当前版本线；见主分支 README 与 AGENTS.md |
| `0.5.21` | 0.5.21 | 版本线存档：hpcc 运行时修复（sol_attn 跳过 / deep_gemm 守护 / KV 池 `_is_hpcc`） |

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

Mars GPU 真卡功能验证通过：依赖离线安装、导入、服务启动、模型加载与文本生成
（`/generate` 与 OpenAI 兼容接口）全部通过，输出连贯且在 temperature 0 下确定性复现。
逐项测试数据与方法见 [AGENTS.md](AGENTS.md)。

## 运行

运行环境设置（SDK 路径、库搜索路径、cu-bridge，及本栈必需的 `SGLANG_IS_FLASHINFER_AVAILABLE=false`、
`SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK=1`、`SGLANG_GDN_CHUNK_H_NUM_STAGES=1`）见 [AGENTS.md](AGENTS.md)；
确保 venv 的 `bin` 在 PATH 上（triton JIT 依赖 `ninja`）。

```bash
python -m sglang.launch_server --model-path <model-dir> \
    --host 127.0.0.1 --port 30000 --tp 1 \
    --mem-fraction-static 0.75 --context-length 4096 \
    --disable-cuda-graph --disable-fast-image-processor --attention-backend triton
```

`--disable-fast-image-processor` 与 `--disable-cuda-graph` 在本栈为实质必需项（原因见
[AGENTS.md](AGENTS.md)）；启动示例指定 triton attention 后端。

```bash
curl http://127.0.0.1:30000/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "qwen",
  "messages": [{"role": "user", "content": "Hello"}],
  "temperature": 0,
  "max_tokens": 64
}'
```

- Demo 案例：OpenAI 兼容 `/v1/chat/completions` 与原生 `/generate` 端点
- 模型：Qwen3.5-4B（hybrid GDN，bf16，tp=1）已验证端到端生成
- 算子性能：前向端到端走 triton-mars kernel（attention / GDN / normalization），无独立算子基准

## Release 情况

各版本以 tag 发布，预编译 wheel 见附件；见 [Releases](../../releases) 页。
许可与引用：见 [LICENSE](LICENSE)（Apache-2.0，保留上游许可证）；
若对您的研究有帮助，请引用原始工作（见上游仓库的引用说明）。

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.
