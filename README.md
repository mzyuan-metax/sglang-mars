# sglang-mars

[中文版](README_CN.md)

## 1. Overview

SGLang is a high-performance LLM inference and serving framework with
high-throughput kernels, continuous-batching scheduling and an OpenAI-compatible
service interface. This repository is the **Mars HTHPCC (hpcc) source port** of
SGLang: algorithms and interfaces are preserved while the tree is adapted to
the hpcc toolchain (`htcc` compiler + `cu-bridge` CUDA compatibility layer),
with compilation and functional verification completed on real Mars GPU
hardware.

> Upstream source: [sgl-project/sglang](https://github.com/sgl-project/sglang) (Apache-2.0).
> Version line and release identifiers (incl. SDK version) live in
> [AGENTS.md](AGENTS.md) and tags.

### Versions

| Branch | Version | Highlights |
|---|---|---|
| `main` | 1.0.1 | Latest ported version line (aligned to `1.0.1`, 2026-12-31 branch policy) |
| `1.0.1` | 1.0.1 | Official-source port: JIT/htcc compatibility, 64KB-smem attention tiles, Qwen4-MoE checkpoint mapping |
| `1.0.0` | 1.0.0 | Official-source port: JIT/htcc compatibility, 64KB-smem attention tiles, Qwen4-MoE checkpoint mapping |
| `0.5.14` / `0.5.21` / `0.5.23` | 0.5.x lines | Vendor-adapted lineage (boundary-aware naming conversion) |

## 2. Features

**Supported**:
- Full serving stack on hpcc: `/generate`, `/v1/chat/completions` (OpenAI
  compatible), health/metadata endpoints
- JIT CUDA kernels via cu-bridge (`nvcc`→`cucc`→htcc) with `__HPCC__`
  software fallbacks for htcc-rejected inline-PTX helpers (`=f`/`=h`
  constraints, libdevice `__nv_*` symbols)
- Low-shared-memory attention (64 KB/block): hpcc-gated tile/pipelining
  branches for extend/decode attention, QSA sparse GQA prefill, GDN chunked
  recurrence
- Qwen4-MoE checkpoint mapping onto the native Qwen4-Exp implementation
  (`qwen4_moe` → `qwen4_exp`, typed sub-configs preserved)
- `sgl_kernel` op namespace supplied by hcoplib (compiled-operator substrate);
  pure-Python `sgl_kernel` front-end package
- Offline air-gapped install closure (explicit wheel list, no dependency
  resolution)

**Not supported / known limitations** (AGENTS.md):
- hpcc flashinfer (0.2.6) predates APIs sglang 1.0 imports eagerly →
  `SGLANG_IS_FLASHINFER_AVAILABLE=false` routes those paths to Triton/torch
- CUDA graphs: decode graph ON by default (real-hardware validated: soak +
  VLM + tp=2); prefill graph stays off on this stack (its capture path
  requires an NVIDIA-only package). Escape hatch:
  `--disable-decode-cuda-graph`
- Fast (torchvision) image processor blocks frontend GPU transfer →
  `--image-processor-backend pil`

## 3. Functionality

Core capabilities: LLM serving (continuous batching, OpenAI-compatible API),
MoE/expert-parallel serving, speculative decoding (MTP), multimodal entry
points.

**Test coverage** (real-machine verified; four-state lists in
[mars/reports/](mars/reports/), reproducible via
[mars/tests/run_all.sh](mars/tests/run_all.sh)):

- Service API (gate-probed surface): `/health`, `/generate`,
  `/v1/chat/completions` **3/3 = 100%** (Qwen3.5-4B tp=1 and Qwen4-35B-A3B
  tp=2: coherent, deterministic at temp 0); remaining endpoints ⏳.
- Operators / function API: triton-mars breadth suite 16/16 maxdiff=0;
  hcoplib `torch.ops.sgl_kernel.*` namespace in place (fused_add_rmsnorm /
  gelu_and_mul / silu_and_mul / concat_mla_k /
  rms_norm_dynamic_per_token_quant_custom).
- CLI: 1.0 launch-flag changes documented (`--disable-cuda-graph` removed etc.);
  entry-point probe in runner.

## 4. Prompt

```text
Port SGLang to Mars HTHPCC.
Install: offline wheel stack + pip install --no-build-isolation --no-deps .
Verify: bash mars/tests/run_all.sh  (contract probes; SG_LANG_MODEL=... for serve smoke)
```

Full prompt and constraints: [AGENTS.md](AGENTS.md).

## 5. Build

```bash
# offline: stack wheels first (torch/triton SDK build, hcoplib, hctlassEx, ...)
cd python && SETUPTOOLS_SCM_PRETEND_VERSION=<ver> SGLANG_BUILD_RUST_EXTS=none \
  pip install --no-build-isolation --no-deps .
```

Details (offline closure, runtime env): [AGENTS.md](AGENTS.md).

## 6. Verify

```bash
bash mars/tests/run_all.sh
```

## 7. Run (Demo)

```bash
export SGLANG_IS_FLASHINFER_AVAILABLE=false SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK=1
python -m sglang.launch_server --model-path <hf-model> --tp 1 \
  --image-processor-backend pil --disable-prefill-cuda-graph
curl http://127.0.0.1:30000/generate -H 'Content-Type: application/json' \
  -d '{"text":"The capital of France is","sampling_params":{"temperature":0,"max_new_tokens":16}}'
```

## 8. Requirements

- Hardware: Mars GPU (tp=1 small models; tp=2 for Qwen4-35B-A3B class)
- Software floor: HTHPCC SDK ≥ 3.10.2.6; torch 2.13+mars; Python 3.12
- Key dependencies:

| Dependency | Version | Notes |
|---|---|---|
| torch (hpcc build) | 2.13.0+mars | torch.cuda compat surface |
| hcoplib | stack-matched | torch.ops.sgl_kernel.* namespace |
| triton (hpcc build) | 3.6+mars | JIT kernels |
| transformers | 5.19.0 | offline closure |

Dependency file: [AGENTS.md](AGENTS.md) (offline build section).

## 9. Release

1. Published tags: `v0.5.14` / `v0.5.21` / `v0.5.23` / `v0.5.23.1` / `v1.0.0` / `v1.0.0.1`; Releases page:
   https://github.com/mzyuan-metax/sglang-mars/releases
2. `v1.0.1`: tag created; Release pending version-line ruling (main aligned to the 1.0.1 line per the 2026-12-31 branch policy).
3. License: Apache-2.0 (upstream SGLang).

## Disclaimer

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.
