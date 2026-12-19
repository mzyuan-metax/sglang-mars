# sglang-mars 构建与验证（HPCC 栈）

Upstream [sgl-project/sglang](https://github.com/sgl-project/sglang) **v0.5.23** (official tag),
ported to run on **Mars HTHPCC (hpcc)** GPUs. Built against HPCC SDK 3.10.2.6 + torch 2.13 +
Python 3.12, verified on 2× Mars-series accelerators.

> **Mars 版本**：`sglang0.5.23-hpcc3.10.2.6`。

## What this port is

The **official** v0.5.23 source (not a vendor branch) adapted to the hpcc stack. The upstream
serving stack is largely device-agnostic and runs on the hpcc torch build through its
CUDA-compatible surface; the adaptation concentrates on the Qwen4 checkpoint mapping,
low-shared-memory attention kernels, JIT-CUDA/htcc compatibility, and offline dependency
versions.

- **Qwen4-MoE checkpoint mapping.** `model_type: qwen4_moe` /
  `Qwen4MoeForConditionalGeneration` checkpoints are remapped onto the native Qwen4-Exp
  implementation. `hf_transformers/common.py` registers a `_Qwen4MoeConfig(Qwen4ExpConfig)`
  (so `AutoConfig` resolves `qwen4_moe`); `hf_transformers/config.py` rewrites the loaded
  config onto `qwen4_exp` / `Qwen4ExpForConditionalGeneration` (typed sub-configs preserved).
  The existing `models/qwen4_exp.py` (+ MTP) then serves them.

- **Low-shared-memory attention (64 KB/block).** The target reports compute capability 8.0
  but provides only 64 KB shared memory per block (NVIDIA sm80 has 160 KB+). hpcc-gated
  branches shrink tiles / pipelining so each Triton kernel fits:
  - `kernels/ops/attention/extend_attention.py` — `_is_hpcc` tile branch (smaller
    `BLOCK_M/BLOCK_N`).
  - `kernels/ops/attention/decode_attention.py` — grouped decode `BLOCK = 16`, `num_stages = 1`.
  - `srt/layers/attention/qsa/sparse_attn.py` — `_get_best_config` caps `block_n ≤ 32` and
    forces `num_stages = 1` for the QSA sparse GQA prefill.
  - GDN chunked recurrence — `SGLANG_GDN_CHUNK_H_NUM_STAGES=1` (env knob already in upstream).

- **JIT CUDA / htcc compatibility.** JIT kernels compile via the cu-bridge `nvcc`→`cucc`→htcc
  toolchain (`CUDA_HOME` must point at the cu-bridge). htcc lacks a few CUDA features the
  upstream kernels use; affected paths are redirected:
  - `kernels/jit/utils/arch.py` — injects `-D__grid_constant__=` on hpcc (qualifier is a
    parameter hint; params pass by value).
  - `kernels/jit/utils/compile/toolchain.py` — `base_link_flags` links `-lruntime_cu` from
    `$HPCC_PATH/lib` instead of NVIDIA's `libcudart` (absent here).
  - `kernels/jit/csrc/attention/qsa_indexer.cuh` — the `eager_round` bf16/fp16 PTX uses the
    16-bit `=h` asm constraint, which htcc rejects; `__HPCC__` now selects the equivalent
    software round-trip.
  - `srt/layers/activation.py` — the JIT CUDA activation relies on `%%laneid` warp PTX and a
    32-thread warp model (target uses 64-thread warps); `_jit_act_supported` returns False on
    hpcc so activation routes to the hcoplib-backed `sgl_kernel` implementation.

- **Dependency versions** (offline closure): `transformers==5.19.0`,
  `tokenizers>=0.23.1,<0.24.0`, `xgrammar==0.2.7` (plus the usual numpy/packaging/pyyaml/
  regex/safetensors/tqdm/typer/huggingface-hub closure).

- **sgl_kernel is supplied by the hpcc stack**, not built from this tree (upstream externalized
  it). hcoplib registers the `torch.ops.sgl_kernel.*` namespace; a thin pure-Python `sgl_kernel`
  package front-ends it (normalization ops such as `gemma_rmsnorm`/`rmsnorm` are provided in
  torch, since hcoplib exposes `fused_add_rmsnorm` but not the Gemma-style variants Qwen3.5/Qwen4
  use). Install it from the Mars wheelhouse with the stack wheels.

## Offline build & install (air-gapped host)

```bash
# 1. deps: download wheels locally (cp312/manylinux), rsync to host
#    (transformers==5.19.0, tokenizers 0.23.x, xgrammar==0.2.7, numpy, packaging,
#     pyyaml, regex, safetensors, tqdm, typer, huggingface-hub>=1.31, ... plus the
#     torch runtime closure)
# 2. venv
/opt/conda/bin/python3.12 -m venv <venv>
# 3. stack wheels (offline): torch/triton (SDK build), hcoplib, hctlassEx, flash_attn,
#    flashinfer, flash_linear_attention, apache-tvm-ffi, sgl_kernel, ... from the local
#    wheelhouse dirs; then:
pip install --no-index --find-links <wheelhouse> \
    torch triton hcoplib hctlassEx flash_attn flashinfer apache-tvm-ffi <deps...>
# 4. sglang (no build isolation, no dependency resolution)
cd python && SETUPTOOLS_SCM_PRETEND_VERSION=0.5.23+mars3.10.2.6 \
    SGLANG_BUILD_RUST_EXTS=none pip install --no-build-isolation --no-deps .
```

Wheel versions carry the stack suffix (`0.5.23+mars3.10.2.6`), derived from the torch build
suffix; for a non-git build pass the full version via `SETUPTOOLS_SCM_PRETEND_VERSION`.

Runtime env (torch keys hpcc integrations off `HPCC_PATH`):

```bash
export LD_LIBRARY_PATH=/opt/hpcc/lib:/opt/hpcc/htgpu_llvm/lib:/opt/hpcc/ompi/lib:<venv>/lib/python3.12/site-packages/torch/lib
export HPCC_PATH=/opt/hpcc
export CUDA_HOME=<cu-bridge dir>            # JIT kernel compilation (nvcc->cucc->htcc)
export PATH=<venv>/bin:/opt/hpcc/bin:$PATH  # triton JIT shells out to ninja (in venv/bin)
export SGLANG_IS_FLASHINFER_AVAILABLE=false # hpcc flashinfer predates APIs sglang 0.5.23 imports
export SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK=1  # sgl_kernel comes from hcoplib, not PyPI
export SGLANG_GDN_CHUNK_H_NUM_STAGES=1      # GDN chunked kernel: fit 64KB shared memory
```

## Real-hardware verification

Verified on Mars-series hardware (HPCC SDK 3.10.2.6, torch 2.13.0+mars3.10.2.6, Python 3.12):

| model | config | stage | result |
|---|---|---|---|
| Qwen3.5-4B (hybrid GDN, bf16) | tp=1 | dependency install / `import sglang` / launch / model load / `/generate` / `/v1/chat/completions` | PASS — coherent, deterministic at temp 0, stable across repeats |
| Qwen4-35B-A3B (MoE 256 experts + GDN + QSA, bf16, 106 GB) | tp=2 | model load / launch / `/generate` | PASS — coherent, factually correct |

Generation is verified working on both: `/generate` and the OpenAI chat endpoint return
coherent completions. The forward exercises the triton-mars kernels (attention / GDN linear
attention / QSA sparse attention / normalization) end to end.

Qwen4-MoE checkpoints ship custom tokenizer/processor code, so launching them requires
`--trust-remote-code` (the model body itself uses sglang's own `qwen4_exp.py`).

Required runtime settings (environment/integration issues, not kernel defects):

1. `--disable-fast-image-processor` — the fast (torchvision) image processor runs GPU
   preprocessing in the frontend (HTTP/tokenizer) process; that device transfer blocks in the
   driver on this stack and starves the health checks. Disabling it keeps preprocessing off the
   frontend GPU path.
2. `--disable-cuda-graph` — graphs are disabled for stability on this stack.
3. The venv's `bin` must be on `PATH` — triton's JIT shells out to `ninja` (in `<venv>/bin`).
4. `SGLANG_IS_FLASHINFER_AVAILABLE=false` — hpcc's flashinfer (0.2.6) predates many APIs
   sglang 0.5.23 imports eagerly (NVFP4/MXFP4 quantization, `comm.mnnvl`, etc.); disabling it
   routes those paths to Triton/torch. The flashinfer attention backend is not used (triton
   backend is selected explicitly).
5. `SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK=1` — `sgl_kernel` is provided by hcoplib (versioned
   for the hpcc stack), not the PyPI `sglang-kernel` release sglang's version gate expects.

Non-fatal fallbacks observed (generation still correct): a couple of JIT CUDA helpers (e.g. a
KV-cache staging kernel, some `utils.cuh` lane-id paths) fail to compile under htcc and sglang
falls back to its Triton/torch implementations.

triton-mars validation: the triton-mars 3.6 functional suite passes (elementwise, row
reduction, `tl.dot`, softmax, atomics, matmul across num_warps) with max diff 0.0 on a
non-contended GPU; the GDN/QSA/attention Triton kernels run with the models' real dimensions.

Runtime note: pkill/pgrep patterns containing `sglang` match the operator's own shell over SSH —
use bracket-trick patterns (`launch_[s]erver`) or kill by explicit PID.

## License

Preserves the upstream license — see [`LICENSE`](LICENSE). The unmodified upstream README is
kept as [`README.upstream.md`](README.upstream.md).