# sglang-mars 构建与验证（HPCC 栈）

Upstream [sgl-project/sglang](https://github.com/sgl-project/sglang) 0.5.14
source (release/v0.5.14 branch), ported to run on **Mars HTHPCC (hpcc)** GPUs.
Built against HPCC SDK 3.10.2.6 + torch 2.13 + Python 3.12.

> **Mars 版本**：`sglang0.5.14-hpcc3.10.2.6`。

## What this port is

The 0.5.14 vendor adaptation (75 files carrying vendor identifiers) converted
to the hpcc stack, plus offline-install hardening:

- **Namespace conversion** (boundary-aware): `mcoplib` → `hcoplib`,
  `mctlassEx` → `hctlassEx` (env-var families likewise), platform detection
  → `is_hpcc()` (`"mars" in torch.__version__`), vendor device gates →
  `Mars*` family (no model-specific names), SDK paths → `/opt/hpcc`
  (cu-bridge, cuda home), wheel version suffix derived from the torch build
  suffix (e.g. `0.4.4+mars3.10.2.6.torch2.13`).
- **Vendor-proprietary imports guarded**: `hctlassEx` (EP-MoE int8 grouped
  GEMM, w8a8 scaled_mm, MLA ScaledGEMM), `hcoplib` (custom_ops fused
  rmsnorm-quant, triton_fused_moe, op/sgl_kernel/sgl_grouped_gemm_cuda),
  `deep_gemm` (runtime-JIT lib) — all wrapped in try/except so the core
  server imports and runs without them; the fused paths stay dormant
  (env flags default off) until the packages are present.
- **Vendor kernel-feature flags defaulted off** (the custom-kernel paths they
  gate are not part of this build).
- **Cleanup**: vendor ops tooling (`mx-ext/`), `.github/`, `sgl-kernel-custom/`
  (proprietary kernels, not built), vendor-internal `demo.py`, `tutorial/`,
  vendor test scripts, and one example depending on the proprietary
  `hctlassEx` API removed.
- **JIT kernel macros**: the legacy vendor compiler guard in
  `jit_kernel/csrc/elementwise/concat_mla.cuh` reduced to `__HPCC__`
  (verified: htcc defines `__HPCC__`).

## Architecture note: sgl-kernel is a pure-Python API layer

On this stack the compiled sglang ops come from **hcoplib**
(`hcoplib._C` registers the `torch.ops.sgl_kernel.*` namespace; verified on
real hardware: `fused_add_rmsnorm`, `gelu_and_mul`, `silu_and_mul`,
`concat_mla_k`, `rms_norm_dynamic_per_token_quant_custom` etc. present). The
`sgl-kernel/` directory therefore packages as a pure-Python wheel (the
setuptools backend; upstream's scikit-build-core CMake flow is not used here).

## Offline build & install (air-gapped host)

```bash
# 1. deps: download wheels locally (cp312/manylinux), rsync to host
#    (numpy==1.26.4, transformers==5.12.0, xgrammar==0.1.32, torchao==0.9.0,
#     compressed-tensors==0.15.0.1 (+loguru), pandas==2.2.3, IPython closure,
#     dill, setuptools-scm<9, ... plus torch runtime deps)
# 2. venv
/opt/conda/bin/python3.12 -m venv <venv>
# 3. stack wheels (offline): torch/triton (SDK build), hcoplib, hctlassEx,
#    flash_attn, flashinfer, flash_linear_attention, ... from the local
#    wheelhouse dirs; then:
pip install --no-index --find-links <wheelhouse> \
    torch triton hcoplib hctlassEx flash_attn flashinfer <deps...>
# 4. source packages (no build isolation)
#    Wheel versions carry the stack suffix as <upstream>+<stack> (e.g.
#    0.5.14+mars3.10.2.6), consistent with the other stack repos. The suffix
#    is derived from the torch build suffix by python/tools/get_version_tag.py;
#    for a non-git build pass the full version via SETUPTOOLS_SCM_PRETEND_VERSION.
pip install --no-build-isolation --no-deps sgl-kernel/   # -> sglang-kernel 0.4.4+mars3.10.2.6.torch2.13.0
cd python && SETUPTOOLS_SCM_PRETEND_VERSION=0.5.14+mars3.10.2.6 \
    SGLANG_BUILD_RUST_EXTS=none pip install --no-build-isolation --no-deps .
```

Runtime env (torch keys hpcc integrations off `HPCC_PATH`):

```bash
export LD_LIBRARY_PATH=/opt/hpcc/lib:/opt/hpcc/htgpu_llvm/lib:/opt/hpcc/ompi/lib:<venv>/lib/python3.12/site-packages/torch/lib
export HPCC_PATH=/opt/hpcc
export CUDA_HOME=<cu-bridge dir>   # needed by tvm-ffi JIT helpers
```

## Real-hardware verification

Verified on Mars-series hardware (HPCC SDK 3.10.2.6, torch 2.13.0+mars3.10.2.6,
Python 3.12), Qwen3.5-4B (hybrid GDN, bf16):

| stage | result |
|---|---|
| dependency install (120+ wheels, fully offline) | PASS |
| `import sglang` / `sglang.srt.entrypoints.http_server` / `sgl_kernel` | PASS |
| server launch (`launch_server`, tp=1, cuda-graph disabled) | PASS (Uvicorn up) |
| model load (Qwen3.5-4B, 48GB resident, KV/mamba caches allocated) | PASS |
| text generation (`/generate`, `/v1/chat/completions`) | PASS |

Generation is verified working: `/generate` and the OpenAI chat endpoint both
return coherent completions (Qwen3.5-4B, bf16), deterministic at temperature 0,
stable across repeated requests. The full forward exercises the triton-mars
kernels (attention / MoE / GDN linear attention / normalization) end to end.

Two runtime settings are **required** for serving on this stack (both are
environment/integration issues, not kernel defects — see below):

1. `--disable-fast-image-processor` — the fast (torchvision) image processor
   runs its preprocessing on the GPU (`image.to("cuda:<id>")`) inside the
   frontend (HTTP/tokenizer) process. On this stack that device transfer in the
   frontend process blocks indefinitely in the driver (`htos_wait_event`) while
   the scheduler holds its own GPU context, which in turn starves the server's
   health checks and trips the watchdog. Disabling the fast processor keeps
   image preprocessing off the frontend's GPU path and serving works.
2. The venv's `bin` must be on `PATH` — triton's JIT compilation shells out to
   `ninja`, which lives in `<venv>/bin`; without it the first model forward
   fails with `FileNotFoundError: 'ninja'`.

**triton-mars validation (the forward pass itself is sound).** The earlier
"forward-pass hang" was isolated to the two items above plus GPU contention,
not the kernels: a broad triton-mars 3.6 functional suite passes 16/16 with
max diff 0.0 on a non-contended GPU — elementwise add (fp16/bf16/fp32), row
reduction, `tl.dot` matmul (fp16/bf16 x 3 shapes), softmax, atomic add, and
matmul across num_warps 1/2/4/8 — and the GDN fla kernels run standalone with
the model's real dims (HV=32, K=V=128). The `htkwCreateQueueBlock ...
type:21 (HT_QUEUE_COMPUTE_MQL)` driver retries seen during debugging only
appear when several processes/contexts contend for the same GPU; they do not
occur in a clean single-server run.

Runtime note: pkill/pgrep patterns containing `sglang` match the operator's
own shell over SSH — use bracket-trick patterns (`launch_[s]erver`) or kill
by explicit PID.

## License

Preserves the upstream license — see [`LICENSE`](LICENSE).
