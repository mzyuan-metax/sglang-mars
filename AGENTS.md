# sglang-mars 构建与验证（HPCC 栈）

Upstream [sgl-project/sglang](https://github.com/sgl-project/sglang) **v0.5.21** source (the
vendor-adapted release branch), ported to run on **Mars HTHPCC (hpcc)** GPUs. Built against
HPCC SDK 3.10.2.6 + torch 2.13 + Python 3.12, verified on Mars-series hardware.

> **Mars 版本**：`sglang0.5.21-hpcc3.10.2.6`。

## What this port is

The v0.5.21 vendor adaptation (~558 files carrying vendor identifiers) converted to the hpcc
stack, plus offline-install hardening. The source stack and hpcc are namespace-isomorphic — the
only substantive difference is the vendor prefix (`mc/mx` → `hc/ht/hpcc`) — so the port is a
boundary-aware rename, not a from-scratch adaptation:

- **Namespace conversion** (boundary-aware): `mcoplib` → `hcoplib`, `mctlass*` → `hctlass*`
  (env-var families likewise, → `HCTCLASS*`/`HPCC_SGLANG`), platform detection → `is_hpcc()`
  (`"mars" in torch.__version__`), vendor env-var families → `HPCC_*`, SDK paths → `/opt/hpcc`
  (cu-bridge, cuda home), device tooling `mx-*` → `ht-*` (`ht-smi`/`ht-cmi`), vendor compiler
  `mxcc` → `htcc`, wheel version suffix derived from the torch build suffix. File/dir renames
  cover the vendor-named device-order helper, the SOL-attention kernel directory, the `.hpcc`
  kernel sources, the compat header and the bindings unit — all renamed to their hpcc
  equivalents. Four unresolved merge conflicts shipped in the export (all empty-HEAD/CHANGE
  side) were resolved keeping the CHANGE side.

- **Vendor-proprietary imports guarded** (try/except → `None`, so the core server imports and
  runs without them): `hctlassEx` (EP-MoE int8 grouped GEMM, w8a8 scaled_mm, MLA ScaledGEMM),
  `hcoplib` (custom_ops fused rmsnorm-quant, triton_fused_moe, op/sgl_kernel/sgl_grouped_gemm_cuda),
  `deep_gemm` (runtime-JIT lib). Vendor kernel-feature flags default OFF (the custom-kernel
  paths they gate are not part of this build).

- **Cleanup**: vendor ops tooling, `.github/`, `NOTICE.txt` removed; legacy vendor compiler
  guards in the JIT kernels reduced to `__HPCC__` (htcc defines `__HPCC__`); vendor copyright
  headers deleted; device-model comments scrubbed. Final tree passes a vendor-identifier sweep
  with zero real hits.

- **sgl-kernel is a pure-Python API layer** supplied by the hpcc stack (hcoplib), not built from
  this tree — upstream v0.5.21 externalized it (the `sglang-kernel` pin is left as metadata).
  hcoplib._C registers the `torch.ops.sgl_kernel.*` namespace; a thin pure-Python `sgl_kernel`
  package front-ends it. The Gemma-style normalization ops that Qwen3.5/Qwen4 use
  (`gemma_rmsnorm`/`rmsnorm`/`gemma_fused_add_rmsnorm`) are provided in torch, since hcoplib
  exposes `fused_add_rmsnorm` but not those variants.

## hpcc runtime fixes (beyond the rename)

Needed to actually run the server on this stack:

- `kernels/mars_sol_attn/build_hook.py` — the SOL attention extensions back `multimodal_gen`
  (image/video) attention, not text generation. Their build script defaults to vendor arch ids
  that are not valid htcc targets, so the build now warns and skips instead of aborting the
  whole sglang wheel build. Text generation is unaffected.
- `srt/layers/deep_gemm_wrapper/configurer.py` — `_supports_paged_sparse_mqa_logits()` imported
  `deep_gemm` unguarded; now wrapped in try/except (deep_gemm is an optional JIT GEMM lib, not
  installed on this stack), so the feature degrades gracefully instead of failing the import.
- `srt/mem_cache/memory_pool.py` — referenced `_is_hpcc` without defining it (NameError during
  KV-pool allocation); added the `is_hpcc` import and `_is_hpcc = is_hpcc()`.

## Offline build & install (air-gapped host)

```bash
# 1. deps: download wheels locally (cp312/manylinux), rsync to host. v0.5.21 pins
#    transformers==5.16.1 (plus the usual numpy/packaging/pyyaml/regex/safetensors/tqdm/
#    typer/huggingface-hub closure and the torch runtime deps).
# 2. venv
/opt/conda/bin/python3.12 -m venv <venv>
# 3. stack wheels (offline): torch/triton (SDK build), hcoplib, hctlassEx, flash_attn,
#    flashinfer, flash_linear_attention, apache-tvm-ffi, sgl_kernel, ... from the local
#    wheelhouse dirs; then:
pip install --no-index --find-links <wheelhouse> \
    torch triton hcoplib hctlassEx flash_attn flashinfer apache-tvm-ffi <deps...>
# 4. sglang (pure-Python wheel; no build isolation, no deps)
cd python && SETUPTOOLS_SCM_PRETEND_VERSION=0.5.21+mars3.10.2.6 \
    SGLANG_BUILD_RUST_EXTS=none pip install --no-build-isolation --no-deps .
```

Wheel versions carry the stack suffix (`0.5.21+mars3.10.2.6`), derived from the torch build
suffix by `scripts/release/get_version_tag.py`; for a non-git build pass the full version via
`SETUPTOOLS_SCM_PRETEND_VERSION`.

Runtime env (torch keys hpcc integrations off `HPCC_PATH`):

```bash
export LD_LIBRARY_PATH=/opt/hpcc/lib:/opt/hpcc/htgpu_llvm/lib:/opt/hpcc/ompi/lib:<venv>/lib/python3.12/site-packages/torch/lib
export HPCC_PATH=/opt/hpcc
export CUDA_HOME=<cu-bridge dir>            # JIT kernel compilation (nvcc->cucc->htcc)
export PATH=<venv>/bin:/opt/hpcc/bin:$PATH  # triton JIT shells out to ninja (in venv/bin)
export SGLANG_IS_FLASHINFER_AVAILABLE=false # hpcc flashinfer predates APIs sglang imports eagerly
export SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK=1  # sgl_kernel comes from hcoplib, not PyPI
export SGLANG_GDN_CHUNK_H_NUM_STAGES=1      # GDN chunked kernel: fit 64KB shared memory
```

`sgl_kernel` must be importable — it is the hpcc pure-Python front-end over hcoplib (which
registers `torch.ops.sgl_kernel.*`); install it from the Mars wheelhouse with the stack wheels.

## Real-hardware verification

Verified on Mars-series hardware (HPCC SDK 3.10.2.6, torch 2.13.0+mars3.10.2.6, Python 3.12):

| model | config | stage | result |
|---|---|---|---|
| Qwen3.5-4B (hybrid GDN, bf16) | tp=1 | dependency install / `import sglang` / `http_server` / launch / model load / `/generate` / `/v1/chat/completions` | PASS — coherent, deterministic at temp 0 |

Generation is verified working: `/generate` and the OpenAI chat endpoint both return coherent
completions. The forward exercises the triton-mars kernels (attention / GDN linear attention /
normalization) end to end.

Required runtime settings (environment/integration issues, not kernel defects):

1. `--disable-fast-image-processor` — the fast (torchvision) image processor runs GPU
   preprocessing in the frontend (HTTP/tokenizer) process; that device transfer blocks in the
   driver on this stack and starves the health checks.
2. `--disable-cuda-graph` — graphs are disabled for stability on this stack.
3. The venv's `bin` must be on `PATH` — triton's JIT shells out to `ninja` (in `<venv>/bin`).
4. `SGLANG_IS_FLASHINFER_AVAILABLE=false`, `SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK=1`,
   `SGLANG_GDN_CHUNK_H_NUM_STAGES=1` — see the runtime env above.

triton-mars validation: the triton-mars 3.6 functional suite passes (elementwise, row reduction,
`tl.dot`, softmax, atomics, matmul across num_warps) with max diff 0.0 on a non-contended GPU.

Runtime note: pkill/pgrep patterns containing `sglang` match the operator's own shell over SSH —
use bracket-trick patterns (`launch_[s]erver`) or kill by explicit PID.

## License

Preserves the upstream license — see [`LICENSE`](LICENSE). The unmodified upstream README is
kept as [`README.upstream.md`](README.upstream.md).