# sglang-mars 构建与验证（HPCC 栈）

Upstream [sgl-project/sglang](https://github.com/sgl-project/sglang) **v1.0.1** (official tag),
ported to run on **Mars HTHPCC (hpcc)** GPUs. Built against HPCC SDK 3.10.2.6 + torch 2.13 +
Python 3.12, verified on 2× Mars-series accelerators.



> **Mars 版本**：`sglang1.0.1-hpcc3.10.2.6`。

## What this port is

The **official** v1.0.1 source (not a vendor branch) adapted to the hpcc stack. The upstream
serving stack is largely device-agnostic and runs on the hpcc torch build through its
CUDA-compatible surface; the adaptation concentrates on JIT-CUDA/htcc compatibility,
low-shared-memory attention kernels, and offline dependency versions. (Qwen4-MoE checkpoint
resolution is native upstream in 1.0.1 — no port hack; see below.)

- **JIT CUDA / htcc compatibility.** JIT kernels compile via the cu-bridge
  `nvcc`→`cucc`→htcc toolchain (`CUDA_HOME` must point at the cu-bridge). htcc lacks a few
  CUDA features the upstream kernels use; affected paths are redirected:
  - `kernels/jit/utils/common.py` — adds `is_hpcc_runtime()` (`"mars" in torch.__version__`).
  - `kernels/jit/utils/arch.py` — `get_default_target_flags` injects `-D__grid_constant__=` on
    hpcc (the qualifier is a parameter hint; params pass by value).
  - `kernels/jit/utils/compile/toolchain.py` — `base_link_flags` links `-lruntime_cu` from
    `$HPCC_PATH/lib` instead of NVIDIA's `libcudart` (absent here).
  - Inline-PTX helpers using the `=f`/`=h` asm output constraints (htcc rejects these) get
    `__HPCC__` software fallbacks: `kernels/jit/include/sgl_kernel/activation.cuh`
    (`ex2_approx_ftz`/`rcp_approx_ftz`/`tanh_approx`/`sqrt_approx_ftz`),
    `kernels/jit/csrc/moe/route_warp.cuh` (`ex2_approx_ftz`/`div_full`),
    `kernels/jit/csrc/sampling/softmax.cuh` (`ex2_approx`),
    `kernels/jit/csrc/attention/qsa_indexer.cuh` (`eager_round` bf16/fp16),
    `include/sgl_kernel/math.cuh` (`rcp_nr_ftz`), and
    `kernels/jit/csrc/sampling/verify_penalties.cuh` (`verify_penalties_div`). Note
    `math.cuh`'s `fma_f32_bf16` is already gated by `SGL_ARCH_BLACKWELL_OR_GREATER` (false on
    the sm80-class target), so it needs no change.
  - `include/sgl_kernel/utils.cuh` — `get_lane_id()` reads the `%%laneid` PTX special
    register (unavailable here, and the target uses 64-lane warps); on hpcc it takes the
    HIP-style `threadIdx.x % kNumThreads` path. Without this the JIT KV-cache / sampling
    kernels fail to compile and sglang falls back (non-fatal, but slower).
  - `srt/layers/activation.py` — the JIT CUDA act-and-mul kernel relies on `%%laneid` warp PTX
    and a 32-thread warp model (target uses 64-thread warps); `_jit_act_supported` returns
    False on hpcc so activation routes to the hcoplib-backed `sgl_kernel` implementation.
  - `kernels/jit/include/sgl_kernel/activation.cuh` — the `libdevice::` helpers (`exp`/`log1p`/
    `tanh`/`erf`) call the NVIDIA libdevice symbols `__nv_expf`/`__nv_log1pf`/`__nv_tanhf`/
    `__nv_erff`, which the htcc runtime does not export (link-time `lld: undefined protected
    symbol`). Gated with `__HPCC__` so hpcc falls back to the standard device math functions
    (`expf`/`log1pf`/`tanhf`/`erff`), which htcc provides natively. This unblocks the JIT
    activation module and thus full Qwen4-35B-A3B generation.
  - `kernels/jit/csrc/moe/moe_align_kernel.cu` — the single-CTA `moe_align` kernel derived
    lane/warp from the hardware `warpSize` (64 on this target) while its warp shuffles run at
    width 32 (`kWarpThreads`), which segments each hardware warp into two independent halves.
    The scan desynchronized from the shuffle segmentation: every upper half lost the lower
    half's block-count contribution, so prefix sums, the padded-token total and the expert-map
    offsets were wrong; `sorted_token_ids`/`expert_ids` were written to wrong positions,
    leaving uninitialized gaps that fused_moe reads as garbage expert indices → OOB `B`
    addresses → `cudaErrorIllegalAddress` on the first MoE forward (any MoE model; dense
    models never hit the path). Fixed by deriving lane/warp from `WARP_SIZE` (32) and using
    default-mask width-32 inclusive scans — the convention the multi-block kernel in the same
    file already uses. Real-hardware verification: align outputs match a CPU reference for
    E ∈ {64, 128, 192, 256, 384, 512} (previously wrong for all); the isolated fused_moe
    matrix went from 4/9 faulting shapes to 0/9 with numerics within bf16 tolerance
    (rel ≤ 0.6% vs an fp32 reference).

- **Low-shared-memory attention (64 KB/block).** The target reports compute capability 8.0 but
  provides only 64 KB shared memory per block (NVIDIA sm80 has 160 KB+). hpcc-gated branches
  shrink tiles / pipelining so each Triton kernel fits:
  - `kernels/ops/attention/extend_attention.py` — `_is_hpcc` tile branch (smaller
    `BLOCK_M/BLOCK_N`, `num_warps = 4`).
  - `kernels/ops/attention/decode_attention.py` — grouped decode `BLOCK = 16`, `num_stages = 1`.
  - `srt/layers/attention/qsa/sparse_attn.py` — `_get_best_config` caps `block_n ≤ 32` and
    forces `num_stages = 1` for the QSA sparse GQA prefill.
  - GDN chunked recurrence — `SGLANG_GDN_CHUNK_H_NUM_STAGES=1` (env knob already in upstream).

- **Qwen4-MoE checkpoint mapping — now native upstream (no port hack needed).** Since
  upstream v1.0.1, `model_type: qwen4_moe` / `Qwen4MoeForConditionalGeneration` checkpoints
  resolve natively: `configs/qwen4_exp.py` defines `Qwen4MoeConfig` (model_type `qwen4_moe`)
  and `hf_transformers/common.py` registers it, with normalization onto the Qwen4-Exp
  implementation. The v1.0.0-era `_Qwen4MoeConfig` remap hack (`hf_transformers/common.py` +
  `config.py`) is therefore **not** applied on this branch — applying it would be redundant
  and could conflict with the native path. (Carried on the 1.0.0 branch only, where upstream
  lacked native support.)

- **Dependency versions** (offline closure, per 1.0.1 `python/pyproject.toml`):
  `transformers==5.19.0`, `tokenizers==0.23.2`, `xgrammar==0.2.9` (bumped from 0.2.7; adds
  Lark grammars), `compressed-tensors==0.18.0`, `apache-tvm-ffi==0.1.11`, `blake3>=1.0.0`,
  `meteorjson>=3.13.0` (replaces orjson — unpatched RCE, upstream #57401), `openai==2.8.0`,
  `numba==0.65.1`, `sentencepiece==0.2.1`, `timm==1.0.25`, plus the usual
  numpy/packaging/pyyaml/regex/safetensors/tqdm/typer/huggingface-hub closure. The NVIDIA-only
  kernel wheels (`sglang-kernel`, `sgl-deep-gemm`, `sgl-deep-ep`, `sgl-fa3`, `sgl-flash-mla`,
  `flashinfer_python`, `nvidia-cutlass-dsl`, `quack-kernels`, `humming-kernels`, `cuda-python`,
  `cuda-toolkit[nvcc]`, `nvshmem4py`) are **not** installed on hpcc — the op substrate is
  hcoplib, JIT goes through cu-bridge, and flashinfer is disabled (`SGLANG_IS_FLASHINFER_AVAILABLE=false`).

- **sgl_kernel is supplied by the hpcc stack**, not built from this tree (upstream externalized
  it). hcoplib registers the `torch.ops.sgl_kernel.*` namespace; a thin pure-Python `sgl_kernel`
  package front-ends it (normalization ops such as `gemma_rmsnorm`/`rmsnorm` are provided in
  torch, since hcoplib exposes `fused_add_rmsnorm` but not the Gemma-style variants Qwen3.5/Qwen4
  use). Install it from the Mars wheelhouse with the stack wheels.

## Offline build & install (air-gapped host)

```bash
# 1. deps: download wheels locally (cp312/manylinux), rsync to host
#    (transformers==5.19.0, tokenizers==0.23.2, xgrammar==0.2.9, blake3>=1.0.0, numpy,
#     packaging, pyyaml, regex, safetensors, tqdm, typer, huggingface-hub, ... plus the
#     torch runtime closure)
# 2. venv
/opt/conda/bin/python3.12 -m venv <venv>
# 3. stack wheels (offline): torch/triton (SDK build), hcoplib, hctlassEx, flash_attn,
#    flashinfer, flash_linear_attention, apache-tvm-ffi, sgl_kernel, ... from the local
#    wheelhouse dirs; then:
pip install --no-index --find-links <wheelhouse> \
    torch triton hcoplib hctlassEx flash_attn flashinfer apache-tvm-ffi <deps...>
# 4. sglang (no build isolation, no dependency resolution)
cd python && SETUPTOOLS_SCM_PRETEND_VERSION=1.0.1+mars3.10.2.6 \
    SGLANG_BUILD_RUST_EXTS=none pip install --no-build-isolation --no-deps .
```

Wheel versions carry the stack suffix (`1.0.1+mars3.10.2.6`), derived from the torch build
suffix; for a non-git build pass the full version via `SETUPTOOLS_SCM_PRETEND_VERSION`.

Runtime env (torch keys hpcc integrations off `HPCC_PATH`):

```bash
export LD_LIBRARY_PATH=/opt/hpcc/lib:/opt/hpcc/htgpu_llvm/lib:/opt/hpcc/ompi/lib:<venv>/lib/python3.12/site-packages/torch/lib
export HPCC_PATH=/opt/hpcc
export CUDA_HOME=<cu-bridge dir>            # JIT kernel compilation (nvcc->cucc->htcc)
export PATH=<venv>/bin:/opt/hpcc/bin:$PATH  # triton JIT shells out to ninja (in venv/bin)
export SGLANG_IS_FLASHINFER_AVAILABLE=false # hpcc flashinfer predates APIs sglang 1.0 imports eagerly
export SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK=1  # sgl_kernel comes from hcoplib, not PyPI
export SGLANG_GDN_CHUNK_H_NUM_STAGES=1      # GDN chunked kernel: fit 64KB shared memory
```

## SGLang 1.0 CLI changes

Two launch flags changed in 1.0 and must be updated:

- `--disable-cuda-graph` was **removed** → use `--disable-decode-cuda-graph --disable-prefill-cuda-graph`.
- `--disable-fast-image-processor` was **removed** → use `--image-processor-backend pil`
  (the PIL backend keeps image preprocessing off the frontend GPU path, which is what the
  removed flag achieved).

## Real-hardware verification

Verified on Mars-series hardware (HPCC SDK 3.10.2.6, torch 2.13.0+mars3.10.2.6, Python 3.12):

| model | config | stage | result |
|---|---|---|---|
| Qwen3.5-4B (hybrid GDN, bf16) | tp=1 | dependency install / `import sglang` / `http_server` / launch / model load / `/generate` / `/v1/chat/completions` | PASS — coherent, deterministic at temp 0 |
| Qwen4-35B-A3B (MoE 256 experts + GDN + QSA, bf16, 106 GB) | tp=2 | Qwen4 config mapping / model load / `/generate` / `/v1/chat/completions` | 1.0.0 line: PASS — coherent, factually correct. 1.0.1 line: initially blocked by two defects — the PLE host table (fixed: pin_memory routing) and the single-CTA `moe_align` warp-scan defect (fixed: 32-lane segment convention, see above); kernel-level verification passed; **server e2e PASS (2026-12-27)** — health in ~55 s, `/generate` + `/v1/chat/completions` coherent (17+25 → "42.") |

Qwen3.5-4B generation is verified working: `/generate` and the OpenAI chat endpoint return
coherent completions. The forward exercises the triton-mars kernels (attention / GDN linear
attention / normalization) end to end.

**Qwen4-35B-A3B.** The checkpoint mapping is verified (`get_config` resolves
`qwen4_moe`/`Qwen4MoeForConditionalGeneration` onto `qwen4_exp`/`Qwen4ExpForConditionalGeneration`).
With `--tp 2 --trust-remote-code` the model loads (KV pool sized; `max_total_num_tokens`
reported), the HTTP server starts, and **full text generation is verified**: `/generate` and
`/v1/chat/completions` return coherent, factually correct completions (e.g. "The capital of
France is" → " Paris. The capital of Germany is Berlin. ..."). The last blocker — the JIT
activation kernel referencing the NVIDIA libdevice symbol `__nv_erff` (used by GELU), which the
htcc runtime does not export (`lld: undefined protected symbol`) — was resolved by gating the
`libdevice::` helpers with `__HPCC__` so they use the standard device math functions (see above).

On the **1.0.1 line** the same model initially failed two steps later: the server started but
the first MoE forward died with `cudaErrorIllegalAddress` (tp=2 only; tp=1 does not fit the
106 GB checkpoint). Two defects were found and fixed — (1) the PLE host table was allocated on
a device the hpcc routing did not accept (fixed by routing to `torch.empty(pin_memory=True)`),
and (2) the single-CTA `moe_align` JIT kernel computed wrong block prefix sums on 64-lane
warps, corrupting `expert_ids`/`sorted_token_ids` so fused_moe read out-of-bounds expert
weights (fixed with the 32-lane segment convention, see above). The defect was isolated to
`moe_align` with a standalone harness (align outputs vs a CPU reference) before the fix;
after it, the isolated fused_moe matrix (9 shapes incl. the tp=2 shard shape E=256/N=256)
runs fault-free and matches an fp32 reference within bf16 tolerance. **Server e2e passed on
2026-12-27** (GPUs freed overnight by the queued automation): health in ~55 s (warm JIT cache),
`/generate` coherent ("The capital of France is" → coherent continuation; "Q: What is 17 + 25?\nA:"
→ " 42."), `/v1/chat/completions` coherent; teardown by PID, GPU released clean.

Required runtime settings (environment/integration issues, not kernel defects):

1. `--image-processor-backend pil` — the fast (torchvision) image processor runs GPU
   preprocessing in the frontend (HTTP/tokenizer) process; that device transfer blocks in the
   driver on this stack and starves the health checks. The PIL backend keeps preprocessing off
   the frontend GPU path. (Replaces the removed `--disable-fast-image-processor`.)
2. CUDA graph policy (wave-2, real-hardware validated 2026-12-27): **decode graph is ON by
   default** (backend=full) — 45-min mixed-load soak with zero decode fallbacks / zero
   crashes (Qwen3.5-4B tp=1, 15247 requests), VLM path verified (8/8 cells +27..176%),
   tp=2 verified (Qwen3.8-27B, all decode steps graphed); single-request decode 38→86
   tok/s (2.26×). **Prefill graph must stay OFF**: capture goes through BreakableCUDAGraph,
   which requires the NVIDIA-only `cuda-python` package (absent on this stack — the
   scheduler dies at capture with an ImportError). Escape hatches: `--disable-decode-cuda-graph`
   (server flag) / `SGLANG_BENCH_NO_GRAPHS=1` (bench harness; restores the wave-1 both-off
   configuration for historical-caliber comparisons). (Replaces the removed
   `--disable-cuda-graph`.)
3. The venv's `bin` must be on `PATH` — triton's JIT shells out to `ninja` (in `<venv>/bin`).
4. `SGLANG_IS_FLASHINFER_AVAILABLE=false` — hpcc's flashinfer (0.2.6) predates many APIs
   sglang 1.0 imports eagerly (NVFP4/MXFP4 quantization, `comm.mnnvl`, etc.); disabling it
   routes those paths to Triton/torch. The flashinfer attention backend is not used (triton
   backend is selected explicitly).
5. `SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK=1` — `sgl_kernel` is provided by hcoplib (versioned
   for the hpcc stack), not the PyPI `sglang-kernel` release sglang's version gate expects.

Non-fatal fallbacks observed (generation still correct on Qwen3.5-4B): a couple of JIT CUDA
helpers (e.g. some `utils.cuh` lane-id paths) fail to compile under htcc and sglang falls back
to its Triton/torch implementations.

triton-mars validation: the triton-mars 3.6 functional suite passes (elementwise, row
reduction, `tl.dot`, softmax, atomics, matmul across num_warps) with max diff 0.0 on a
non-contended GPU.

Runtime note: pkill/pgrep patterns containing `sglang` match the operator's own shell over SSH —
use bracket-trick patterns (`launch_[s]erver`) or kill by explicit PID.

## Functional test closure & runner record (2026-12-25, §5A; AGENTS-carried, not in README)

| Date | Scenario | Result | Notes |
|---|---|---|---|
| 2026-12-25 | One-click runner + real-machine verification | **ALL PASS** | `bash mars/tests/run_all.sh` (flock + env probe: sglang import + torch.cuda + hcoplib `torch.ops.sgl_kernel.*` namespace in place + CLI entry `sglang.launch_server --help`; serve smoke optional via SG_LANG_MODEL). env rc=0 + cli rc=0; serve SKIP (no HF model pinned for contract-only run; prior e2e evidence: Qwen3.5-4B + Qwen4-35B-A3B /generate + /v1/chat/completions coherent, temp-0 deterministic) |
| 2026-12-25 | Pre-push full-tree audit (audit.sh) | known-false-positive released | 1 hit, upstream pre-existing content: a libx264 video-codec constant in an upstream multimodal test file (natural word, not a GPU model); upstream test file not rewritten (fidelity principle). New mars/ files and READMEs: zero hits |
| 2026-12-25 | Four-state lists added | in place | `mars/reports/service-api-coverage.md` (3/3=100% gate-probed surface; /get_model_info, /v1/completions, multimodal ⏳) + `mars/reports/api-coverage.md` (hcoplib namespace 5/5=100% + triton 16/16 corroboration); README bilingual ten sections |
| 2026-12-26 | v1.0.1 branch audit (audit.sh) | known-false-positive released | 3 hits, all upstream pre-existing: (1) README.upstream.md vendor name in the upstream integration list (fidelity principle, not rewritten); (2) a Grafana admin-password placeholder in monitoring docs (documentation example, not a credential); (3) the same libx264 video-codec constant in a test file (as 12-25). CI files removed (.github/, .pre-commit-config.yaml). Audit-log wording paraphrased to avoid quoting the flagged strings (self-reference cleanup). |
| 2026-12-26 | Qwen4-35B-A3B tp=2 first-forward `cudaErrorIllegalAddress` root cause | **FIXED (kernel level)** | Single-CTA `moe_align` JIT kernel: hardware `warpSize` (64) lane/warp math vs width-32 shuffle segmentation → wrong prefix sums → corrupt `expert_ids`/`sorted_token_ids` → OOB expert-weight reads in fused_moe. Fix: 32-lane segment convention (same file's multi-block kernel convention). Verified: align vs CPU reference PASS for E ∈ {64,…,512} (was FAIL for all); isolated fused_moe matrix 4/9 faulting → 0/9, numerics rel ≤ 0.6% vs fp32 reference. Server e2e **PASS 2026-12-27** (health ~55 s; /generate + /v1/chat/completions coherent; 17+25 → "42."). |
| 2026-12-27 | Perf wave-1 audit (audit.sh full-tree + per-commit --text) | known-false-positive released; wave files clean | Full-tree: same 3 upstream pre-existing hits as 12-26 (vendor name in the upstream integration list; monitoring-docs password placeholder; video-codec constant in a test file) — not rewritten (fidelity principle); all wave-1 additions (PERF §8, layernorm/extend_attention changes, bench tooling, data JSONs) zero hits. Per-commit `--text`: all 4 messages pass (no version/vendor/model strings; model proper nouns kept out of commit bodies to keep the gate deterministic). |
| 2026-12-27 | Perf wave-1 optimization (Qwen3.5-4B tp=1) | **DONE — PR #4 (base 1.0.1)** | H1 extend-attention tile retune (head_dim 256: narrower K/V tile, kernel 2.7–2.9×) + H2 GemmaRMSNorm residual-add routed to hcoplib `fused_add_rmsnorm` via precomputed gemma weight (13–14×/call, torch-chain fallback gated). Same-caliber 24/24 A/B: +18–56% throughput all cells, single-request decode 38.3→56.4–57.0 tok/s, TTFT down at every cell, new peak 2355.6 tok/s. 20-prompt temp-0 parity: 16/20 bit-identical; 4 divergences = bf16-level numeric shift (near-tie flips, both sides coherent). H3: cold 75.3 s vs warm 34.4 s (cache persistence = warm-start). H4: decode CUDA graph verified working on this stack (38→86 tok/s, 8/8 cells stable) — default stays off pending extended stability validation. Details + raw data: `mars/PERF.md` §8, `mars/benchmarks/data/`. Zero NMI events; GPU released clean after every run. |
| 2026-12-27 | Perf wave-2 audit (audit.sh full-tree + per-commit --text) | known-false-positive released; wave files clean | Full-tree: same 3 upstream pre-existing hits as 12-26/12-27 (vendor name in the upstream integration list; monitoring-docs password placeholder; video-codec constant in a test file) — not rewritten (fidelity principle); all wave-2 additions (PERF §9, bench tooling, data/excerpts, README/AGENTS graph-policy edits) zero hits. Per-commit `--text`: pass (no version/vendor/model strings). |
| 2026-12-27 | Perf wave-2 (graph default flip + 27B re-measure + flashinfer boundary) | **DONE — PR (base 1.0.1)** | A: decode cuda graph default flipped ON after three-face validation — 45-min mixed-load soak (15247 reqs, 0 fallbacks/crashes/NMI), VLM 8/8 cells +27..176%, tp=2 verified (2249/2249 decode steps graphed); determinism controls: graph ON == OFF bit-identical, soak p3 variants = degenerate-prompt near-tie flips (not graph). Prefill graph stays OFF — instruction-level boundary: BreakableCUDAGraph `_check_cuda_bindings` hard-requires the NVIDIA-only `cuda-python` package (scheduler dies at capture). Escape hatches: `SGLANG_BENCH_NO_GRAPHS=1` / `--disable-decode-cuda-graph`. B: Qwen3.8-27B tp=2 re-measure (head_dim 256 → H1 applies; qwen3_5 → H2 applies): 24/24 cells +51..204%, single-stream ~3× (14.3→43.5 tok/s), new peak 591.9 tok/s, 3072×1024 saturation 252–254→382–396. C: flashinfer/FA unlock scoped, NOT implemented — boot-killer pinpointed to symbol level (unguarded `compressed_tensors_w4a4_mxint4_moe.py:44` import of `flashinfer.fused_moe.convert_to_block_layout`/MXINT4 Gen APIs + `flashinfer_utils.py:6` `comm.mnnvl`, absent from flashinfer-mars 0.2.6); attention API surface + AOT fatbins (bf16 D=256 all variants) ready; unlock checklist + parity/matrix criteria recorded for a future wave. Details + raw data: `mars/PERF.md` §9, `mars/benchmarks/data/`. Ops lesson: stale-guard race recurred once (guard release sweep killed the next run's server) — protocol strengthened (kill guards with the run; verify zero stale guards before relaunch). Zero NMI events; GPU released clean after every run. |
| 2026-12-27 | Perf wave-3 audit (audit.sh full-tree + per-commit --text) | known-false-positive released; wave files clean | Full-tree: same 3 upstream pre-existing hits as 12-26/12-27 (vendor name in the upstream integration list; monitoring-docs password placeholder; video-codec constant in a test file) — not rewritten (fidelity principle); all wave-3 additions (MoE config gen-alias loader, tuner error-clause patch, tuned config JSON, PERF §10, data files) zero hits. Per-commit --text: all 4 messages pass (no version/vendor/model strings). X-series full-tree check: wave-3 files zero hits — the device-name binding lives in the deployment environment (env-supplied alias), repo carries zero model strings. |

### Branch up-shift & red-line exemption ledger (2026-12-31)

| Date | Event | Detail | Verification |
|---|---|---|---|
| 2026-12-31 | Branch up-shift (boss ruling, option A) | main := `1.0.1` tip (force-push, GitHub only); backup tag `archive/main-pre-upshift-3339957f2d` | Pre-push backup tag verified in place; `--force-with-lease` pinned the old main SHA; readback: main == 1.0.1 tip (`a4e7b9c79b`); tags/Releases untouched; old-main-unique commits (4) all content-covered in 1.0.1 (moe_align fix = patch-equivalent; two docs = same subjects, 1.0.1 copies supersets; port commit = orphan base superseded by the 1.0.1 adaptation base) — no cherry-pick needed |

#### 红线豁免台账 (red-line exemption ledger)

| Repo | Date | Exemption | Ruling |
|---|---|---|---|
| sglang-mars | 2026-12-31 | main history rewrite (force-push up-shift to the 1.0.1 line; "no direct push to main" red-line exemption, following the vLLM-mars precedent) | Boss (relayed via mzyuan; ruling "按照你建议来" = option A); force-push GitHub only (Gitee syncs at tag/Release); reason: main = latest ported version line (2026-12-28 policy), old main was an orphan upstream-sync line |

## License

Preserves the upstream license — see [`LICENSE`](LICENSE). The unmodified upstream README is
kept as [`README.upstream.md`](README.upstream.md).
