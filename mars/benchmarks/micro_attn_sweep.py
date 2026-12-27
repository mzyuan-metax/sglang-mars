#!/usr/bin/env python3
"""micro_attn_sweep.py — sglang-mars perf wave-1 component microbenchmarks.

Qwen3.5-4B tp=1 shapes on Mars HTHPCC (head_dim 256, GQA 16q/4kv, bf16,
hidden 2560, intermediate 9216, GDN in_proj ~12288 out).

Parts:
  A  extend (prefill) attention: hpcc tile-config sweep (BLOCK_M/BLOCK_N/
     num_warps) at L=3072/1024/256, zero prefix, causal. Reports ms,
     causal-adjusted TFLOPS, OutOfResources marks, numerics vs current cfg.
  C  GEMM/GEMV budget: model linear shapes, bf16, prefill + decode.
  D  rmsnorm routing (H2): sgl_kernel torch-chain gemma_rmsnorm vs hcoplib
     fused_add_rmsnorm with precomputed gemma weight; parity + timing.
  G  torch CUDA graph probe: capture+replay a small kernel chain on hpcc.

Usage:  python micro_attn_sweep.py --part A --gpu 0
        python micro_attn_sweep.py --part C,G --gpu 0
"""
import argparse
import json
import math
import time

import torch

# ---------------------------------------------------------------- helpers
def bench_ms(fn, iters=20, warmup=5, min_ms=None):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    # adaptive iters for fast kernels
    t0 = time.perf_counter()
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    per = (time.perf_counter() - t0) / 5
    if per * iters < 0.05:
        iters = max(iters, int(0.2 / max(per, 1e-6)))
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1000.0


def rel_err(a, b):
    a = a.float()
    b = b.float()
    denom = b.abs().max().clamp_min(1e-6)
    return ((a - b).abs().max() / denom).item()


# ---------------------------------------------------------------- Part A
CURRENT_EXTEND = (64, 32, 4)  # hpcc default for head_dim<=256 (BLOCK_M, BLOCK_N, warps)
EXTEND_CANDIDATES = [
    (64, 32, 4),   # current hpcc
    (32, 32, 4),
    (64, 32, 8),
    (32, 32, 8),
    (32, 64, 4),
    (64, 64, 4),
    (128, 32, 4),
    (128, 32, 8),
    (16, 32, 4),
    (64, 16, 4),
]


def _candidates_from_env():
    """SGLANG_MICRO_CANDS='64,16,4;64,8,4' overrides the sweep list."""
    import os

    raw = os.environ.get("SGLANG_MICRO_CANDS", "").strip()
    if not raw:
        return EXTEND_CANDIDATES
    out = []
    for tok in raw.split(";"):
        tok = tok.strip()
        if not tok:
            continue
        bm, bn, nw = (int(x) for x in tok.split(","))
        out.append((bm, bn, nw))
    return out or EXTEND_CANDIDATES


def part_a(gpu_log, D=256):
    import sglang.kernels.ops.attention.extend_attention as ea

    HQ, HKV = 16, 4
    results = []
    for L in (3072, 1024, 256):
        torch.manual_seed(0)
        q = torch.randn(L, HQ, D, dtype=torch.bfloat16, device="cuda")
        k = torch.randn(L, HKV, D, dtype=torch.bfloat16, device="cuda")
        v = torch.randn(L, HKV, D, dtype=torch.bfloat16, device="cuda")
        kb = torch.empty(0, HKV, D, dtype=torch.bfloat16, device="cuda")
        vb = torch.empty(0, HKV, D, dtype=torch.bfloat16, device="cuda")
        qo_indptr = torch.tensor([0, L], dtype=torch.int32, device="cuda")
        kv_indptr = torch.zeros(2, dtype=torch.int32, device="cuda")
        kv_indices = torch.empty(0, dtype=torch.int32, device="cuda")
        sm_scale = 1.0 / math.sqrt(D)
        ref_out = None
        for (bm, bn, nw) in _candidates_from_env():
            cfg = (bm, bn, nw)
            ea._get_block_sizes_for_extend_attention = lambda Lq, Lv, _c=cfg, _d=D: (
                _d, 0, _d, _c[0], _c[1], _c[2]
            )
            out = torch.zeros(L, HQ, D, dtype=torch.bfloat16, device="cuda")

            def call():
                ea.extend_attention_fwd(
                    q, k, v, out, kb, vb, qo_indptr, kv_indptr, kv_indices,
                    None, True, None, L, 1.0, 1.0, sm_scale=sm_scale,
                    page_size=1,
                )

            try:
                call()
                torch.cuda.synchronize()
            except Exception as e:
                msg = f"{type(e).__name__}: {str(e)[:120]}"
                print(f"[A] L={L} cfg={cfg} FAIL {msg}", flush=True)
                results.append({"L": L, "cfg": cfg, "status": "fail", "err": msg})
                continue
            if ref_out is None:
                ref_out = out.clone()
                ref_cfg = cfg
            ms = bench_ms(call, iters=10 if L == 3072 else 30)
            flops = 4 * L * L * D * HQ * 0.5  # causal-adjusted
            tflops = flops / (ms / 1000) / 1e12
            err = rel_err(out, ref_out)
            row = {
                "L": L, "cfg": cfg, "status": "ok", "ms": round(ms, 3),
                "tflops_causal": round(tflops, 2), "max_rel_vs_ref": err,
            }
            print(f"[A] L={L} cfg={cfg} ms={ms:.3f} tflops={tflops:.2f} rel={err:.2e}", flush=True)
            results.append(row)
        # torch sdpa reference for absolute correctness of the current config
        if ref_out is not None:
            qq = q.permute(1, 0, 2).float()
            # GQA: repeat kv heads
            kk = k.permute(1, 0, 2).float().repeat_interleave(HQ // HKV, dim=0)
            vv = v.permute(1, 0, 2).float().repeat_interleave(HQ // HKV, dim=0)
            ref = torch.nn.functional.scaled_dot_product_attention(
                qq, kk, vv, is_causal=True, scale=sm_scale
            )
            ref = ref.permute(1, 0, 2).to(torch.bfloat16)
            print(f"[A] L={L} ref-cfg={ref_cfg} vs sdpa rel={rel_err(ref_out, ref):.2e}", flush=True)
    with open(gpu_log, "w") as f:
        json.dump({"part": "A", "results": results}, f, indent=2)


# ---------------------------------------------------------------- Part E
def part_e(gpu_log):
    """Norm backend comparison: sgl_kernel wrapper vs hcoplib direct vs
    flashinfer direct, on the gemma-weighted fused-add contract."""
    import sgl_kernel
    import sgl_kernel.elementwise as ew

    H = 2560
    results = {"has_flashinfer_in_sgl_kernel": bool(getattr(ew, "_has_flashinfer", False))}
    print(f"[E] sgl_kernel._has_flashinfer = {results['has_flashinfer_in_sgl_kernel']}", flush=True)
    w = torch.randn(H, dtype=torch.bfloat16, device="cuda") * 0.1
    gw = (w.float() + 1.0).to(torch.bfloat16)

    try:
        import flashinfer.norm as fin
        results["flashinfer_import"] = "ok"
    except Exception as e:
        fin = None
        results["flashinfer_import"] = f"{type(e).__name__}: {str(e)[:150]}"

    for tokens in (1, 32, 3072):
        row = {"tokens": tokens}
        x = torch.randn(tokens, H, dtype=torch.bfloat16, device="cuda")
        ref = sgl_kernel.gemma_rmsnorm(x, w, 1e-6)

        # 1) sgl_kernel wrapper (dispatch: flashinfer -> hcoplib internal)
        inp = x.clone()
        res = torch.zeros_like(x)
        try:
            sgl_kernel.fused_add_rmsnorm(inp, res, gw, 1e-6)
            torch.cuda.synchronize()
            row["wrapper_ms"] = round(bench_ms(
                lambda: sgl_kernel.fused_add_rmsnorm(inp, res, gw, 1e-6), iters=20), 4)
            inp.copy_(x); res.zero_()
            sgl_kernel.fused_add_rmsnorm(inp, res, gw, 1e-6)
            row["wrapper_parity"] = rel_err(inp, ref)
            print(f"[E] tokens={tokens} wrapper ms={row['wrapper_ms']} parity={row['wrapper_parity']:.2e}", flush=True)
        except Exception as e:
            row["wrapper_err"] = f"{type(e).__name__}: {str(e)[:150]}"
            print(f"[E] tokens={tokens} wrapper FAIL {row['wrapper_err']}", flush=True)

        # 2) hcoplib direct
        inp = x.clone()
        res = torch.zeros_like(x)
        try:
            torch.ops.sgl_kernel.fused_add_rmsnorm(inp, res, gw, 1e-6, False)
            torch.cuda.synchronize()
            row["hcoplib_ms"] = round(bench_ms(
                lambda: torch.ops.sgl_kernel.fused_add_rmsnorm(inp, res, gw, 1e-6, False),
                iters=20), 4)
            inp.copy_(x); res.zero_()
            torch.ops.sgl_kernel.fused_add_rmsnorm(inp, res, gw, 1e-6, False)
            row["hcoplib_parity"] = rel_err(inp, ref)
            print(f"[E] tokens={tokens} hcoplib ms={row['hcoplib_ms']} parity={row['hcoplib_parity']:.2e}", flush=True)
        except Exception as e:
            row["hcoplib_err"] = f"{type(e).__name__}: {str(e)[:150]}"
            print(f"[E] tokens={tokens} hcoplib FAIL {row['hcoplib_err']}", flush=True)

        # 3) flashinfer direct
        if fin is not None:
            inp = x.clone()
            res = torch.zeros_like(x)
            try:
                fin.fused_add_rmsnorm(inp, res, gw, 1e-6, False)
                torch.cuda.synchronize()
                row["flashinfer_ms"] = round(bench_ms(
                    lambda: fin.fused_add_rmsnorm(inp, res, gw, 1e-6, False), iters=20), 4)
                inp.copy_(x); res.zero_()
                fin.fused_add_rmsnorm(inp, res, gw, 1e-6, False)
                row["flashinfer_parity"] = rel_err(inp, ref)
                print(f"[E] tokens={tokens} flashinfer ms={row['flashinfer_ms']} parity={row['flashinfer_parity']:.2e}", flush=True)
            except Exception as e:
                row["flashinfer_err"] = f"{type(e).__name__}: {str(e)[:150]}"
                print(f"[E] tokens={tokens} flashinfer FAIL {row['flashinfer_err']}", flush=True)
        results[str(tokens)] = row
    with open(gpu_log, "w") as f:
        json.dump({"part": "E", "results": results}, f, indent=2)


# ---------------------------------------------------------------- Part C
GEMM_SHAPES = {
    # name: (M_prefill, K, N)  — M=3072 prefill tokens; decode uses M=1
    "gdn_in_proj_qkvz": (3072, 2560, 12288),
    "gdn_o_proj": (3072, 4096, 2560),
    "mlp_gate_up": (3072, 2560, 18432),
    "mlp_down": (3072, 9216, 2560),
    "attn_q": (3072, 2560, 4096),
    "attn_kv": (3072, 2560, 1024),
    "attn_o": (3072, 4096, 2560),
    "lm_head": (3072, 2560, 248320),
}


def part_c(gpu_log):
    results = []
    for name, (M, K, N) in GEMM_SHAPES.items():
        row = {"name": name, "K": K, "N": N}
        for tag, m in (("prefill", M), ("decode", 1)):
            a = torch.randn(m, K, dtype=torch.bfloat16, device="cuda")
            b = torch.randn(K, N, dtype=torch.bfloat16, device="cuda")
            try:
                ms = bench_ms(lambda: torch.matmul(a, b), iters=10 if m > 512 else 50)
                tf = 2 * m * K * N / (ms / 1000) / 1e12
                row[tag] = {"ms": round(ms, 4), "tflops": round(tf, 2)}
                print(f"[C] {name} {tag} m={m} ms={ms:.4f} tflops={tf:.2f}", flush=True)
            except Exception as e:
                row[tag] = {"err": str(e)[:120]}
                print(f"[C] {name} {tag} FAIL {e}", flush=True)
        results.append(row)
    with open(gpu_log, "w") as f:
        json.dump({"part": "C", "results": results}, f, indent=2)


# ---------------------------------------------------------------- Part D
def part_d(gpu_log):
    import sgl_kernel  # registers hcoplib._C ops

    H = 2560
    results = []
    w = torch.randn(H, dtype=torch.bfloat16, device="cuda") * 0.1
    gw = (w.float() + 1.0).to(torch.bfloat16)  # gemma_weight = w + 1
    for tokens in (1, 32, 128, 3072):
        row = {"tokens": tokens}
        # torch chain (current sgl_kernel gemma_rmsnorm path)
        x = torch.randn(tokens, H, dtype=torch.bfloat16, device="cuda")
        ms_chain = bench_ms(lambda: sgl_kernel.gemma_rmsnorm(x, w, 1e-6), iters=20)
        ref = sgl_kernel.gemma_rmsnorm(x, w, 1e-6)
        row["torch_chain_ms"] = round(ms_chain, 4)
        print(f"[D] tokens={tokens} torch_chain ms={ms_chain:.4f}", flush=True)
        # hcoplib fused_add_rmsnorm with gemma weight (residual path).
        # Timing loop lets values drift (kernel timing unaffected); parity is
        # checked on a separate clean call.
        try:
            import hcoplib._C  # noqa: F401
            inp = x.clone()
            res = torch.zeros(tokens, H, dtype=torch.bfloat16, device="cuda")

            def fused():
                torch.ops.sgl_kernel.fused_add_rmsnorm(
                    inp, res, gw, 1e-6, False
                )

            fused()  # compile/warm once
            torch.cuda.synchronize()
            ms_fused = bench_ms(fused, iters=20)
            inp.copy_(x)
            res2 = torch.zeros(tokens, H, dtype=torch.bfloat16, device="cuda")
            torch.ops.sgl_kernel.fused_add_rmsnorm(inp, res2, gw, 1e-6, False)
            err = rel_err(inp, ref)
            row["hcoplib_fused_ms"] = round(ms_fused, 4)
            row["parity_rel"] = err
            print(f"[D] tokens={tokens} hcoplib_fused ms={ms_fused:.4f} parity_rel={err:.2e}", flush=True)
        except Exception as e:
            row["hcoplib_err"] = f"{type(e).__name__}: {str(e)[:200]}"
            print(f"[D] tokens={tokens} hcoplib_fused FAIL {row['hcoplib_err']}", flush=True)
        results.append(row)
    with open(gpu_log, "w") as f:
        json.dump({"part": "D", "results": results}, f, indent=2)


# ---------------------------------------------------------------- Part G
def part_g(gpu_log):
    results = {}
    try:
        import sglang.kernels.ops.attention.extend_attention as ea

        L, D, HQ, HKV = 256, 256, 16, 4
        q = torch.randn(L, HQ, D, dtype=torch.bfloat16, device="cuda")
        k = torch.randn(L, HKV, D, dtype=torch.bfloat16, device="cuda")
        v = torch.randn(L, HKV, D, dtype=torch.bfloat16, device="cuda")
        kb = torch.empty(0, HKV, D, dtype=torch.bfloat16, device="cuda")
        vb = torch.empty(0, HKV, D, dtype=torch.bfloat16, device="cuda")
        qo_indptr = torch.tensor([0, L], dtype=torch.int32, device="cuda")
        kv_indptr = torch.zeros(2, dtype=torch.int32, device="cuda")
        kv_indices = torch.empty(0, dtype=torch.int32, device="cuda")
        out = torch.zeros(L, HQ, D, dtype=torch.bfloat16, device="cuda")
        a = torch.randn(1, 2560, dtype=torch.bfloat16, device="cuda")
        bmat = torch.randn(2560, 12288, dtype=torch.bfloat16, device="cuda")

        def body():
            torch.matmul(a, bmat)
            ea.extend_attention_fwd(
                q, k, v, out, kb, vb, qo_indptr, kv_indptr, kv_indices,
                None, True, None, L, 1.0, 1.0, sm_scale=1.0 / 16.0, page_size=1,
            )

        # eager timing
        body()
        torch.cuda.synchronize()
        ms_eager = bench_ms(body, iters=20)
        # capture
        g = torch.cuda.CUDAGraph()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                body()
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        with torch.cuda.graph(g):
            body()
        torch.cuda.synchronize()
        # replay timing + correctness vs eager recompute
        before = out.clone()
        for _ in range(5):
            g.replay()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(50):
            g.replay()
        torch.cuda.synchronize()
        ms_graph = (time.perf_counter() - t0) / 50 * 1000
        g.replay()
        torch.cuda.synchronize()
        after = out.clone()
        same = torch.equal(before, after)
        results = {
            "status": "ok", "ms_eager": round(ms_eager, 4),
            "ms_graph_replay": round(ms_graph, 4),
            "replay_deterministic": same,
        }
        print(f"[G] cuda graph OK: eager={ms_eager:.4f}ms replay={ms_graph:.4f}ms deterministic={same}", flush=True)
    except Exception as e:
        import traceback
        results = {"status": "fail", "err": f"{type(e).__name__}: {str(e)[:300]}"}
        print(f"[G] cuda graph FAIL: {results['err']}", flush=True)
        traceback.print_exc()
    with open(gpu_log, "w") as f:
        json.dump({"part": "G", "results": results}, f, indent=2)


PARTS = {"A": part_a, "C": part_c, "D": part_d, "E": part_e, "G": part_g}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="A,C,D,G")
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--dim", type=int, default=256, help="head dim for part A")
    ap.add_argument("--out", default="/tmp/micro-sweep")
    args = ap.parse_args()
    import os

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    torch.cuda.set_device(0)
    for p in args.part.split(","):
        p = p.strip()
        if p in PARTS:
            print(f"===== part {p} =====", flush=True)
            if p == "A":
                PARTS[p](f"{args.out}-{p}.json", D=args.dim)
            else:
                PARTS[p](f"{args.out}-{p}.json")
        else:
            print(f"[main] unknown part {p}", flush=True)


if __name__ == "__main__":
    main()
