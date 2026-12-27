#!/usr/bin/env python3
"""sglang-mars performance bench matrix runner.

Launches ONE server per (model, tp), then sweeps a concurrency x input/output
-length matrix and measures sglang-bench-style metrics:

  - request throughput        (req/s)
  - output-token throughput   (tok/s)
  - total-token throughput    (tok/s, in+out)
  - TTFT   (time to first token, streaming; mean/median/p95)
  - ITL    (inter-token latency, streaming; mean/median)
  - latency mean/median/p95/p99 (per-request end-to-end)

Workloads:
  --workload text   pure-text LLM group (input_ids of a target length)
  --workload vlm    multimodal group: a 224x224 image + text prompt via the
                    OpenAI-compatible /v1/chat/completions endpoint

Input length is controlled exactly by sending random ``input_ids`` (vocab_size
read from the model config.json). Output length is forced with
``min_new_tokens == max_new_tokens`` so every request produces the full length
(no early-EOS skew).

The server is launched once, the whole matrix runs against it, then it is torn
down (precise kill by PID; no pkill -f). Raw per-cell results are written to a
JSON file; a summary table is printed.

Usage (text group):
  python bench_matrix.py --model-path /mnt/data1/models/Qwen3.5-4B --tp 1 \
      --gpu 0 --workload text --output-json /tmp/bench-qwen35-4b-tp1.json

Usage (vlm group, multimodal model):
  python bench_matrix.py --model-path /mnt/data1/models/Qwen4-35B-A3B --tp 2 \
      --gpu 0,1 --workload vlm --output-json /tmp/bench-qwen4-vlm.json
"""
import argparse
import base64
import io
import json
import os
import random
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

# ---- default matrix (override via CLI) ------------------------------------
DEFAULT_CONCURRENCY = [1, 2, 4, 8, 16, 32, 64, 128]
# (input_tokens, output_tokens): 3K/1K, 1K/1K, 256/256  (K = 1024)
DEFAULT_LENGTHS = [(3072, 1024), (1024, 1024), (256, 256)]


def _pct(sorted_vals, q):
    if not sorted_vals:
        return None
    idx = min(len(sorted_vals) - 1, max(0, int(round(q * (len(sorted_vals) - 1)))))
    return sorted_vals[idx]


def read_vocab_size(model_path):
    """Best-effort vocab_size from the model config (for random input_ids)."""
    for fn in ("config.json",):
        p = os.path.join(model_path, fn)
        if os.path.exists(p):
            try:
                cfg = json.load(open(p))
                for key in ("vocab_size", "text_config"):
                    if key in cfg:
                        v = cfg[key]
                        if isinstance(v, int):
                            return v
                        if isinstance(v, dict) and "vocab_size" in v:
                            return v["vocab_size"]
            except Exception:
                pass
    return 151936  # Qwen-family default fallback


def make_input_ids(n, vocab_size, seed):
    rnd = random.Random(seed)
    lo = min(64, vocab_size - 1)
    return [rnd.randrange(lo, vocab_size) for _ in range(n)]


def http_generate_text(port, input_ids, out_len, timeout):
    """Non-streaming /generate; returns (lat_s, completion_tokens)."""
    body = json.dumps(
        {
            "input_ids": input_ids,
            "sampling_params": {
                "temperature": 0.0,
                "max_new_tokens": out_len,
                "min_new_tokens": out_len,
            },
        }
    ).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/generate",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        obj = json.loads(r.read())
    lat = time.perf_counter() - t0
    ct = obj.get("meta_info", {}).get("completion_tokens", 0)
    return lat, ct


def http_generate_stream(port, input_ids, out_len, timeout):
    """Streaming /generate; returns (ttft, itl_mean, lat, completion_tokens)."""
    body = json.dumps(
        {
            "input_ids": input_ids,
            "sampling_params": {
                "temperature": 0.0,
                "max_new_tokens": out_len,
                "min_new_tokens": out_len,
            },
            "stream": True,
        }
    ).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/generate",
        data=body,
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
    )
    t0 = time.perf_counter()
    ttft = None
    chunk_times = []
    ct = 0
    with urllib.request.urlopen(req, timeout=timeout) as r:
        while True:
            line = r.readline()
            if not line:
                break
            line = line.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                obj = json.loads(data)
            except Exception:
                continue
            now = time.perf_counter()
            if obj.get("text"):
                if ttft is None:
                    ttft = now - t0
                chunk_times.append(now)
            mi = obj.get("meta_info", {})
            if "completion_tokens" in mi:
                ct = mi["completion_tokens"]
    lat = time.perf_counter() - t0
    itl = None
    if len(chunk_times) >= 2:
        diffs = [chunk_times[i + 1] - chunk_times[i] for i in range(len(chunk_times) - 1)]
        itl = statistics.mean(diffs)
    return ttft, itl, lat, ct


def make_test_image(width=224, height=224, seed=0):
    """Return a base64 data-URI PNG of a deterministic test image."""
    try:
        from PIL import Image
    except ImportError:
        return None
    rnd = random.Random(seed)
    img = Image.new("RGB", (width, height))
    px = img.load()
    for y in range(height):
        for x in range(width):
            px[x, y] = (rnd.randrange(256), rnd.randrange(256), rnd.randrange(256))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def chat_vlm(port, image_uri, prompt, out_len, timeout):
    """OpenAI-compatible chat completion with one image; streaming metrics."""
    body = json.dumps(
        {
            "model": "default",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": image_uri}},
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
            "max_tokens": out_len,
            "min_tokens": out_len,
            "temperature": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
    ).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    ttft = None
    chunk_times = []
    ct = 0
    with urllib.request.urlopen(req, timeout=timeout) as r:
        while True:
            line = r.readline()
            if not line:
                break
            line = line.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                obj = json.loads(data)
            except Exception:
                continue
            now = time.perf_counter()
            choices = obj.get("choices") or []
            delta = choices[0].get("delta", {}) if choices else {}
            if delta.get("content"):
                if ttft is None:
                    ttft = now - t0
                chunk_times.append(now)
            usage = obj.get("usage")
            if usage and "completion_tokens" in usage:
                ct = usage["completion_tokens"]
    lat = time.perf_counter() - t0
    itl = None
    if len(chunk_times) >= 2:
        diffs = [chunk_times[i + 1] - chunk_times[i] for i in range(len(chunk_times) - 1)]
        itl = statistics.mean(diffs)
    return ttft, itl, lat, ct


def wait_health(port, timeout_s, proc=None):
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if proc is not None and proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(2)
    return False


def launch_server(model_path, tp, gpu, port, extra_args):
    env = dict(os.environ)
    env["HPCC_PATH"] = env.get("HPCC_PATH", "/opt/hpcc")
    env["LD_LIBRARY_PATH"] = ":".join(
        filter(
            None,
            [
                "/opt/hpcc/ompi/lib",
                "/opt/hpcc/lib64",
                "/opt/hpcc/lib",
                "/opt/hpcc/htgpu_llvm/lib",
                env.get("LD_LIBRARY_PATH"),
            ],
        )
    )
    env["CUDA_HOME"] = env.get("CUDA_HOME", "/home/test/vllm-build/cuda-toolkit")
    env["CPATH"] = env.get("CPATH", "/home/test/cu-bridge/CUDA_DIR/include")
    # ninja (triton/JIT shell-out) lives in the venv bin; /opt/hpcc/bin has SDK
    # tools. Prepend both so JIT compilation works under the launched server.
    # sys.executable = <venv>/bin/python -> dirname once = <venv>/bin.
    venv_bin = os.path.dirname(os.path.abspath(sys.executable))
    env["PATH"] = os.pathsep.join(
        filter(None, [venv_bin, "/opt/hpcc/bin", env.get("PATH")])
    )
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["SGLANG_IS_FLASHINFER_AVAILABLE"] = "false"
    env["SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK"] = "1"
    env["SGLANG_GDN_CHUNK_H_NUM_STAGES"] = "1"
    cmd = [
        sys.executable,
        "-m",
        "sglang.launch_server",
        "--model-path",
        model_path,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--tp",
        str(tp),
        "--image-processor-backend",
        "pil",
        # Prefill graph must stay off on this stack: capture goes through
        # BreakableCUDAGraph, which requires the NVIDIA-only cuda-python
        # package (absent here; the scheduler dies at capture). Wave-2
        # boundary record.
        "--disable-prefill-cuda-graph",
    ]
    # Decode CUDA graph: ON by default (wave-2 validated on real hardware:
    # 45-min mixed-load soak with zero decode fallbacks / zero crashes,
    # VLM path and tp=2 verified, single-request decode 38 -> 86 tok/s).
    # SGLANG_BENCH_NO_GRAPHS=1 restores the wave-1 configuration (both
    # graphs off) for historical-caliber comparisons. Replaces the
    # wave-1 SGLANG_BENCH_KEEP_GRAPHS knob (whose drop-both-flags behavior
    # would enable prefill graphs and trip the boundary above).
    if os.environ.get("SGLANG_BENCH_NO_GRAPHS", "0") == "1":
        cmd += ["--disable-decode-cuda-graph"]
    cmd += extra_args
    log = open(f"/tmp/bench-server-{port}.log", "w")
    proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
    return proc, cmd


def teardown(proc):
    if proc is None:
        return
    try:
        proc.terminate()
        proc.wait(timeout=10)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def run_cell_text(port, C, in_len, out_len, n_prompts, vocab_size, seed_base, stream, timeout):
    """Run n_prompts text requests at concurrency C; return aggregate dict."""
    reqs = []
    for i in range(n_prompts):
        ids = make_input_ids(in_len, vocab_size, seed_base + i)
        reqs.append(ids)
    lats, tts, itls, cts = [], [], [], []

    def one(ids):
        if stream:
            ttft, itl, lat, ct = http_generate_stream(port, ids, out_len, timeout)
            return lat, ct, ttft, itl
        else:
            lat, ct = http_generate_text(port, ids, out_len, timeout)
            return lat, ct, None, None

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=C) as ex:
        results = list(ex.map(lambda ids: one(ids), reqs))
    wall = time.perf_counter() - t0
    for lat, ct, ttft, itl in results:
        lats.append(lat)
        cts.append(ct)
        if ttft is not None:
            tts.append(ttft)
        if itl is not None:
            itls.append(itl)
    lats_sorted = sorted(lats)
    total_out = sum(cts)
    total_in = in_len * n_prompts
    cell = {
        "concurrency": C,
        "in_len": in_len,
        "out_len": out_len,
        "n_prompts": n_prompts,
        "wall_s": round(wall, 3),
        "req_throughput": round(n_prompts / wall, 3) if wall > 0 else None,
        "output_tok_s": round(total_out / wall, 2) if wall > 0 else None,
        "total_tok_s": round((total_out + total_in) / wall, 2) if wall > 0 else None,
        "lat_mean_ms": round(statistics.mean(lats) * 1000, 2) if lats else None,
        "lat_median_ms": round(statistics.median(lats) * 1000, 2) if lats else None,
        "lat_p95_ms": round(_pct(lats_sorted, 0.95) * 1000, 2) if lats else None,
        "lat_p99_ms": round(_pct(lats_sorted, 0.99) * 1000, 2) if lats else None,
        "completion_tokens_total": total_out,
    }
    if tts:
        t_sorted = sorted(tts)
        cell["ttft_mean_ms"] = round(statistics.mean(tts) * 1000, 2)
        cell["ttft_median_ms"] = round(statistics.median(tts) * 1000, 2)
        cell["ttft_p95_ms"] = round(_pct(t_sorted, 0.95) * 1000, 2)
    if itls:
        cell["itl_mean_ms"] = round(statistics.mean(itls) * 1000, 2)
        cell["itl_median_ms"] = round(statistics.median(itls) * 1000, 2)
    return cell


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--port", type=int, default=31000)
    ap.add_argument("--workload", choices=["text", "vlm"], default="text")
    ap.add_argument("--concurrency", default=",".join(map(str, DEFAULT_CONCURRENCY)))
    ap.add_argument("--lengths", default=",".join(f"{a}x{b}" for a, b in DEFAULT_LENGTHS))
    ap.add_argument("--n-prompts", type=int, default=0, help="0 = auto (max(C,32))")
    ap.add_argument("--stream", action="store_true", help="measure TTFT/ITL via streaming")
    ap.add_argument("--serve-timeout", type=int, default=900)
    ap.add_argument("--req-timeout", type=int, default=600)
    ap.add_argument("--output-json", required=True)
    ap.add_argument("--extra-args", default="", help="extra launch_server args")
    ap.add_argument("--skip-launch", action="store_true", help="server already running on --port")
    args = ap.parse_args()

    concurrency = [int(x) for x in args.concurrency.split(",") if x.strip()]
    lengths = []
    for tok in args.lengths.split(","):
        tok = tok.strip()
        if not tok:
            continue
        a, b = tok.split("x")
        lengths.append((int(a), int(b)))
    extra = args.extra_args.split() if args.extra_args.strip() else []

    vocab_size = read_vocab_size(args.model_path)
    print(f"[bench] model={args.model_path} tp={args.tp} gpu={args.gpu} workload={args.workload}")
    print(f"[bench] vocab_size={vocab_size} concurrency={concurrency} lengths={lengths}")

    proc = None
    if not args.skip_launch:
        print("[bench] launching server ...")
        proc, cmd = launch_server(args.model_path, args.tp, args.gpu, args.port, extra)
        print(f"[bench] server pid={proc.pid} cmd={' '.join(cmd)}")
        ok = wait_health(args.port, args.serve_timeout, proc)
        print(f"[bench] health_ok={ok}")
        if not ok:
            print("[bench] SERVER FAILED TO START; see /tmp/bench-server-%d.log" % args.port)
            teardown(proc)
            sys.exit(2)

    image_uri = None
    if args.workload == "vlm":
        image_uri = make_test_image(224, 224, seed=42)
        if image_uri is None:
            print("[bench] VLM workload needs PIL; aborting")
            teardown(proc)
            sys.exit(3)

    all_cells = []

    def _dump():
        # incremental write so partial results survive an interrupted run
        with open(args.output_json, "w") as f:
            json.dump(
                {
                    "model_path": args.model_path,
                    "tp": args.tp,
                    "gpu": args.gpu,
                    "workload": args.workload,
                    "vocab_size": vocab_size,
                    "stream": args.stream,
                    "cells": all_cells,
                },
                f,
                indent=2,
            )

    try:
        for C in concurrency:
            # prompts must be >= C so real concurrency reaches C (a cap below C
            # would silently under-run the requested concurrency). 2 waves for
            # stable throughput, capped at 256 to bound the longest cells.
            n = args.n_prompts if args.n_prompts > 0 else max(8, min(C * 2, 256))
            for (in_len, out_len) in lengths:
                t_cell = time.time()
                if args.workload == "text":
                    cell = run_cell_text(
                        args.port, C, in_len, out_len, n, vocab_size,
                        seed_base=C * 10000 + in_len, stream=args.stream, timeout=args.req_timeout,
                    )
                    cell["workload"] = "text"
                else:
                    # VLM group: image + text; reuse text runner shape but with chat endpoint
                    cell = run_cell_vlm(args.port, C, out_len, n, image_uri, args.stream, args.req_timeout)
                    cell["workload"] = "vlm"
                all_cells.append(cell)
                _dump()
                print(
                    f"[bench] C={C} {in_len}x{out_len} "
                    f"out_tok_s={cell.get('output_tok_s')} req_s={cell.get('req_throughput')} "
                    f"lat_med={cell.get('lat_median_ms')}ms ttft_med={cell.get('ttft_median_ms')}ms "
                    f"({time.time()-t_cell:.1f}s)"
                )
    finally:
        if proc is not None:
            print("[bench] tearing down server ...")
            teardown(proc)

    out = {
        "model_path": args.model_path,
        "tp": args.tp,
        "gpu": args.gpu,
        "workload": args.workload,
        "vocab_size": vocab_size,
        "stream": args.stream,
        "cells": all_cells,
    }
    with open(args.output_json, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[bench] wrote {args.output_json}")


def run_cell_vlm(port, C, out_len, n_prompts, image_uri, stream, timeout):
    """VLM group: n_prompts image+text chat requests at concurrency C."""
    prompt = "Describe this image in detail."
    lats, tts, itls, cts = [], [], [], []

    def one(_):
        if stream:
            return chat_vlm(port, image_uri, prompt, out_len, timeout)
        else:
            # non-stream fallback: measure wall only
            t0 = time.perf_counter()
            chat_vlm(port, image_uri, prompt, out_len, timeout)
            return None, None, time.perf_counter() - t0, 0

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=C) as ex:
        results = list(ex.map(one, range(n_prompts)))
    wall = time.perf_counter() - t0
    for ttft, itl, lat, ct in results:
        lats.append(lat)
        cts.append(ct or 0)
        if ttft is not None:
            tts.append(ttft)
        if itl is not None:
            itls.append(itl)
    lats_sorted = sorted(lats)
    total_out = sum(cts)
    cell = {
        "concurrency": C,
        "out_len": out_len,
        "n_prompts": n_prompts,
        "wall_s": round(wall, 3),
        "req_throughput": round(n_prompts / wall, 3) if wall > 0 else None,
        "output_tok_s": round(total_out / wall, 2) if wall > 0 else None,
        "lat_mean_ms": round(statistics.mean(lats) * 1000, 2) if lats else None,
        "lat_median_ms": round(statistics.median(lats) * 1000, 2) if lats else None,
        "lat_p95_ms": round(_pct(lats_sorted, 0.95) * 1000, 2) if lats else None,
        "completion_tokens_total": total_out,
    }
    if tts:
        t_sorted = sorted(tts)
        cell["ttft_mean_ms"] = round(statistics.mean(tts) * 1000, 2)
        cell["ttft_median_ms"] = round(statistics.median(tts) * 1000, 2)
    if itls:
        cell["itl_mean_ms"] = round(statistics.mean(itls) * 1000, 2)
    return cell


if __name__ == "__main__":
    main()
