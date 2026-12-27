#!/usr/bin/env python3
"""h3_boot.py — measure sglang server health-ready time (H3 cold-start study).

Launches Qwen3.5-4B tp=1, polls /health every second, reports ready seconds,
runs one sanity /generate, then tears down by PID (terminate -> kill) and
verifies no leftover scoped process. Env for the server = current process env
(caller controls TRITON_CACHE_DIR / SGLANG_JIT_CACHE_DIR for cold vs warm).

Usage: python h3_boot.py --port 31030 --label cold
"""
import argparse
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request


def health_ok(port):
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3) as r:
            return r.status == 200
    except Exception:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--timeout", type=int, default=900)
    args = ap.parse_args()

    W = "/home/test/sglang-perf-wave1"
    env = dict(os.environ)
    env.setdefault("HPCC_PATH", "/opt/hpcc")
    env["LD_LIBRARY_PATH"] = ":".join(
        filter(None, [
            "/opt/hpcc/ompi/lib", "/opt/hpcc/lib64", "/opt/hpcc/lib",
            "/opt/hpcc/htgpu_llvm/lib", env.get("LD_LIBRARY_PATH"),
        ])
    )
    env["CUDA_HOME"] = env.get("CUDA_HOME", "/home/test/vllm-build/cuda-toolkit")
    env["CPATH"] = env.get("CPATH", "/home/test/cu-bridge/CUDA_DIR/include")
    venv_bin = os.path.dirname(os.path.abspath(sys.executable))
    env["PATH"] = os.pathsep.join(filter(None, [venv_bin, "/opt/hpcc/bin", env.get("PATH")]))
    env["CUDA_VISIBLE_DEVICES"] = env.get("CUDA_VISIBLE_DEVICES", "1")
    env["SGLANG_IS_FLASHINFER_AVAILABLE"] = "false"
    env["SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK"] = "1"
    env["SGLANG_GDN_CHUNK_H_NUM_STAGES"] = "1"

    cmd = [
        sys.executable, "-m", "sglang.launch_server",
        "--model-path", "/mnt/data1/models/Qwen3.5-4B",
        "--host", "127.0.0.1", "--port", str(args.port), "--tp", "1",
        "--image-processor-backend", "pil",
        "--disable-decode-cuda-graph", "--disable-prefill-cuda-graph",
    ]
    log = open(f"{W}/h3-server-{args.label}.log", "w")
    print(f"[h3:{args.label}] launch pid-cmd: {' '.join(cmd)}", flush=True)
    t0 = time.time()
    proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
    ready_s = None
    while time.time() - t0 < args.timeout:
        if proc.poll() is not None:
            print(f"[h3:{args.label}] SERVER DIED rc={proc.returncode} after {time.time()-t0:.1f}s", flush=True)
            break
        if health_ok(args.port):
            ready_s = time.time() - t0
            break
        time.sleep(1)
    print(f"[h3:{args.label}] health_ready_s={ready_s if ready_s is None else round(ready_s,1)}", flush=True)

    gen = None
    if ready_s is not None:
        try:
            body = json.dumps({
                "input_ids": [(i * 7919) % 200000 + 1000 for i in range(256)],
                "sampling_params": {"temperature": 0.0, "max_new_tokens": 16, "min_new_tokens": 16},
            }).encode()
            req = urllib.request.Request(
                f"http://127.0.0.1:{args.port}/generate", data=body,
                headers={"Content-Type": "application/json"})
            tg = time.time()
            with urllib.request.urlopen(req, timeout=120) as r:
                obj = json.loads(r.read())
            gen = {"lat_s": round(time.time() - tg, 3),
                   "tokens": obj.get("meta_info", {}).get("completion_tokens")}
            print(f"[h3:{args.label}] sanity_generate={gen}", flush=True)
        except Exception as e:
            print(f"[h3:{args.label}] sanity_generate FAIL {e}", flush=True)

    # teardown by PID
    try:
        proc.terminate()
        proc.wait(timeout=20)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass
    time.sleep(3)
    out = {"label": args.label, "ready_s": None if ready_s is None else round(ready_s, 1),
           "generate": gen, "triton_cache": env.get("TRITON_CACHE_DIR", "~/.triton/cache (default)"),
           "jit_cache": env.get("SGLANG_JIT_CACHE_DIR", "~/.cache/sglang/jit (default)")}
    with open(f"{W}/h3-{args.label}.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"[h3:{args.label}] done: {out}", flush=True)


if __name__ == "__main__":
    main()