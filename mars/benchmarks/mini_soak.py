#!/usr/bin/env python3
"""mini_soak.py — interleaved mixed-profile soak WITH variant text capture.

Same profile rotation as soak_load.py (the A12 soak), but captures the full
texts[0] of every distinct output variant per profile, so divergences can be
inspected for coherence (near-tie flip vs garbled). Shorter duration for the
wave-2 A-verdict follow-up.

Usage: python mini_soak.py --port 31028 --minutes 8
"""
import argparse
import hashlib
import json
import os
import random
import statistics
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

PROFILES = [
    ("p1", 1, 3072, 256),
    ("p2", 16, 1024, 256),
    ("p3", 64, 256, 128),
    ("p4", 32, 512, 512),
    ("p5", 8, 2048, 256),
]
VOCAB = 248320


def make_ids(n, seed):
    rnd = random.Random(seed)
    return [rnd.randrange(64, VOCAB) for _ in range(n)]


def gen(port, ids, out_len):
    body = json.dumps({
        "input_ids": ids,
        "sampling_params": {"temperature": 0.0, "max_new_tokens": out_len, "min_new_tokens": out_len},
    }).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/generate", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        obj = json.loads(r.read())
    return obj.get("text", "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--minutes", type=int, default=8)
    args = ap.parse_args()

    W = "/home/test/sglang-perf-wave2"
    os.makedirs(f"{W}/minisoak-variants", exist_ok=True)
    deadline = time.time() + args.minutes * 60
    state = {name: {"hashes": {}, "texts0": {}, "rounds": 0, "errors": 0, "tok_s": []}
             for name, _, _, _ in PROFILES}
    rd = 0
    while time.time() < deadline:
        rd += 1
        for name, C, in_len, out_len in PROFILES:
            if time.time() >= deadline:
                break
            seed = sum(ord(ch) for ch in name) * 1000  # same fixed seeds as soak_load
            ids_list = [make_ids(in_len, seed + i) for i in range(C)]
            t0 = time.perf_counter()
            try:
                with ThreadPoolExecutor(max_workers=C) as ex:
                    texts = list(ex.map(lambda t: gen(args.port, t[0], t[1]),
                                        [(ids, out_len) for ids in ids_list]))
            except Exception as e:
                state[name]["errors"] += 1
                print(f"[mini] round {rd} {name} ERROR {type(e).__name__}: {str(e)[:120]}", flush=True)
                continue
            wall = time.perf_counter() - t0
            tt = out_len * C
            st = state[name]
            st["rounds"] += 1
            st["tok_s"].append(tt / wall)
            h0 = hashlib.sha256(texts[0].encode()).hexdigest()[:8]
            st["hashes"][h0] = st["hashes"].get(h0, 0) + 1
            if h0 not in st["texts0"]:
                st["texts0"][h0] = texts[0]
                with open(f"{W}/minisoak-variants/{name}-r{rd}-{h0}.txt", "w") as f:
                    f.write(texts[0])
                print(f"[mini] round {rd} {name}: NEW texts0 variant {h0}", flush=True)
    print("\n[mini] ===== SUMMARY =====", flush=True)
    total_errors = 0
    for name, _, _, _ in PROFILES:
        st = state[name]
        med = statistics.median(st["tok_s"]) if st["tok_s"] else 0
        nh = len(st["hashes"])
        total_errors += st["errors"]
        print(f"[mini] {name}: rounds={st['rounds']} median_tok/s={med:.1f} "
              f"texts0_variants={nh} errors={st['errors']} dist={st['hashes']}", flush=True)
    print(f"[mini] RESULT: {'PASS' if total_errors == 0 else 'FAIL'} (errors={total_errors})", flush=True)
    # variant divergence analysis
    for name, _, _, _ in PROFILES:
        st = state[name]
        if len(st["texts0"]) > 1:
            vs = list(st["texts0"].items())
            for i in range(len(vs)):
                for j in range(i + 1, len(vs)):
                    a, b = vs[i][1], vs[j][1]
                    k = 0
                    while k < min(len(a), len(b)) and a[k] == b[k]:
                        k += 1
                    print(f"[mini] {name}: {vs[i][0]} vs {vs[j][0]} common_prefix={k}", flush=True)
                    print(f"[mini]   A[{k}:{k+50}]={a[k:k+50]!r}", flush=True)
                    print(f"[mini]   B[{k}:{k+50}]={b[k:k+50]!r}", flush=True)


if __name__ == "__main__":
    main()