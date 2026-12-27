#!/usr/bin/env python3
"""p3probe.py — C=64 fixed-input determinism control probe.

Runs N rounds of C identical-input /generate requests (the soak's p3 shape:
256 in / 128 out, temp 0). Per round reports:
  - distinct output hashes across the C requests (within-wave consistency)
  - texts[0] hash (across-round stability)
On a new texts[0] variant, the full text is saved for near-tie analysis.

Usage: python p3probe.py --port 31026 --rounds 8 --tag g-on
"""
import argparse
import hashlib
import json
import os
import random
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

C, IN_LEN, OUT_LEN = 64, 256, 128
VOCAB = 248320
SEED = 777001  # fixed across rounds → identical inputs every round


def make_ids(n):
    rnd = random.Random(SEED)
    return [rnd.randrange(64, VOCAB) for _ in range(n)]


def gen(port, ids):
    body = json.dumps({
        "input_ids": ids,
        "sampling_params": {"temperature": 0.0, "max_new_tokens": OUT_LEN, "min_new_tokens": OUT_LEN},
    }).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/generate", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        obj = json.loads(r.read())
    return obj.get("text", "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--rounds", type=int, default=8)
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()

    W = "/home/test/sglang-perf-wave2"
    os.makedirs(f"{W}/p3variants", exist_ok=True)
    ids = make_ids(IN_LEN)
    first_hash = None
    variants = {}
    rounds_info = []
    for rd in range(args.rounds):
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=C) as ex:
            texts = list(ex.map(lambda _: gen(args.port, ids), range(C)))
        wall = time.perf_counter() - t0
        hashes = [hashlib.sha256(t.encode()).hexdigest()[:8] for t in texts]
        distinct = sorted(set(hashes))
        h0 = hashes[0]
        if first_hash is None:
            first_hash = h0
        if h0 not in variants:
            variants[h0] = texts[0]
            with open(f"{W}/p3variants/{args.tag}-round{rd}-{h0}.txt", "w") as f:
                f.write(texts[0])
        rounds_info.append({"round": rd, "wall_s": round(wall, 2),
                            "within_wave_distinct": len(distinct), "texts0_hash": h0})
        print(f"[p3:{args.tag}] round {rd}: wall={wall:.1f}s within_wave_distinct={len(distinct)} "
              f"texts0={h0} {'NEW-VARIANT' if h0 not in [r['texts0_hash'] for r in rounds_info[:-1]] else ''}",
              flush=True)

    # cross-round stability of texts[0]
    h0_list = [r["texts0_hash"] for r in rounds_info]
    stable = len(set(h0_list)) == 1
    print(f"[p3:{args.tag}] SUMMARY rounds={args.rounds} texts0_variants={len(set(h0_list))} "
          f"stable={stable} within_wave_max={max(r['within_wave_distinct'] for r in rounds_info)}",
          flush=True)
    # near-tie analysis: common prefixes between distinct texts[0] variants
    if len(variants) > 1:
        vs = list(variants.items())
        for i in range(len(vs)):
            for j in range(i + 1, len(vs)):
                a, b = vs[i][1], vs[j][1]
                k = 0
                while k < min(len(a), len(b)) and a[k] == b[k]:
                    k += 1
                print(f"[p3:{args.tag}] variant {vs[i][0]} vs {vs[j][0]}: common_prefix={k} chars",
                      flush=True)
                print(f"[p3:{args.tag}]   A[{k}:{k+60}]={a[k:k+60]!r}", flush=True)
                print(f"[p3:{args.tag}]   B[{k}:{k+60}]={b[k:k+60]!r}", flush=True)
    with open(f"{W}/p3probe-{args.tag}.json", "w") as f:
        json.dump({"tag": args.tag, "rounds": rounds_info,
                   "texts0_variants": len(set(h0_list)), "stable": stable,
                   "within_wave_max": max(r["within_wave_distinct"] for r in rounds_info)},
                  f, indent=2)


if __name__ == "__main__":
    main()