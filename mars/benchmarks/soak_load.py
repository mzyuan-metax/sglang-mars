#!/usr/bin/env python3
"""soak_load.py — sustained mixed-concurrency /generate load for the
wave-2 cuda-graph soak (A1). Rotates load profiles until the deadline;
at temp 0 each profile's completion text must be stable across batches
(determinism check under sustained graph replay).

Usage: python soak_load.py --port 31023 --minutes 45
"""
import argparse
import hashlib
import json
import random
import statistics
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

# (name, concurrency, in_len, out_len)
PROFILES = [
    ("p1-c1-3072x256", 1, 3072, 256),
    ("p2-c16-1024x256", 16, 1024, 256),
    ("p3-c64-256x128", 64, 256, 128),
    ("p4-c32-512x512", 32, 512, 512),
    ("p5-c8-2048x256", 8, 2048, 256),
]


def make_ids(n, vocab, seed):
    rnd = random.Random(seed)
    return [rnd.randrange(64, vocab) for _ in range(n)]


def gen(port, ids, out_len, timeout=600):
    body = json.dumps({
        "input_ids": ids,
        "sampling_params": {"temperature": 0.0, "max_new_tokens": out_len, "min_new_tokens": out_len},
    }).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/generate", data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        obj = json.loads(r.read())
    lat = time.perf_counter() - t0
    mi = obj.get("meta_info", {})
    return lat, obj.get("text", ""), mi.get("completion_tokens", 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--minutes", type=int, default=45)
    ap.add_argument("--vocab", type=int, default=248320)
    args = ap.parse_args()

    deadline = time.time() + args.minutes * 60
    stats = {name: {"batches": 0, "tok_s": [], "hashes": set(), "errors": 0}
             for name, _, _, _ in PROFILES}
    total_reqs = 0
    total_tokens = 0
    errors = 0
    round_i = 0
    while time.time() < deadline:
        round_i += 1
        for name, C, in_len, out_len in PROFILES:
            if time.time() >= deadline:
                break
            t0 = time.perf_counter()
            # FIXED seed per profile: identical inputs every round, so the
            # completion-text hash must be stable across batches (temp-0
            # determinism under sustained graph replay; radix cache hits are
            # part of the default serving path and must not change results).
            fixed_seed = sum(ord(ch) for ch in name) * 1000
            ids_list = [make_ids(in_len, args.vocab, seed=fixed_seed + i) for i in range(C)]
            texts, toks = [], []
            try:
                with ThreadPoolExecutor(max_workers=C) as ex:
                    futs = [ex.submit(gen, args.port, ids, out_len) for ids in ids_list]
                    for f in futs:
                        lat, text, ct = f.result()
                        texts.append(text)
                        toks.append(ct)
            except Exception as e:
                errors += 1
                stats[name]["errors"] += 1
                print(f"[soak] round {round_i} {name} ERROR: {type(e).__name__}: {str(e)[:150]}", flush=True)
                continue
            wall = time.perf_counter() - t0
            tt = sum(toks)
            stats[name]["batches"] += 1
            stats[name]["tok_s"].append(tt / wall if wall > 0 else 0)
            # determinism probe: fixed inputs each round -> one stable hash
            stats[name]["hashes"].add(hashlib.sha256(texts[0].encode()).hexdigest()[:12])
            total_reqs += C
            total_tokens += tt
            el = (time.time() - (deadline - args.minutes * 60)) / 60
            print(f"[soak] round {round_i} {name}: C={C} {in_len}x{out_len} "
                  f"wall={wall:.1f}s tok/s={tt/wall:.1f} elapsed={el:.1f}min "
                  f"total_reqs={total_reqs} errors={errors}", flush=True)

    print("\n[soak] ===== SUMMARY =====", flush=True)
    print(f"[soak] elapsed={args.minutes}min rounds={round_i} reqs={total_reqs} "
          f"tokens={total_tokens} errors={errors}", flush=True)
    determinism_ok = True
    for name, _, _, _ in PROFILES:
        s = stats[name]
        med = statistics.median(s["tok_s"]) if s["tok_s"] else 0
        nh = len(s["hashes"])
        if nh != 1:
            determinism_ok = False
        print(f"[soak] {name}: batches={s['batches']} median_tok/s={med:.1f} "
              f"errors={s['errors']} distinct_output_hashes={nh}", flush=True)
    ok = errors == 0 and determinism_ok
    print(f"[soak] RESULT: {'PASS' if ok else 'FAIL'} "
          f"(errors={errors}, determinism={'ok' if determinism_ok else 'BROKEN'})", flush=True)
    with open(f"/home/test/sglang-perf-wave2/soak-result-{args.port}.json", "w") as f:
        json.dump({"minutes": args.minutes, "rounds": round_i, "reqs": total_reqs,
                   "tokens": total_tokens, "errors": errors,
                   "determinism_ok": determinism_ok,
                   "profiles": {name: {"batches": stats[name]["batches"],
                                       "median_tok_s": statistics.median(stats[name]["tok_s"]) if stats[name]["tok_s"] else None,
                                       "errors": stats[name]["errors"],
                                       "distinct_output_hashes": len(stats[name]["hashes"])}
                                for name, _, _, _ in PROFILES}}, f, indent=2)


if __name__ == "__main__":
    main()