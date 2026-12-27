#!/usr/bin/env python3
"""div20.py — 20-prompt temp-0 divergence study for build-to-build comparison.

Mix: 10 /generate prompts (deterministic input_ids, 64 forced tokens) +
10 /v1/chat/completions prompts (64 forced tokens). Writes {tag}.json with
full texts for offline comparison.

Usage: python div20.py --port 31021 --tag baseline
"""
import argparse
import json
import urllib.request

GEN_PROMPTS = [
    # deterministic random-id sequences at several lengths
    ("g0", 256), ("g1", 512), ("g2", 1024), ("g3", 2048), ("g4", 3072),
    ("g5", 256), ("g6", 1024), ("g7", 3072), ("g8", 512), ("g9", 2048),
]
CHAT_PROMPTS = [
    ("c0", "The capital of France is"),
    ("c1", "Q: What is 17 + 25?\nA:"),
    ("c2", "def hello_world:"),
    ("c3", "Once upon a time"),
    ("c4", "The three laws of robotics are"),
    ("c5", "Explain gravity in one sentence:"),
    ("c6", "SELECT * FROM users WHERE"),
    ("c7", "The chemical symbol for gold is"),
    ("c8", "In the year 2050,"),
    ("c9", "Translate to French: Good morning"),
]


def gen(port, seed, n_ids, out_len=64):
    ids = [((seed * 104729 + i * 7919) % 200000) + 1000 for i in range(n_ids)]
    body = json.dumps({
        "input_ids": ids,
        "sampling_params": {"temperature": 0.0, "max_new_tokens": out_len, "min_new_tokens": out_len},
    }).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/generate", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        obj = json.loads(r.read())
    return obj.get("text", "")


def chat(port, prompt, out_len=64):
    body = json.dumps({
        "model": "default",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": out_len, "min_tokens": out_len, "temperature": 0.0,
    }).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        obj = json.loads(r.read())
    return obj["choices"][0]["message"]["content"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    out = {"tag": args.tag, "gen": {}, "chat": {}}
    for name, n in GEN_PROMPTS:
        out["gen"][name] = gen(args.port, GEN_PROMPTS.index((name, n)), n)
        print(f"[div20] gen {name} n={n} len={len(out['gen'][name])}", flush=True)
    for name, prompt in CHAT_PROMPTS:
        out["chat"][name] = chat(args.port, prompt)
        print(f"[div20] chat {name} len={len(out['chat'][name])}", flush=True)
    path = f"/home/test/sglang-perf-wave1/div20-{args.tag}.json"
    with open(path, "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"[div20] wrote {path}", flush=True)


if __name__ == "__main__":
    main()