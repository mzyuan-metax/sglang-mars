#!/usr/bin/env python3
"""Merge a partial bench_matrix rerun (high-concurrency cells) into a base JSON.

The base run used an older prompts-per-cell cap that silently under-ran the
top concurrency levels; this merges the corrected rerun cells (matched by
concurrency + workload key) into the base, producing one complete JSON.

Usage:
  python merge_bench.py <base.json> <rerun.json> <out.json>
"""
import json
import sys


def cell_key(c, workload):
    if workload == "text":
        return (c["concurrency"], c["in_len"], c["out_len"])
    return (c["concurrency"], c.get("out_len"))


def main():
    if len(sys.argv) != 4:
        print("usage: merge_bench.py <base.json> <rerun.json> <out.json>", file=sys.stderr)
        sys.exit(1)
    base_p, rerun_p, out_p = sys.argv[1:4]
    base = json.load(open(base_p))
    rerun = json.load(open(rerun_p))
    workload = base.get("workload", "text")

    # index rerun cells by key
    rerun_idx = {cell_key(c, workload): c for c in rerun["cells"]}
    merged, replaced = [], 0
    for c in base["cells"]:
        k = cell_key(c, workload)
        if k in rerun_idx:
            merged.append(rerun_idx[k])
            replaced += 1
        else:
            merged.append(c)
    # append any rerun cells not present in base (shouldn't happen, but safe)
    base_keys = {cell_key(c, workload) for c in base["cells"]}
    for c in rerun["cells"]:
        if cell_key(c, workload) not in base_keys:
            merged.append(c)
            replaced += 1

    base["cells"] = merged
    base["note"] = "high-concurrency cells merged from corrected rerun (prompts >= concurrency)"
    json.dump(base, open(out_p, "w"), indent=2)
    print(f"merged {replaced} cells -> {out_p} (total {len(merged)})")


if __name__ == "__main__":
    main()