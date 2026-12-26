#!/usr/bin/env python3
"""Summarize bench_matrix.py JSON output(s) into markdown tables for the report.

Usage:
  python summarize_bench.py /tmp/bench-101-*.json [more.json ...] > summary.md

Each input JSON is one (model, tp, workload) matrix run. Produces one markdown
table per run: rows = concurrency, columns = the three length slots (or a
single column per workload for VLM), showing output tok/s and latency.
"""
import json
import sys
from collections import defaultdict


def fmt(v, suffix=""):
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.2f}{suffix}"
    return f"{v}{suffix}"


def table_for_run(run):
    model = run["model_path"].rstrip("/").split("/")[-1]
    tp = run["tp"]
    workload = run["workload"]
    cells = run["cells"]
    # group by (concurrency) -> {length_key: cell}
    by_c = defaultdict(dict)
    lengths_seen = []
    for c in cells:
        if workload == "text":
            key = f"{c['in_len']}x{c['out_len']}"
        else:
            key = f"out{c['out_len']}"
        if key not in lengths_seen:
            lengths_seen.append(key)
        by_c[c["concurrency"]][key] = c
    conc = sorted(by_c.keys())

    lines = []
    lines.append(f"### {model} · tp={tp} · {workload}")
    lines.append("")
    # output tok/s table
    lines.append(f"**Output token throughput (tok/s)** — lengths: {', '.join(lengths_seen)}")
    lines.append("")
    header = "| C | " + " | ".join(lengths_seen) + " |"
    sep = "|---|" + "---|" * len(lengths_seen)
    lines.append(header)
    lines.append(sep)
    for c in conc:
        row = [str(c)]
        for key in lengths_seen:
            cell = by_c[c].get(key)
            row.append(fmt(cell.get("output_tok_s")) if cell else "—")
        lines.append("| " + " | ".join(row) + " |")
    lines.append("")
    # latency table (median)
    lines.append("**Latency median (ms)**")
    lines.append("")
    lines.append(header)
    lines.append(sep)
    for c in conc:
        row = [str(c)]
        for key in lengths_seen:
            cell = by_c[c].get(key)
            row.append(fmt(cell.get("lat_median_ms")) if cell else "—")
        lines.append("| " + " | ".join(row) + " |")
    lines.append("")
    # TTFT table if present
    if any(c.get("ttft_median_ms") is not None for c in cells):
        lines.append("**TTFT median (ms)**")
        lines.append("")
        lines.append(header)
        lines.append(sep)
        for c in conc:
            row = [str(c)]
            for key in lengths_seen:
                cell = by_c[c].get(key)
                row.append(fmt(cell.get("ttft_median_ms")) if cell else "—")
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")
    return "\n".join(lines)


def main():
    if len(sys.argv) < 2:
        print("usage: summarize_bench.py <bench.json> [...]", file=sys.stderr)
        sys.exit(1)
    out = []
    for path in sys.argv[1:]:
        try:
            run = json.load(open(path))
        except Exception as e:
            out.append(f"### {path}\n\n(load error: {e})\n")
            continue
        out.append(table_for_run(run))
    print("\n".join(out))


if __name__ == "__main__":
    main()