#!/usr/bin/env python3
"""Summarize exported Ascend Omni DiT trace by operator class and shape."""
from __future__ import annotations

import csv
import glob
import pathlib
from collections import defaultdict

paths = glob.glob(
    "H3-case/profiling_20261216/omni_optimized_traces/**/"
    "mindstudio_profiler_output/op_summary_*.csv",
    recursive=True,
)
if not paths:
    raise SystemExit("no exported op_summary csv")

totals = defaultdict(float)
counts = defaultdict(int)
shapes = defaultdict(lambda: [0, 0.0])
with open(paths[0], newline="") as f:
    for row in csv.DictReader(f):
        try:
            duration = float(row["Task Duration(us)"])
        except (KeyError, ValueError):
            continue
        kind = row.get("OP Type", "unknown")
        name = row.get("Op Name", "")
        totals[kind] += duration
        counts[kind] += 1
        if kind == "MatMulV3":
            key = (name, row.get("Input Shapes", ""), row.get("Output Shapes", ""))
            shapes[key][0] += 1
            shapes[key][1] += duration

print(f"trace={pathlib.Path(paths[0]).parent}")
print("operator,total_ms,count,share_of_listed")
denom = sum(totals.values())
for kind, total in sorted(totals.items(), key=lambda x: -x[1]):
    print(f"{kind},{total/1000:.3f},{counts[kind]},{total/denom:.4%}")
print("top_matmul_shapes,total_ms,count")
for (name, inp, out), (count, total) in sorted(shapes.items(), key=lambda x: -x[1][1])[:20]:
    print(f"{name} input={inp} output={out},{total/1000:.3f},{count}")
