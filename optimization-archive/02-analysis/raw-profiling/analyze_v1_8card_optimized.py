#!/usr/bin/env python3
"""Analysis of the 8-card SP=8 optimized run (A1+A2+A3):
- A1: static VSA tile64 metadata, no host sync (full_index/pad_idx cached, int8 mask, static empty-row fix)
- A2: gate_compress GEMM on a dedicated NPU stream overlapped with q/k/v All-to-All
- A3: fast indexed pad fill (`x[:, pad_idx] = 0`) replacing `index_fill_`

Because the gate GEMM now runs on an auxiliary stream (Stream ID 49), this
script computes compute/communication overlap across all compute streams
(main Stream ID 61 + auxiliary Stream ID 49) in addition to the main-stream-only
numbers for direct comparison with the baseline E0 analysis.
"""
from __future__ import annotations

import glob
import pathlib
import time
from typing import Any

import numpy as np
import pandas as pd

from analyze_v1_8card import (
    BIG_MM_SHAPES,
    ROOT,
    analyze_host,
    classify_comm,
    classify_compute,
    detect_dit_window,
    intersect_len,
    jdump,
    load_kernels,
    merge_intervals,
    parse_header,
    union_len,
)

HERE = pathlib.Path(__file__).resolve().parent
OUT_DIR = HERE / "8card_optimized"


def rank0_out_dir() -> pathlib.Path:
    cands = sorted(glob.glob(str(ROOT / "traces8" / "diffusion_rank0" / "NRE-*" / "ASCEND_PROFILER_OUTPUT")))
    if not cands:
        raise FileNotFoundError("no ASCEND_PROFILER_OUTPUT for rank0")
    return pathlib.Path(cands[-1])


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = rank0_out_dir()
    t0 = time.time()
    df = load_kernels(out)
    cs = df[df["Stream ID"] == 61].sort_values("rel").copy()
    win = detect_dit_window(cs, df)
    a, b = win["dit_start"], win["dit_end"]
    print(f"[rank0-opt] trace={out}", flush=True)
    print(f"[rank0-opt] loaded {len(df)} kernels in {time.time()-t0:.1f}s; DiT window {a:.4f}-{b:.4f} ({win['dit_span']:.4f}s)", flush=True)

    ddf = df[(df.rel >= a - 1e-6) & (df.rel <= b + 1e-6)].copy()
    compute_cores = {"AI_CORE", "AI_VECTOR_CORE", "MIX_AIC", "MIX_AIV"}
    comp_all = ddf[ddf["Accelerator Core"].isin(compute_cores)].sort_values("rel").copy()
    comp_main = comp_all[comp_all["Stream ID"] == 61].copy()
    comm = ddf[ddf["Accelerator Core"] == "COMMUNICATION"].sort_values("rel").copy()
    comm["kind"] = comm["Name"].map(classify_comm)
    comp_all["cat"] = [classify_compute(n, s) for n, s in zip(comp_all["Name"], comp_all["Input Shapes"])]

    iv_all = list(zip(comp_all["rel"], comp_all["end"]))
    iv_main = list(zip(comp_main["rel"], comp_main["end"]))
    busy_all = union_len(iv_all)
    busy_main = union_len(iv_main)
    bubble_all = win["dit_span"] - busy_all
    bubble_main = win["dit_span"] - busy_main

    def comm_stats(kind: str) -> dict:
        g = comm[comm["kind"] == kind]
        if not len(g):
            return {"count": 0}
        iv = list(zip(g["rel"], g["end"]))
        ul = union_len(iv)
        ov_all = intersect_len(iv, iv_all)
        ov_main = intersect_len(iv, iv_main)
        d = g["dur_s"].values * 1e3
        return {
            "count": int(len(g)),
            "sum_s": float(g["dur_s"].sum()),
            "union_s": float(ul),
            "overlap_all_compute_s": float(ov_all),
            "nonoverlap_all_compute_s": float(ul - ov_all),
            "overlap_main_compute_s": float(ov_main),
            "nonoverlap_main_compute_s": float(ul - ov_main),
            "min_ms": float(np.min(d)),
            "p50_ms": float(np.median(d)),
            "p90_ms": float(np.percentile(d, 90)),
            "max_ms": float(np.max(d)),
        }

    comm_summary = {k: comm_stats(k) for k in ("alltoall", "allgather")}

    # compute stream usage
    stream_summary = {}
    for sid, g in comp_all.groupby("Stream ID"):
        stream_summary[str(int(sid))] = {
            "count": int(len(g)),
            "busy_s": float(union_len(list(zip(g["rel"], g["end"])))),
            "kernel_sum_s": float(g["dur_s"].sum()),
            "top_names": g.groupby("Name")["dur_s"].sum().sort_values(ascending=False).head(6).to_dict(),
        }

    cats = comp_all.groupby("cat")["dur_s"].sum().to_dict()
    categories = {k: float(v) for k, v in cats.items()}
    categories["comm_alltoall"] = comm_summary["alltoall"].get("sum_s", 0.0)
    categories["comm_allgather"] = comm_summary["allgather"].get("sum_s", 0.0)

    # Big5 MatMul across all compute streams
    mm = comp_all[
        comp_all["Name"].str.startswith("aclnnMatmul_MatMulV3Common")
        | comp_all["Name"].str.startswith("aclnnAddmm_MatMulV3Common")
    ].copy()
    big5 = []
    for shape, label in BIG_MM_SHAPES.items():
        g = mm[mm["Input Shapes"] == shape]
        if not len(g):
            continue
        dims = [int(x) for x in shape.strip('"').split(";")[0].split(",")]
        m_, k_ = dims
        n_ = int(shape.strip('"').split(";")[1].split(",")[0])
        flops = 2.0 * m_ * n_ * k_
        tot_flops = flops * len(g)
        big5.append(
            {
                "shape": shape,
                "label": label,
                "count": int(len(g)),
                "sum_s": float(g["dur_s"].sum()),
                "avg_ms": float(g["dur_s"].mean() * 1e3),
                "min_ms": float(g["dur_s"].min() * 1e3),
                "max_ms": float(g["dur_s"].max() * 1e3),
                "flops_per_call": flops,
                "total_flops": tot_flops,
                "tflops": float(tot_flops / (g["dur_s"].sum() * 1e12)),
                "stream_ids": sorted(set(int(x) for x in g["Stream ID"])),
            }
        )
    big5_sum = sum(x["sum_s"] for x in big5)
    big5_flops = sum(x["total_flops"] for x in big5)
    matmul_summary = {
        "big5_sum_s": float(big5_sum),
        "big5_total_flops": float(big5_flops),
        "big5_tflops": float(big5_flops / (big5_sum * 1e12)),
        "big5": big5,
        "all_matmul_in_dit_s": float(mm["dur_s"].sum()),
    }

    # top ops in window (all compute streams)
    top_ops = [
        {"name": name, "count": int(len(g)), "sum_s": float(g["dur_s"].sum()), "avg_ms": float(g["dur_s"].mean() * 1e3)}
        for name, g in sorted(comp_all.groupby("Name"), key=lambda kv: kv[1]["dur_s"].sum(), reverse=True)[:35]
    ]

    # BSA op stats
    bsa = comp_all[comp_all["cat"] == "bsa"]
    bsa_summary = {
        "count": int(len(bsa)),
        "sum_s": float(bsa["dur_s"].sum()),
        "avg_ms": float(bsa["dur_s"].mean() * 1e3),
        "min_ms": float(bsa["dur_s"].min() * 1e3),
        "max_ms": float(bsa["dur_s"].max() * 1e3),
        "stream_ids": sorted(set(int(x) for x in bsa["Stream ID"])),
    }

    # host sqlite
    host = analyze_host(out)

    # headers
    headers = {
        "baseline_4card": parse_header(ROOT / "headers" / "v1_t2va_f360_baseline.hdr"),
        "profiled_4card": parse_header(ROOT / "headers" / "v1_t2va_f360_profiled.hdr"),
        "baseline_8card": [parse_header(ROOT / "headers" / f"v1_t2va_f360_8card_run{i}.hdr") for i in (1, 2, 3)],
        "optimized_8card": [parse_header(ROOT / "headers" / f"v1_t2va_f360_8card_a123_run{i}.hdr") for i in (1, 2, 3)],
        "profiled_optimized_8card": parse_header(ROOT / "headers" / "v1_t2va_f360_8card_a123_profiled.hdr"),
    }

    results: dict[str, Any] = {
        "meta": {
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "script": "analyze_v1_8card_optimized.py",
            "rank0_output_dir": str(out),
            "notes": [
                "Optimized run: A1 static VSA tile64 metadata + A2 gate GEMM aux-stream overlap + A3 fast indexed pad fill.",
                "Compute intervals include main Stream ID 61 and auxiliary gate-GEMM Stream ID 49; main-only numbers are also reported for comparison with E0.",
            ],
        },
        "headers": headers,
        "window": win,
        "compute": {
            "all_compute_busy_s": busy_all,
            "all_compute_bubble_s": bubble_all,
            "all_compute_bubble_pct": bubble_all / win["dit_span"] * 100.0,
            "main_stream_busy_s": busy_main,
            "main_stream_bubble_s": bubble_main,
            "main_stream_bubble_pct": bubble_main / win["dit_span"] * 100.0,
            "streams": stream_summary,
        },
        "communication": comm_summary,
        "categories_dit_s": categories,
        "matmul": matmul_summary,
        "bsa": bsa_summary,
        "top_ops": top_ops,
        "host": host,
    }
    jdump(results, OUT_DIR / "analysis_results.json")
    pd.DataFrame(top_ops).to_csv(OUT_DIR / "dit_op_breakdown.csv", index=False)
    pd.DataFrame(big5).to_csv(OUT_DIR / "matmul_shapes.csv", index=False)
    print(f"[done] wrote {OUT_DIR / 'analysis_results.json'} in {time.time()-t0:.1f}s", flush=True)
    print("window_s", win["dit_span"])
    print("compute all", busy_all, "bubble", bubble_all, f"({bubble_all/win['dit_span']*100:.2f}%)")
    print("compute main", busy_main, "bubble", bubble_main, f"({bubble_main/win['dit_span']*100:.2f}%)")
    print("streams", {k: {kk: v[kk] for kk in ("count", "busy_s")} for k, v in stream_summary.items()})
    print("comm", comm_summary)
    print("cats", categories)
    print("big5", big5_sum, matmul_summary["big5_tflops"])
    print("bsa", bsa_summary)
    print("top host blocking", host.get("blocking_ops", [])[:12])
    print("top cann", host.get("cann_api_top", [])[:8])


if __name__ == "__main__":
    main()
