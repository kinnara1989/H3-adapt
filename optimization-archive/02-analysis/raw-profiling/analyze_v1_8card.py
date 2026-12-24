#!/usr/bin/env python3
"""Reproducible analysis of the FAST-H3 V1 4STEP 15s 768P T2VA 8-CARD SP=8 profiling run.

Inputs (all under ../):
  traces8/diffusion_rank{0..7}/NRE-*/ASCEND_PROFILER_OUTPUT/kernel_details.csv
  traces/diffusion_rank0/NRE-*/ASCEND_PROFILER_OUTPUT/{op_statistic.csv,step_trace_time.csv,
                                                       ascend_pytorch_profiler_0.db}
  headers/v1_t2va_f360_8card_profiled.hdr + 4-card baseline + 8card run1-3 headers

Outputs (written to this directory):
  analysis_results.json
  per_layer_times.csv
  phase_summary.csv
  dit_op_breakdown.csv
  bubbles_top.csv
  matmul_shapes.csv

All timestamps in the trace are relative seconds from the first recorded device
kernel (t0 of kernel_details.csv).  The DiT window is auto-detected as
[first DiT prep kernel, last DiT forward kernel before the VAE gap] and is
~0.894--33.409 s (32.515 s); the HTTP header reports diffuse = 32.436 s.
"""
from __future__ import annotations

import glob
import json
import math
import pathlib
import re
import sqlite3
import time
from typing import Any

import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
OUT_DIR = HERE / "8card"

# Routing parameters from /workspace/output.log (FASTVIDEO_VSA H3 routing line)
ROUTING = {
    "seq_len": 115840,
    "prefix_segments": [537, 1206],
    "video_shape": [107, 24, 42],
    "prefix_blocks": 28,
    "video_blocks": 1782,
    "video_topk_by_region": [179],
    "logical_blocks": 1810,
    "kernel_blocks": 1810,
    "heads": 7,
    "head_dim": 128,
    "block_size": 64,
    "base_schedule_calls": 200,  # 50 layers x 4 steps
}

BIG_MM_SHAPES = {
    '"13704,5376;21504,5376"': "qkv_proj",
    '"13704,5376;7168,5376"': "to_gate_compress",
    '"13704,7168;5376,7168"': "out_proj",
    '"13704,5376;28672,5376"': "mlp.gate_up",
    '"13704,14336;5376,14336"': "mlp.down",
}


def jdump(obj: Any, path: pathlib.Path) -> None:
    def conv(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            v = float(o)
            return None if (math.isnan(v) or math.isinf(v)) else v
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.bool_,)):
            return bool(o)
        raise TypeError(f"not serializable: {type(o)}")

    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=conv))


def rank_out_dir(r: int) -> pathlib.Path:
    cands = sorted(glob.glob(str(ROOT / "traces8" / f"diffusion_rank{r}" / "NRE-*" / "ASCEND_PROFILER_OUTPUT")))
    if not cands:
        raise FileNotFoundError(f"no ASCEND_PROFILER_OUTPUT for rank {r}")
    return pathlib.Path(cands[0])


def parse_header(path: pathlib.Path) -> dict:
    txt = path.read_text(errors="replace")
    out = {"raw_top": txt.splitlines()[:3]}
    for key in ("x-inference-time-s", "x-peak-memory-mb", "content-length"):
        m = re.search(rf"^{key}:\s*(.+)$", txt, re.M)
        if m:
            out[key] = float(m.group(1).strip())
    m = re.search(r"^x-stage-durations:\s*(.+)$", txt, re.M)
    if m:
        out["x-stage-durations"] = json.loads(m.group(1).strip())
    return out


def merge_intervals(iv: list[tuple[float, float]]) -> list[list[float]]:
    iv = sorted((float(a), float(b)) for a, b in iv if b > a)
    merged: list[list[float]] = []
    for a, b in iv:
        if merged and a <= merged[-1][1] + 1e-9:
            if b > merged[-1][1]:
                merged[-1][1] = b
        else:
            merged.append([a, b])
    return merged


def union_len(iv) -> float:
    return sum(b - a for a, b in merge_intervals(iv))


def intersect_len(iv1, iv2) -> float:
    m1 = merge_intervals(iv1)
    m2 = merge_intervals(iv2)
    total = 0.0
    i = j = 0
    while i < len(m1) and j < len(m2):
        lo = max(m1[i][0], m2[j][0])
        hi = min(m1[i][1], m2[j][1])
        if hi > lo:
            total += hi - lo
        if m1[i][1] < m2[j][1]:
            i += 1
        else:
            j += 1
    return total


def clip_interval(a: float, b: float, lo: float, hi: float) -> tuple[float, float] | None:
    aa, bb = max(a, lo), min(b, hi)
    return (aa, bb) if bb > aa else None


def classify_compute(name: str, shape: str) -> str:
    if "BlockSparseAttention" in name:
        return "bsa"
    if name.startswith("aclnnMatmul_MatMulV3Common") or name.startswith("aclnnAddmm_MatMulV3Common"):
        if shape in BIG_MM_SHAPES:
            return "matmul_big"
        return "matmul_other"
    if "BatchMatMulV3" in name or name.startswith("aclnnMatmul_BatchMatMulV3"):
        return "bmm"
    if "FlashAttentionScore" in name:
        return "flash_attention"
    return "vector_other"


def classify_comm(name: str) -> str:
    if "hcom_alltoall" in name:
        return "alltoall"
    if "hcom_allGather" in name:
        return "allgather"
    if "HcclLaunch" in name:
        return "hccl_launch"
    if "hcom_allReduce" in name or "hcom_broadcast" in name:
        return "other_hccl"
    if name == "AivKernel":
        return "aiv_notify"
    return "other_comm"


def load_kernels(out_dir: pathlib.Path, cols: list[str] | None = None) -> pd.DataFrame:
    path = out_dir / "kernel_details.csv"
    if cols is None:
        cols = [
            "Device_id",
            "Name",
            "Type",
            "Accelerator Core",
            "Stream ID",
            "Start Time(us)",
            "Duration(us)",
            "Wait Time(us)",
            "Block Num",
            "Mix Block Num",
            "Input Shapes",
            "Output Shapes",
            "aicore_time(us)",
            "aic_mac_time(us)",
            "aic_mac_ratio",
            "aic_scalar_time(us)",
            "aic_scalar_ratio",
            "aic_mte1_time(us)",
            "aic_mte1_ratio",
            "aic_mte2_time(us)",
            "aic_mte2_ratio",
            "aic_mte3_ratio",
            "aic_fixpipe_time(us)",
            "aic_fixpipe_ratio",
            "aiv_time(us)",
            "aiv_vec_time(us)",
            "aiv_vec_ratio",
            "aiv_mte2_ratio",
            "aiv_mte3_ratio",
            "cube_utilization(%)",
        ]
    df = pd.read_csv(path, usecols=lambda c: c in cols, low_memory=False)
    for c in ("Start Time(us)", "Duration(us)", "Wait Time(us)", "Stream ID"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df[df["Start Time(us)"].notna() & df["Duration(us)"].notna()].copy()
    t0 = df["Start Time(us)"].min()
    df["rel"] = (df["Start Time(us)"] - t0) / 1e6
    df.attrs["t0_us"] = float(t0)
    df["end"] = df["rel"] + df["Duration(us)"] / 1e6
    df["dur_s"] = df["Duration(us)"] / 1e6
    # normalize missing strings
    for c in ("Input Shapes", "Output Shapes", "Name"):
        if c in df.columns:
            df[c] = df[c].fillna("").astype(str)
    return df


def detect_dit_window(cs: pd.DataFrame, all_df: pd.DataFrame) -> dict:
    # token refiner: 2 layers x one qkv matmul each per step -> 8 calls of shape 537x5376 @ 21504x5376
    ref = cs[
        cs["Name"].str.contains("MatMulV3", na=False)
        & (cs["Input Shapes"] == '"537,5376;21504,5376"')
    ].sort_values("rel")
    if len(ref) != 8:
        raise RuntimeError(f"expected 8 refiner qkv matmuls, got {len(ref)}")
    refiner_starts = ref["rel"].values[0::2].astype(float)  # 4 steps
    # DiT start: earliest compute kernel in the 50 ms before first refiner (input prep)
    dit_start = float(cs[(cs.rel >= refiner_starts[0] - 0.05) & (cs.rel <= refiner_starts[0])].rel.min())
    # DiT end: last compute kernel before the >0.5 s gap that precedes the VAE decode kernels
    cs_sorted = cs.sort_values("rel").reset_index(drop=True)
    gap = cs_sorted["rel"].shift(-1) - cs_sorted["end"]
    candidates = cs_sorted.index[(gap > 0.5) & (cs_sorted["rel"] > refiner_starts[0] + 5.0)]
    if len(candidates) == 0:
        raise RuntimeError("could not locate VAE gap")
    idx = int(candidates[0])
    dit_end = float(cs_sorted.loc[idx, "end"])
    steps = []
    starts = [dit_start] + [float(x) for x in refiner_starts[1:]]
    bounds = starts + [dit_end]
    for k in range(4):
        steps.append({"step": k, "start": bounds[k], "end": bounds[k + 1], "dur": bounds[k + 1] - bounds[k]})
    return {
        "dit_start": dit_start,
        "dit_end": dit_end,
        "dit_span": dit_end - dit_start,
        "refiner_starts": [float(x) for x in refiner_starts],
        "steps": steps,
    }


def analyze_rank0() -> tuple[dict, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    out = rank_out_dir(0)
    t_start = time.time()
    df = load_kernels(out)
    print(f"[rank0] loaded {len(df)} kernels in {time.time()-t_start:.1f}s", flush=True)
    cs = df[df["Stream ID"] == 61].sort_values("rel").copy()
    comm_all = df[df["Accelerator Core"] == "COMMUNICATION"].sort_values("rel").copy()
    win = detect_dit_window(cs, df)
    dit_start, dit_end = win["dit_start"], win["dit_end"]
    print(f"[rank0] DiT window {dit_start:.4f} - {dit_end:.4f} ({win['dit_span']:.4f}s)", flush=True)

    # ---- restrict to DiT window ----
    dcs = cs[(cs.rel >= dit_start - 1e-6) & (cs.end <= dit_end + 1e-6)].copy()
    dcomm = comm_all[(comm_all.rel >= dit_start - 1e-6) & (comm_all.rel <= dit_end + 1e-6)].copy()
    dcomm["kind"] = dcomm["Name"].map(classify_comm)
    ddf = df[(df.rel >= dit_start - 1e-6) & (df.rel <= dit_end + 1e-6)].copy()
    ddf["comm_kind"] = np.where(ddf["Accelerator Core"] == "COMMUNICATION", ddf["Name"].map(classify_comm), "")
    dcs["cat"] = [classify_compute(n, s) for n, s in zip(dcs["Name"], dcs["Input Shapes"])]
    dcs = dcs.reset_index(drop=True)
    dcs["ord"] = np.arange(len(dcs))

    # ---- per-rank summary ----
    rank_summaries = {}
    for r in range(8):
        try:
            o = rank_out_dir(r)
        except FileNotFoundError:
            rank_summaries[f"rank{r}"] = {"note": "trace not analysed (only rank0 required for 8-card addendum)"}
            continue
        dfs = load_kernels(o, cols=["Device_id", "Name", "Accelerator Core", "Stream ID", "Start Time(us)", "Duration(us)", "Input Shapes"])
        css = dfs[dfs["Stream ID"] == 61].sort_values("rel").copy()
        w = detect_dit_window(css, dfs)
        a, b = w["dit_start"], w["dit_end"]
        wcs = css[(css.rel >= a) & (css.end <= b)]
        wcomm = dfs[(dfs["Accelerator Core"] == "COMMUNICATION") & (dfs.rel >= a) & (dfs.rel <= b)].copy()
        wcomm["kind"] = wcomm["Name"].map(classify_comm)
        is_mm = wcs["Name"].str.startswith("aclnnMatmul_MatMulV3Common") | wcs["Name"].str.startswith("aclnnAddmm_MatMulV3Common")
        bsa = wcs["Name"].str.contains("BlockSparseAttention", na=False)
        step_trace_path = o / "step_trace_time.csv"
        st = {}
        if step_trace_path.exists():
            stdf = pd.read_csv(step_trace_path)
            if len(stdf):
                for k, v in stdf.iloc[0].items():
                    try:
                        st[k] = float(v)
                    except Exception:
                        pass
        rank_summaries[f"rank{r}"] = {
            "device_id": int(pd.to_numeric(dfs["Device_id"], errors="coerce").dropna().iloc[0]) if "Device_id" in dfs and dfs["Device_id"].notna().any() else r + 4,
            "dit_start": a,
            "dit_end": b,
            "dit_span": b - a,
            "compute_busy_s": float(wcs["dur_s"].sum()),
            "kernel_count": int(len(wcs)),
            "bsa_count": int(bsa.sum()),
            "bsa_sum_s": float(wcs.loc[bsa, "dur_s"].sum()),
            "matmul_sum_s": float(wcs.loc[is_mm, "dur_s"].sum()),
            "alltoall_count": int((wcomm["kind"] == "alltoall").sum()),
            "alltoall_sum_s": float(wcomm.loc[wcomm["kind"] == "alltoall", "dur_s"].sum()),
            "allgather_count": int((wcomm["kind"] == "allgather").sum()),
            "allgather_sum_s": float(wcomm.loc[wcomm["kind"] == "allgather", "dur_s"].sum()),
            "vector_other_sum_s": float(wcs.loc[(~bsa) & (~is_mm), "dur_s"].sum()),
            "step_trace_time": st,
        }
        del dfs, css, wcs, wcomm

    # ---- bubbles / gaps in compute stream ----
    comp_iv = [(a, b) for a, b in zip(dcs["rel"], dcs["end"])]
    comp_merged = merge_intervals(comp_iv)
    comp_busy = sum(b - a for a, b in comp_merged)
    all_comm_iv = [(a, b) for a, b in zip(dcomm["rel"], dcomm["end"]) if b - a > 0]
    comm_kind_iv = {k: [(a, b) for a, b in zip(g["rel"], g["end"])] for k, g in dcomm.groupby("kind")}
    gaps = []
    for i in range(len(comp_merged) - 1):
        ga, gb = comp_merged[i][1], comp_merged[i + 1][0]
        if gb - ga > 1e-7:
            gaps.append((ga, gb))
    if comp_merged[0][0] > dit_start + 1e-7:
        gaps.insert(0, (dit_start, comp_merged[0][0]))
    if dit_end > comp_merged[-1][1] + 1e-7:
        gaps.append((comp_merged[-1][1], dit_end))

    def overlap_kind(ga, gb, kind):
        return intersect_len([(ga, gb)], comm_kind_iv.get(kind, []))

    bubble_rows = []
    bubble_by_class: dict[str, dict[str, float]] = {}
    for ga, gb in gaps:
        d = gb - ga
        oa = overlap_kind(ga, gb, "alltoall")
        og = overlap_kind(ga, gb, "allgather")
        oo = overlap_kind(ga, gb, "other_hccl")
        oo += overlap_kind(ga, gb, "aiv_notify") + overlap_kind(ga, gb, "other_comm")
        if oa > 0:
            cls = "alltoall"
        elif og > 0:
            cls = "allgather"
        elif oo > 0:
            cls = "other_comm"
        else:
            cls = "no_comm"
        step_idx = next((s["step"] for s in win["steps"] if s["start"] <= ga < s["end"]), -1)
        row = {
            "start": ga,
            "end": gb,
            "dur_ms": d * 1e3,
            "class": cls,
            "overlap_alltoall_ms": oa * 1e3,
            "overlap_allgather_ms": og * 1e3,
            "overlap_other_ms": oo * 1e3,
            "step": step_idx,
        }
        bubble_rows.append(row)
        bc = bubble_by_class.setdefault(cls, {"count": 0, "sum_ms": 0.0})
        bc["count"] += 1
        bc["sum_ms"] += d * 1e3
    bubble_df = pd.DataFrame(bubble_rows).sort_values("dur_ms", ascending=False)
    bubble_total_s = float(sum(r["dur_ms"] for r in bubble_rows) / 1e3)
    bubbles = {
        "window_span_s": win["dit_span"],
        "compute_busy_s": comp_busy,
        "bubble_total_s": bubble_total_s,
        "bubble_pct_of_window": bubble_total_s / win["dit_span"] * 100,
        "gap_count": len(gaps),
        "by_class": bubble_by_class,
        "top_gaps": bubble_df.head(20).to_dict(orient="records"),
        "over_0_5ms_count": int((bubble_df.dur_ms > 0.5).sum()),
        "over_0_5ms_sum_s": float(bubble_df.loc[bubble_df.dur_ms > 0.5, "dur_ms"].sum() / 1e3),
    }
    bubble_df.to_csv(OUT_DIR / "bubbles_top.csv", index=False)

    # ---- communication summary ----
    def comm_stats(kind: str) -> dict:
        g = dcomm[dcomm["kind"] == kind]
        if len(g) == 0:
            return {"count": 0}
        iv = [(a, b) for a, b in zip(g["rel"], g["end"])]
        ul = union_len(iv)
        ov = intersect_len(iv, comp_iv)
        durs_ms = g["dur_s"].values * 1e3
        s = {
            "count": int(len(g)),
            "sum_s": float(g["dur_s"].sum()),
            "union_s": float(ul),
            "overlap_compute_s": float(ov),
            "nonoverlap_s": float(ul - ov),
            "min_ms": float(np.min(durs_ms)),
            "p50_ms": float(np.median(durs_ms)),
            "p90_ms": float(np.percentile(durs_ms, 90)),
            "p99_ms": float(np.percentile(durs_ms, 99)),
            "max_ms": float(np.max(durs_ms)),
        }
        if kind in ("alltoall", "allgather"):
            # per-layer 5 alltoall calls etc
            pass
        return s

    comm_summary = {k: comm_stats(k) for k in ["alltoall", "allgather", "hccl_launch", "aiv_notify", "other_hccl", "other_comm"]}
    # hccl launch included in kernel_details (AI_CPU), not COMMUNICATION core
    hccl_launch = ddf[ddf["Name"].str.contains("HcclLaunchAicpuKernel", na=False)]
    comm_summary["hccl_launch"] = {
        "count": int(len(hccl_launch)),
        "sum_s": float(hccl_launch["dur_s"].sum()) if len(hccl_launch) else 0.0,
        "avg_ms": float(hccl_launch["dur_s"].mean() * 1e3) if len(hccl_launch) else 0.0,
        "max_ms": float(hccl_launch["dur_s"].max() * 1e3) if len(hccl_launch) else 0.0,
        "note": "HcclLaunchAicpuKernel runs on AI_CPU core, not COMMUNICATION core",
    }

    # ---- layer segmentation ----
    prenorm = dcs[dcs["Name"] == "_rms_norm_indexed_scale_shift_kernel"].sort_values("rel").reset_index(drop=True)
    gate_k = dcs[dcs["Name"] == "_indexed_gate_kernel"].sort_values("rel").reset_index(drop=True)
    if len(prenorm) != 200 or len(gate_k) != 200:
        raise RuntimeError(f"unexpected anchors prenorm={len(prenorm)} gate={len(gate_k)}")
    # Safer layer end: the first _indexed_gate_kernel after this layer's down matmul
    down_mat = dcs[
        dcs["Name"].str.contains("MatMulV3", na=False) & (dcs["Input Shapes"] == '"13704,14336;5376,14336"')
    ].sort_values("rel").reset_index(drop=True)
    if len(down_mat) != 200:
        raise RuntimeError("expected 200 down matmuls")

    # helper to find first kernel matching condition in interval
    def find_anchor(pred, lo, hi):
        m = dcs[(dcs.rel >= lo) & (dcs.rel <= hi) & pred(dcs)]
        if len(m) == 0:
            raise RuntimeError(f"anchor not found in [{lo},{hi}]")
        m = m.sort_values("rel")
        return m.iloc[0]

    phase_defs = [
        "pre_attn_norm",
        "qkv_qk_norm",
        "gate_proj_alltoall_vsa_prep",
        "bsa",
        "post_bsa_compress_out_alltoall",
        "out_proj",
        "pre_mlp_norm",
        "gate_up_swiglu",
        "down",
        "post_gate",
    ]
    phase_rows = []
    layer_records = []
    phase_op_pairs: dict[str, list[tuple[str, float]]] = {p: [] for p in phase_defs}

    for i in range(200):
        step = i // 50
        layer = i % 50
        lo = float(prenorm.loc[i, "rel"])
        down_end = float(down_mat.loc[i, "end"])
        cand = gate_k[gate_k["rel"] >= down_end - 1e-6]
        if len(cand) == 0:
            raise RuntimeError(f"gate kernel after down for layer {i} not found")
        gate_row = cand.iloc[0]
        layer_end = float(gate_row["end"])

        def find_ord(pred, lo_, hi_):
            m = dcs[(dcs.rel >= lo_) & (dcs.rel <= hi_) & pred(dcs)].sort_values("rel")
            if len(m) == 0:
                raise RuntimeError(f"anchor not found in [{lo_},{hi_}]")
            return m.iloc[0]

        qkv = find_ord(lambda d: (d["Name"].str.contains("MatMulV3", na=False)) & (d["Input Shapes"] == '"13704,5376;21504,5376"'), lo, layer_end)
        gate_proj = find_ord(lambda d: (d["Name"].str.contains("MatMulV3", na=False)) & (d["Input Shapes"] == '"13704,5376;7168,5376"'), lo, layer_end)
        bsa = find_ord(lambda d: d["Name"].str.contains("BlockSparseAttention", na=False), lo, layer_end)
        out_proj = find_ord(lambda d: (d["Name"].str.contains("MatMulV3", na=False)) & (d["Input Shapes"] == '"13704,7168;5376,7168"'), lo, layer_end)
        pre_mlp = find_ord(lambda d: d["Name"] == "_indexed_gate_rms_norm_scale_shift_kernel", lo, layer_end)
        gate_up = find_ord(lambda d: (d["Name"].str.contains("MatMulV3", na=False)) & (d["Input Shapes"] == '"13704,5376;28672,5376"'), lo, layer_end)

        # time boundaries (11 boundaries for 10 phases); kernel assignment by ordinal
        anchors = [prenorm.iloc[i], qkv, gate_proj, bsa, out_proj, pre_mlp, gate_up, down_mat.iloc[i], gate_row]
        boundaries = [
            (lo, float(qkv["rel"])),
            (float(qkv["rel"]), float(gate_proj["rel"])),
            (float(gate_proj["rel"]), float(bsa["rel"])),
            (float(bsa["rel"]), float(bsa["end"])),
            (float(bsa["end"]), float(out_proj["rel"])),
            (float(out_proj["rel"]), float(pre_mlp["rel"])),
            (float(pre_mlp["rel"]), float(gate_up["rel"])),
            (float(gate_up["rel"]), float(down_mat.loc[i, "rel"])),
            (float(down_mat.loc[i, "rel"]), float(gate_row["rel"])),
            (float(gate_row["rel"]), layer_end),
        ]
        ord_bounds = [
            int(anchors[0]["ord"]),
            int(qkv["ord"]),
            int(gate_proj["ord"]),
            int(bsa["ord"]),
            int(bsa["ord"]) + 1,
            int(out_proj["ord"]),
            int(pre_mlp["ord"]),
            int(gate_up["ord"]),
            int(down_mat.iloc[i]["ord"]),
            int(gate_row["ord"]),
            int(gate_row["ord"]) + 1,
        ]
        if layer < 49:
            next_start = float(prenorm.loc[i + 1, "rel"])
            cycle = next_start - lo
        else:
            cycle = np.nan

        rec = {
            "step": step,
            "layer": layer,
            "start": lo,
            "end": layer_end,
            "span_ms": (layer_end - lo) * 1e3,
            "cycle_ms": cycle * 1e3 if not math.isnan(cycle) else np.nan,
            "bsa_ms": float(bsa["dur_s"]) * 1e3,
        }
        for kk, key in [("matmul_big_ms", "matmul_big"), ("matmul_other_ms", "matmul_other"), ("bmm_ms", "bmm"),
                        ("vector_other_ms", "vector_other"), ("flash_attn_ms", "flash_attention")]:
            rec[kk] = 0.0
        rec.update({"alltoall_ms": 0.0, "allgather_ms": 0.0, "comm_other_ms": 0.0, "idle_ms": 0.0, "compute_ms": 0.0})

        for pname, (a, b), (o0, o1) in zip(phase_defs, boundaries, zip(ord_bounds[:-1], ord_bounds[1:])):
            w = max(b - a, 0.0)
            pcs = dcs.iloc[o0:o1]
            pcs = pcs[(pcs.rel >= a - 1e-6) & (pcs.rel < b + 1e-6)]
            pcomm = dcomm[(dcomm.rel >= a - 1e-6) & (dcomm.rel < b - 1e-6)] if b > a else dcomm.iloc[0:0]
            pcs_sum = float(pcs["dur_s"].sum())
            cat_sums = pcs.groupby("cat")["dur_s"].sum().to_dict()
            ivs = []
            for _, rr in pcs.iterrows():
                ci = clip_interval(float(rr.rel), float(rr.end), a, b)
                if ci:
                    ivs.append(ci)
            for _, rr in pcomm.iterrows():
                ci = clip_interval(float(rr.rel), float(rr.end), a, b)
                if ci:
                    ivs.append(ci)
            busy_union = union_len(ivs) if ivs else 0.0
            idle = max(w - busy_union, 0.0)
            row = {
                "layer_index": i, "step": step, "layer": layer, "phase": pname,
                "wall_ms": w * 1e3, "compute_ms": pcs_sum * 1e3,
                "matmul_big_ms": cat_sums.get("matmul_big", 0.0) * 1e3,
                "matmul_other_ms": cat_sums.get("matmul_other", 0.0) * 1e3,
                "bmm_ms": cat_sums.get("bmm", 0.0) * 1e3,
                "bsa_ms": cat_sums.get("bsa", 0.0) * 1e3,
                "flash_attn_ms": cat_sums.get("flash_attention", 0.0) * 1e3,
                "vector_other_ms": cat_sums.get("vector_other", 0.0) * 1e3,
                "alltoall_ms": float(pcomm.loc[pcomm["kind"] == "alltoall", "dur_s"].sum() * 1e3) if len(pcomm) else 0.0,
                "allgather_ms": float(pcomm.loc[pcomm["kind"] == "allgather", "dur_s"].sum() * 1e3) if len(pcomm) else 0.0,
                "comm_other_ms": float(pcomm.loc[~pcomm["kind"].isin(["alltoall", "allgather"]), "dur_s"].sum() * 1e3) if len(pcomm) else 0.0,
                "idle_ms": idle * 1e3,
            }
            phase_rows.append(row)
            for _, rr in pcs.iterrows():
                phase_op_pairs[pname].append((rr["Name"], float(rr["dur_s"])))
            for key, col in [("matmul_big_ms", "matmul_big"), ("matmul_other_ms", "matmul_other"), ("bmm_ms", "bmm"),
                             ("vector_other_ms", "vector_other"), ("flash_attn_ms", "flash_attention")]:
                rec[key] += cat_sums.get(col, 0.0) * 1e3
            rec["alltoall_ms"] += row["alltoall_ms"]
            rec["allgather_ms"] += row["allgather_ms"]
            rec["comm_other_ms"] += row["comm_other_ms"]
            rec["idle_ms"] += row["idle_ms"]
            rec["compute_ms"] += row["compute_ms"]
            rec[f"wall_{pname}"] = w * 1e3
            rec[f"idle_{pname}"] = row["idle_ms"]
        rec["wall_sum_phases_ms"] = sum(r["wall_ms"] for r in phase_rows if r["layer_index"] == i)
        layer_records.append(rec)

    layer_df = pd.DataFrame(layer_records)
    phase_df = pd.DataFrame(phase_rows)

    # aggregate phase summary across all layers
    phase_summary = {}
    for pname in phase_defs:
        g = phase_df[phase_df.phase == pname]
        ops = phase_op_pairs[pname]
        op_tot: dict[str, float] = {}
        for nm, d in ops:
            op_tot[nm] = op_tot.get(nm, 0.0) + d
        top_ops = sorted(op_tot.items(), key=lambda kv: -kv[1])[:15]
        phase_summary[pname] = {
            "calls": int(len(g)),
            "wall_s": float(g["wall_ms"].sum() / 1e3),
            "wall_ms_avg": float(g["wall_ms"].mean()),
            "compute_s": float(g["compute_ms"].sum() / 1e3),
            "matmul_big_s": float(g["matmul_big_ms"].sum() / 1e3),
            "matmul_other_s": float(g["matmul_other_ms"].sum() / 1e3),
            "bmm_s": float(g["bmm_ms"].sum() / 1e3),
            "bsa_s": float(g["bsa_ms"].sum() / 1e3),
            "flash_attn_s": float(g["flash_attn_ms"].sum() / 1e3),
            "vector_other_s": float(g["vector_other_ms"].sum() / 1e3),
            "alltoall_s": float(g["alltoall_ms"].sum() / 1e3),
            "allgather_s": float(g["allgather_ms"].sum() / 1e3),
            "comm_other_s": float(g["comm_other_ms"].sum() / 1e3),
            "idle_s": float(g["idle_ms"].sum() / 1e3),
            "top_ops": [{"name": nm, "sum_s": s} for nm, s in top_ops],
        }
    phase_df.to_csv(OUT_DIR / "phase_summary.csv", index=False)
    # aggregated phase summary csv (mean per layer)
    agg_rows = []
    for pname, info in phase_summary.items():
        agg_rows.append({"phase": pname, **{k: v for k, v in info.items() if k != "top_ops"}})
    pd.DataFrame(agg_rows).to_csv(OUT_DIR / "phase_aggregate.csv", index=False)
    layer_df.to_csv(OUT_DIR / "per_layer_times.csv", index=False)

    # step overhead = step duration - sum of layer spans in that step
    step_summary = []
    for s in win["steps"]:
        k = s["step"]
        g = layer_df[layer_df.step == k]
        lsum = float(g["span_ms"].sum() / 1e3)
        gphase = phase_df[phase_df.step == k]
        step_summary.append(
            {
                "step": k,
                "start": s["start"],
                "end": s["end"],
                "dur_s": s["dur"],
                "layers_span_s": lsum,
                "transition_overhead_s": s["dur"] - lsum,
                "layer_span_avg_ms": float(g["span_ms"].mean()),
                "layer_cycle_median_ms": float(g["cycle_ms"].median()),
                "bsa_s": float(g["bsa_ms"].sum() / 1e3),
                "matmul_big_s": float(g["matmul_big_ms"].sum() / 1e3),
                "vector_other_s": float(g["vector_other_ms"].sum() / 1e3),
                "bmm_s": float(g["bmm_ms"].sum() / 1e3),
                "alltoall_s": float(g["alltoall_ms"].sum() / 1e3),
                "allgather_s": float(g["allgather_ms"].sum() / 1e3),
                "idle_s": float(g["idle_ms"].sum() / 1e3),
            }
        )

    # ---- MatMul shape analysis ----
    mm = ddf[
        ddf["Name"].str.startswith("aclnnMatmul_MatMulV3Common") | ddf["Name"].str.startswith("aclnnAddmm_MatMulV3Common")
    ].copy()
    mm_rows = []
    for shape, g in mm.groupby("Input Shapes"):
        # parse A=(M,K), B=(N,K)
        try:
            parts = shape.strip('"').split(";")
            a_shape = [int(x) for x in parts[0].split(",")]
            b_shape = [int(x) for x in parts[1].split(",")]
            if len(a_shape) == 2 and len(b_shape) == 2:
                M, K = a_shape
                N, K2 = b_shape
                flops = 2.0 * M * K * N if K == K2 else np.nan
            else:
                flops = np.nan
        except Exception:
            flops = np.nan
        dur_s = float(g["dur_s"].sum())
        rec = {
            "shape": shape,
            "label": BIG_MM_SHAPES.get(shape, "other"),
            "count": int(len(g)),
            "sum_s": dur_s,
            "avg_ms": float(g["dur_s"].mean() * 1e3),
            "min_ms": float(g["dur_s"].min() * 1e3),
            "max_ms": float(g["dur_s"].max() * 1e3),
            "flops_per_call": float(flops) if not (isinstance(flops, float) and math.isnan(flops)) else None,
            "total_flops": float(flops * len(g)) if not (isinstance(flops, float) and math.isnan(flops)) else None,
            "tflops": float(flops * len(g) / dur_s / 1e12) if flops and dur_s > 0 else None,
            "cube_util_mean": float(pd.to_numeric(g.get("cube_utilization(%)"), errors="coerce").mean()) if "cube_utilization(%)" in g else None,
            "input_dtypes": str(g["Input Shapes"].iloc[0]) if len(g) else "",
        }
        mm_rows.append(rec)
    mm_df = pd.DataFrame(mm_rows).sort_values("sum_s", ascending=False)
    mm_df.to_csv(OUT_DIR / "matmul_shapes.csv", index=False)

    big5 = [r for r in mm_rows if r["label"] != "other" and r["shape"] in BIG_MM_SHAPES]
    big5_sum_s = sum(r["sum_s"] for r in big5)
    big5_flops = sum(r["total_flops"] or 0.0 for r in big5)
    big5_peak_candidates = [r["tflops"] / (r["cube_util_mean"] / 100.0) for r in big5 if r["tflops"] and r["cube_util_mean"] and r["cube_util_mean"] > 85]
    peak_tflops = float(np.median(big5_peak_candidates)) if big5_peak_candidates else 376.6
    matmul_analysis = {
        "big5_sum_s": big5_sum_s,
        "big5_total_flops": big5_flops,
        "big5_tflops": big5_flops / big5_sum_s / 1e12 if big5_sum_s else None,
        "peak_tflops_est": peak_tflops,
        "peak_candidates_tflops": big5_peak_candidates,
        "big5_theoretical_min_s": big5_flops / (peak_tflops * 1e12),
        "all_matmul_in_dit_s": float(mm["dur_s"].sum()),
        "big5": sorted(big5, key=lambda r: -r["sum_s"]),
        "top_all_shapes": mm_df.head(12).to_dict(orient="records"),
    }

    # ---- BSA analysis ----
    bsa_df = dcs[dcs["cat"] == "bsa"].copy()
    pmu_cols = [
        "aicore_time(us)", "aic_total_cycles", "aic_mac_time(us)", "aic_mac_ratio", "aic_scalar_time(us)",
        "aic_scalar_ratio", "aic_mte1_time(us)", "aic_mte1_ratio", "aic_mte2_time(us)", "aic_mte2_ratio",
        "aic_mte3_ratio", "aic_fixpipe_time(us)", "aic_fixpipe_ratio", "aic_icache_miss_rate",
        "aiv_time(us)", "aiv_total_cycles", "aiv_vec_time(us)", "aiv_vec_ratio", "aiv_scalar_time(us)",
        "aiv_scalar_ratio", "aiv_mte2_time(us)", "aiv_mte2_ratio", "aiv_mte3_time(us)", "aiv_mte3_ratio",
        "cube_utilization(%)",
    ]
    bsa_pmu = {}
    for c in pmu_cols:
        if c in bsa_df.columns:
            s = pd.to_numeric(bsa_df[c], errors="coerce")
            bsa_pmu[c] = {
                "mean": float(s.mean()),
                "min": float(s.min()),
                "max": float(s.max()),
                "sum": float(s.sum()),
            }
    active_pairs = ROUTING["prefix_blocks"] * ROUTING["logical_blocks"] + (
        ROUTING["logical_blocks"] - ROUTING["prefix_blocks"]
    ) * (ROUTING["prefix_blocks"] + ROUTING["video_topk_by_region"][0])
    blocksz = ROUTING["block_size"]
    flops_per_call = 4.0 * ROUTING["heads"] * ROUTING["head_dim"] * active_pairs * blocksz * blocksz
    bsa_total_flops = flops_per_call * len(bsa_df)
    bsa_time_s = float(bsa_df["dur_s"].sum())
    bsa_analysis = {
        "routing": ROUTING,
        "active_block_pairs_per_call": int(active_pairs),
        "total_block_pairs_dense": int(ROUTING["logical_blocks"] ** 2),
        "active_density": active_pairs / (ROUTING["logical_blocks"] ** 2),
        "flops_per_call": flops_per_call,
        "flops_per_call_tflop": flops_per_call / 1e12,
        "total_flops": bsa_total_flops,
        "total_flops_pflop": bsa_total_flops / 1e15,
        "count": int(len(bsa_df)),
        "time_sum_s": bsa_time_s,
        "avg_ms": float(bsa_df["dur_s"].mean() * 1e3),
        "min_ms": float(bsa_df["dur_s"].min() * 1e3),
        "p50_ms": float(bsa_df["dur_s"].median() * 1e3),
        "p90_ms": float(bsa_df["dur_s"].quantile(0.9) * 1e3),
        "max_ms": float(bsa_df["dur_s"].max() * 1e3),
        "effective_tflops": bsa_total_flops / bsa_time_s / 1e12,
        "peak_tflops": peak_tflops,
        "effective_pct_peak": bsa_total_flops / bsa_time_s / (peak_tflops * 1e12) * 100,
        "theoretical_min_s": bsa_total_flops / (peak_tflops * 1e12),
        "theoretical_min_at_pmu_mac_efficiency_s": bsa_total_flops / (
            peak_tflops * 1e12 * (bsa_pmu.get("aic_mac_ratio", {}).get("mean", 0.65))
        ) if bsa_pmu.get("aic_mac_ratio", {}).get("mean", 0.0) > 0 else None,
        "pmu": bsa_pmu,
        "input_shapes": str(bsa_df["Input Shapes"].iloc[0]) if len(bsa_df) else "",
        "output_shapes": str(bsa_df["Output Shapes"].iloc[0]) if len(bsa_df) else "",
    }

    # ---- DiT op breakdown ----
    op_rows = []
    for (name, cat), g in dcs.groupby(["Name", "cat"]):
        op_rows.append(
            {
                "name": name,
                "category": cat,
                "count": int(len(g)),
                "sum_s": float(g["dur_s"].sum()),
                "avg_ms": float(g["dur_s"].mean() * 1e3),
                "min_ms": float(g["dur_s"].min() * 1e3),
                "max_ms": float(g["dur_s"].max() * 1e3),
                "per_layer_calls": float(len(g) / 200.0),
                "per_layer_ms": float(g["dur_s"].sum() * 1e3 / 200.0),
            }
        )
    op_df = pd.DataFrame(op_rows).sort_values("sum_s", ascending=False)
    op_df.to_csv(OUT_DIR / "dit_op_breakdown.csv", index=False)

    # ---- step_trace and op_statistic from CSV ----
    st_path = out / "step_trace_time.csv"
    step_trace = {}
    if st_path.exists():
        stdf = pd.read_csv(st_path)
        if len(stdf):
            for k, v in stdf.iloc[0].items():
                try:
                    step_trace[k] = float(v)
                except Exception:
                    pass
    opstat_path = out / "op_statistic.csv"
    opstat = pd.read_csv(opstat_path).to_dict(orient="records") if opstat_path.exists() else []

    # ---- host side analysis from sqlite ----
    host_analysis = analyze_host(out)

    # ---- combine categories whole DiT ----
    cat_sum = dcs.groupby("cat")["dur_s"].sum().to_dict()
    categories = {k: float(v) for k, v in cat_sum.items()}
    categories["comm_alltoall"] = comm_summary["alltoall"].get("sum_s", 0.0)
    categories["comm_allgather"] = comm_summary["allgather"].get("sum_s", 0.0)
    categories["comm_hccl_launch"] = float(hccl_launch["dur_s"].sum()) if len(hccl_launch) else 0.0

    # sums across phases / layers
    layer_total = {
        "span_sum_s": float(layer_df["span_ms"].sum() / 1e3),
        "span_avg_ms": float(layer_df["span_ms"].mean()),
        "span_min_ms": float(layer_df["span_ms"].min()),
        "span_max_ms": float(layer_df["span_ms"].max()),
        "cycle_median_ms": float(layer_df["cycle_ms"].median()),
        "cycle_p10_ms": float(layer_df["cycle_ms"].quantile(0.1)),
        "cycle_p90_ms": float(layer_df["cycle_ms"].quantile(0.9)),
        "matmul_big_sum_s": float(layer_df["matmul_big_ms"].sum() / 1e3),
        "matmul_other_sum_s": float(layer_df["matmul_other_ms"].sum() / 1e3),
        "bsa_sum_s": float(layer_df["bsa_ms"].sum() / 1e3),
        "bmm_sum_s": float(layer_df["bmm_ms"].sum() / 1e3),
        "vector_other_sum_s": float(layer_df["vector_other_ms"].sum() / 1e3),
        "alltoall_sum_s": float(layer_df["alltoall_ms"].sum() / 1e3),
        "allgather_sum_s": float(layer_df["allgather_ms"].sum() / 1e3),
        "comm_other_sum_s": float(layer_df["comm_other_ms"].sum() / 1e3),
        "idle_sum_s": float(layer_df["idle_ms"].sum() / 1e3),
    }

    results = {
        "meta": {
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "script": "analyze_v1_8card.py",
            "trace_root": str(ROOT),
            "rank0_output_dir": str(out),
            "notes": [
                "Times are relative seconds from first recorded device kernel.",
                "DiT window auto-detected from DiT input prep kernel to last forward kernel before VAE decode.",
                "BSA sparse FLOPs use block-level active pairs from the logged routing: 28*1810 + 1782*207 = 419554 blocks of 64x64, 7 heads (SP=8), head_dim 128, counting both QK^T and PV (4*H*D per QK pair).",
            ],
        },
        "headers": {
            "baseline": parse_header(ROOT / "headers" / "v1_t2va_f360_baseline.hdr"),
            "profiled": parse_header(ROOT / "headers" / "v1_t2va_f360_8card_profiled.hdr"),
            "runs_8card_baseline": [parse_header(ROOT / "headers" / f"v1_t2va_f360_8card_run{i}.hdr") for i in (1,2,3)],
        },
        "window": win,
        "steps": step_summary,
        "layer_total": layer_total,
        "categories_dit_s": categories,
        "compute_busy_s": comp_busy,
        "bubbles": bubbles,
        "communication": comm_summary,
        "matmul": matmul_analysis,
        "bsa": bsa_analysis,
        "phase_summary": phase_summary,
        "rank_summaries": rank_summaries,
        "step_trace_time_rank0": step_trace,
        "op_statistic_rank0": opstat[:60],
        "host": host_analysis,
        "top_dit_ops": op_df.head(35).to_dict(orient="records"),
        "layer_anchors": {
            "prenorm_starts": [float(x) for x in prenorm["rel"].values],
            "bsa_first_last": [
                float(bsa_df["rel"].min()),
                float(bsa_df["end"].max()),
            ],
        },
    }
    return results, layer_df, phase_df, op_df, bubble_df, mm_df


def analyze_host(out: pathlib.Path) -> dict:
    db = out / "ascend_pytorch_profiler_0.db"
    res: dict[str, Any] = {"db": str(db)}
    if not db.exists():
        return {"error": "db missing"}
    df = load_kernels(out, cols=["Name", "Accelerator Core", "Stream ID", "Start Time(us)", "Duration(us)", "Input Shapes"])
    t0_ns = int(round(df.attrs["t0_us"] * 1000.0))
    cs = df[df["Stream ID"] == 61].sort_values("rel")
    win = detect_dit_window(cs, df)
    lo = t0_ns + int(round(win["dit_start"] * 1e9))
    hi = t0_ns + int(round(win["dit_end"] * 1e9))
    con = sqlite3.connect("file:" + str(db) + "?mode=ro", uri=True)
    cur = con.cursor()

    def query(q, params):
        return cur.execute(q, params).fetchall()

    # PYTORCH_API top by total duration
    q = """select sum(cast(p.endNs as integer)-cast(p.startNs as integer))/1e6 tot, count(*) n,
                  s.value name, max(cast(p.endNs as integer)-cast(p.startNs as integer))/1e6 mx
           from PYTORCH_API p left join STRING_IDS s on p.name=s.id
           where cast(p.startNs as integer)>=? and cast(p.endNs as integer)<=?
           group by p.name order by tot desc limit 35"""
    top = [
        {"name": r[2], "total_ms": float(r[0]), "count": int(r[1]), "max_ms": float(r[3])}
        for r in query(q, (lo, hi))
    ]
    # blocking ops
    q2 = """select sum(cast(p.endNs as integer)-cast(p.startNs as integer))/1e6 tot, count(*) n, s.value name,
                   max(cast(p.endNs as integer)-cast(p.startNs as integer))/1e6 mx,
                   sum(case when (cast(p.endNs as integer)-cast(p.startNs as integer))>1e6 then 1 else 0 end) gt1ms
            from PYTORCH_API p left join STRING_IDS s on p.name=s.id
            where cast(p.startNs as integer)>=? and cast(p.endNs as integer)<=?
            and s.value in ('aten::item','aten::_local_scalar_dense','aten::is_nonzero','aten::index_put_',
                            'aten::_index_put_impl_','aten::nonzero','aten::index_select','aten::copy_',
                            'SeqAllToAll4D','c10d::alltoall_base_','c10d::_allgather_base_','c10d::allreduce_')
            group by p.name order by tot desc"""
    blocking = [
        {"name": r[2], "total_ms": float(r[0]), "count": int(r[1]), "max_ms": float(r[3]), "gt1ms_count": int(r[4])}
        for r in query(q2, (lo, hi))
    ]
    # CANN_API top
    q5 = """select sum(cast(p.endNs as integer)-cast(p.startNs as integer))/1e6 tot, count(*) n,
                   s.value name, max(cast(p.endNs as integer)-cast(p.startNs as integer))/1e6 mx
            from CANN_API p left join STRING_IDS s on p.name=s.id
            where cast(p.startNs as integer)>=? and cast(p.endNs as integer)<=?
            group by p.name order by tot desc limit 25"""
    cann = [
        {"name": r[2], "total_ms": float(r[0]), "count": int(r[1]), "max_ms": float(r[3])}
        for r in query(q5, (lo, hi))
    ]
    # count sync calls per step relative times distribution
    q6 = """select (cast(p.startNs as integer)-?)/1e9 rel, (cast(p.endNs as integer)-cast(p.startNs as integer))/1e6 ms, s.value
            from PYTORCH_API p left join STRING_IDS s on p.name=s.id
            where cast(p.startNs as integer)>=? and cast(p.endNs as integer)<=?
            and s.value in ('aten::is_nonzero','aten::index_put_')
            order by cast(p.startNs as integer)"""
    blk_events = query(q6, (t0_ns, lo, hi))
    # count events per layer bin
    per_step_counts = {}
    for k in range(4):
        s0, s1 = win["steps"][k]["start"], win["steps"][k]["end"]
        c_iso = sum(1 for rel, ms, nm in blk_events if nm == "aten::is_nonzero" and s0 <= rel < s1)
        c_ip = sum(1 for rel, ms, nm in blk_events if nm == "aten::index_put_" and s0 <= rel < s1)
        per_step_counts[f"step{k}"] = {"is_nonzero": c_iso, "index_put_": c_ip}
    con.close()
    res.update(
        {
            "window_ns": [lo, hi],
            "pytorch_api_top": top,
            "blocking_ops": blocking,
            "cann_api_top": cann,
            "blocking_counts_per_step": per_step_counts,
            "sync_note": "PYTORCH_API durations include nested child calls; aclrtSynchronizeStreamWithTimeout is the direct blocking primitive.",
        }
    )
    return res


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    results, layer_df, phase_df, op_df, bubble_df, mm_df = analyze_rank0()
    jdump(results, OUT_DIR / "analysis_results.json")
    print(f"[done] wrote analysis_results.json etc in {time.time()-t0:.1f}s", flush=True)
    # concise console summary
    b = results["bsa"]
    print("DiT window", results["window"]["dit_start"], results["window"]["dit_end"], results["window"]["dit_span"])
    print("Compute busy", results["compute_busy_s"], "bubbles", results["bubbles"]["bubble_total_s"])
    print("Categories", results["categories_dit_s"])
    print("MatMul big5", results["matmul"]["big5_sum_s"], "min", results["matmul"]["big5_theoretical_min_s"], "peak", results["matmul"]["peak_tflops_est"])
    print("BSA time", b["time_sum_s"], "flops/call", b["flops_per_call_tflop"], "TFLOP min", b["theoretical_min_s"], "eff TFLOPS", b["effective_tflops"])
    print("Phase summary:")
    for k, v in results["phase_summary"].items():
        print(f"  {k:32s} wall={v['wall_s']:.3f}s compute={v['compute_s']:.3f}s bsa={v['bsa_s']:.3f}s mm={v['matmul_big_s']:.3f}s vec={v['vector_other_s']:.3f}s bmm={v['bmm_s']:.3f}s attn={v['alltoall_s']:.3f}s ag={v['allgather_s']:.3f}s idle={v['idle_s']:.3f}s")


if __name__ == "__main__":
    main()
