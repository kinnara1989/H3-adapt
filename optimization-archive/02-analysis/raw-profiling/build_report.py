#!/usr/bin/env python3
"""Build the single-file offline HTML profiling report from analysis_results.json.
No external CSS/JS/fonts/images: every chart is inline SVG generated here."""
from __future__ import annotations
import html, json, pathlib
from datetime import datetime
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / "profiling_report.html"
DATA = json.loads((HERE / "analysis_results.json").read_text())
A8 = json.loads((HERE / "8card" / "analysis_results.json").read_text())
R8 = A8["headers"]["runs_8card_baseline"]
def _med(vals):
    v = sorted(vals); return v[len(v)//2]
D8 = [r["x-stage-durations"]["MiniMaxH3Pipeline.diffuse"] for r in R8]
TOT8 = [r["x-inference-time-s"] for r in R8]
ENC8 = [r["x-stage-durations"]["MiniMaxH3Pipeline.encode_prompt"] for r in R8]
VVAE8 = [r["x-stage-durations"]["MiniMaxH3Pipeline.video_vae.decode_latent"] for r in R8]
AVAE8 = [r["x-stage-durations"]["MiniMaxH3Pipeline.audio_vae.decode_latent"] for r in R8]
DEC8 = [r["x-stage-durations"]["MiniMaxH3Pipeline.decode"] for r in R8]
MED8_DIFF = _med(D8); MED8_TOT = _med(TOT8)
AOPT = json.loads((HERE / "8card_optimized" / "analysis_results.json").read_text())
def _parse_hdr(name):
    out = {}
    for line in (ROOT / "headers" / name).read_text(encoding="utf-8", errors="replace").splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            out[k.strip().lower()] = v.strip()
    out["x-inference-time-s"] = float(out["x-inference-time-s"])
    out["x-peak-memory-mb"] = float(out["x-peak-memory-mb"])
    out["content-length"] = float(out["content-length"])
    out["x-stage-durations"] = json.loads(out["x-stage-durations"])
    return out
R2 = [_parse_hdr(f"v1_t2va_f360_8card_overlap_run{i}.hdr") for i in (1, 2, 3)]
R12 = [_parse_hdr(f"v1_t2va_f360_8card_a12_run{i}.hdr") for i in (1, 2, 3)]
ROP = AOPT["headers"]["optimized_8card"]
R4A = [_parse_hdr(f"v1_t2va_f360_4card_a123_run{i}.hdr") for i in (1, 2, 3)]
R4B = [_parse_hdr(f"v1_t2va_f360_4card_a4_run{i}.hdr") for i in (1, 2, 3)]
R4P = [_parse_hdr(f"v1_t2va_f360_4card_a5_pair_run{i}.hdr") for i in (1, 2, 3)]
R4F = [_parse_hdr(f"v1_t2va_f360_4card_a6_run{i}.hdr") for i in (1, 2, 3)]
R4A7 = [_parse_hdr(f"v1_t2va_f360_4card_a7_run{i}.hdr") for i in (1, 2, 3)]
R4A9 = [_parse_hdr(f"v1_t2va_f360_4card_a9_run{i}.hdr") for i in (1, 2, 3)]
R4A10 = [_parse_hdr(f"v1_t2va_f360_4card_a10_run{i}.hdr") for i in (1, 2, 3)]
def _diffs(runs): return [r["x-stage-durations"]["MiniMaxH3Pipeline.diffuse"] for r in runs]
def _tots(runs): return [r["x-inference-time-s"] for r in runs]
D2 = _diffs(R2); TOT2 = _tots(R2); MED2_DIFF = _med(D2); MED2_TOT = _med(TOT2)
D12 = _diffs(R12); TOT12 = _tots(R12); MED12_DIFF = _med(D12); MED12_TOT = _med(TOT12)
DOPT = _diffs(ROP); TOTOPT = _tots(ROP); MEDOPT_DIFF = _med(DOPT); MEDOPT_TOT = _med(TOTOPT)
D4A = _diffs(R4A); TOT4A = _tots(R4A); MED4A_DIFF = _med(D4A); MED4A_TOT = _med(TOT4A)
D4B = _diffs(R4B); TOT4B = _tots(R4B); MED4B_DIFF = _med(D4B); MED4B_TOT = _med(TOT4B)
D4P = _diffs(R4P); TOT4P = _tots(R4P); MED4P_DIFF = _med(D4P); MED4P_TOT = _med(TOT4P)
D4F = _diffs(R4F); TOT4F = _tots(R4F); MED4F_DIFF = _med(D4F); MED4F_TOT = _med(TOT4F)
D4A7 = _diffs(R4A7); TOT4A7 = _tots(R4A7); MED4A7_DIFF = _med(D4A7); MED4A7_TOT = _med(TOT4A7)
D4A9 = _diffs(R4A9); TOT4A9 = _tots(R4A9); MED4A9_DIFF = _med(D4A9); MED4A9_TOT = _med(TOT4A9)
D4A10 = _diffs(R4A10); TOT4A10 = _tots(R4A10); MED4A10_DIFF = _med(D4A10); MED4A10_TOT = _med(TOT4A10)
OPTP = AOPT["headers"]["profiled_optimized_8card"]
OPTP_DIFF = OPTP["x-stage-durations"]["MiniMaxH3Pipeline.diffuse"]
WIN_OPT = AOPT["window"]; COMP_OPT = AOPT["compute"]
COMM_OPT = AOPT["communication"]; CAT_OPT = AOPT["categories_dit_s"]
M_OPT = AOPT["matmul"]; BS_OPT = AOPT["bsa"]; HOST_OPT = AOPT["host"]
WIN8 = A8["window"]; CAT8 = A8["categories_dit_s"]; BUB8 = A8["bubbles"]; CM8 = A8["communication"]
M8 = A8["matmul"]; BS8 = A8["bsa"]; T8 = A8["layer_total"]; H8 = A8["host"]
PHASE_DF = pd.read_csv(HERE / "phase_summary.csv")
PHAG = []
for ph, g in PHASE_DF.groupby("phase", sort=False):
    PHAG.append({"phase": ph, "wall_ms": float(g["wall_ms"].mean()), "compute_ms": float(g["compute_ms"].mean()),
                 "matmul_big_ms": float(g["matmul_big_ms"].mean()), "bsa_ms": float(g["bsa_ms"].mean()),
                 "vector_other_ms": float(g["vector_other_ms"].mean()), "bmm_ms": float(g["bmm_ms"].mean()),
                 "alltoall_ms": float(g["alltoall_ms"].mean()), "allgather_ms": float(g["allgather_ms"].mean()),
                 "idle_ms": float(g["idle_ms"].mean())})
LAYERS = pd.read_csv(HERE / "per_layer_times.csv")
OPBREAK = pd.read_csv(HERE / "dit_op_breakdown.csv")
BUBBLES = pd.read_csv(HERE / "bubbles_top.csv")
MM = pd.read_csv(HERE / "matmul_shapes.csv")
ESC = html.escape

def e(x): return ESC(str(x), quote=True)
def f(x, n=2): return f"{float(x):,.{n}f}"
def svg_open(w, h): return f'<svg viewBox="0 0 {w} {h}" width="100%" height="auto" xmlns="http://www.w3.org/2000/svg" class="chart" role="img">'
def esc_svg(s): return html.escape(str(s), quote=True)

C = {"mm":"#2563eb","bsa":"#7c3aed","vec":"#f59e0b","bmm":"#fbbf24","other":"#94a3b8",
     "a2a":"#ef4444","ag":"#f87171","nocomm":"#fb923c","idle":"#cbd5e1","target":"#059669",
     "range":"#0ea5e9","floor":"#dc2626","slate":"#334155","green":"#16a34a","amber":"#d97706","rose":"#e11d48"}

def svg_scenarios():
    rows = [
        ("基线 · 实测 diffuse (header)", 32.436, 32.436, C["slate"], "32.436 s"),
        ("目标 · DiT −50%", 16.218, 16.218, C["target"], "16.218 s"),
        ("4 卡 · 物理下限 (仅 MatMul+BSA)", 18.900, 18.900, C["floor"], "18.900 s"),
        ("4 卡 · 优化现实 (估算)", 27.8, 29.3, C["amber"], "27.8–29.3 s"),
        ("4 卡 · + 厂商 BSA 优化 (估算)", 21.7, 24.2, C["amber"], "21.7–24.2 s"),
        ("8 卡 SP=8 · 实测 3 次 (E0)", 16.437, 16.654, C["range"], "16.44–16.65 s（中位 16.51）"),
        ("8 卡 SP=8 · +A2 双流实测", min(D2), max(D2), C["green"], f"{min(D2):.2f}–{max(D2):.2f} s（中位 {MED2_DIFF:.3f}）"),
        ("8 卡 SP=8 · +A1+A2 实测", min(D12), max(D12), C["green"], f"{min(D12):.2f}–{max(D12):.2f} s（中位 {MED12_DIFF:.3f}）"),
        ("8 卡 SP=8 · +A1+A2+A3 实测", min(DOPT), max(DOPT), C["green"], f"{min(DOPT):.2f}–{max(DOPT):.2f} s（中位 {MEDOPT_DIFF:.3f}，−50.40% 达标）"),
        ("8 卡 SP=8 · 物理下限", 9.450, 9.450, C["green"], "9.450 s"),
    ]
    W, left, right, top, rh = 980, 300, 60, 44, 38
    H = top + len(rows) * rh + 44
    scale = (W - left - right) / 34.0
    s = [svg_open(W, H)]
    s.append('<text x="0" y="20" class="svgtitle">DiT 阶段耗时：基线 / 目标 / 物理下限 / 实测与估算路线</text>')
    # target vertical line
    tx = left + 16.218 * scale
    s.append(f'<line x1="{tx:.1f}" y1="{top-12}" x2="{tx:.1f}" y2="{top+len(rows)*rh+12}" stroke="{C["target"]}" stroke-width="1.6" stroke-dasharray="6 4"/>')
    s.append(f'<text x="{tx+5:.1f}" y="{top-16}" font-size="11" fill="{C["target"]}" font-weight="700">目标 16.22 s</text>')
    # grid
    for v in (0, 10, 20, 30):
        gx = left + v * scale
        s.append(f'<line x1="{gx:.1f}" y1="{top-8}" x2="{gx:.1f}" y2="{top+len(rows)*rh+12}" stroke="#e2e8f0" stroke-width="1"/>')
        s.append(f'<text x="{gx:.1f}" y="{top+len(rows)*rh+30}" font-size="11" fill="#64748b" text-anchor="middle">{v}s</text>')
    for i, (label, lo, hi, col, txt) in enumerate(rows):
        y = top + i * rh + 8
        s.append(f'<text x="8" y="{y+15}" font-size="12.5" fill="#0f172a">{esc_svg(label)}</text>')
        if abs(hi - lo) < 1e-6:
            x = left + lo * scale
            w = max(2.0, hi * scale - (lo * scale if False else 0))
            w = max(3.0, (hi - lo) * scale)
            s.append(f'<rect x="{left:.1f}" y="{y+2}" width="{w:.1f}" height="18" rx="3" fill="{col}" opacity="0.9"><title>{esc_svg(label)}: {txt}</title></rect>')
            tx2 = left + w + 6
        else:
            x1 = left + lo * scale; x2 = left + hi * scale
            s.append(f'<rect x="{x1:.1f}" y="{y+2}" width="{x2-x1:.1f}" height="18" rx="3" fill="{col}" opacity="0.85"><title>{esc_svg(label)}: {txt}</title></rect>')
            tx2 = x2 + 6
        s.append(f'<text x="{tx2:.1f}" y="{y+16}" font-size="12" font-weight="600" fill="#0f172a">{esc_svg(txt)}</text>')
    s.append('</svg>')
    return "".join(s)

def stacked_bar_svg(items, W=980, H=128, title=None, maxv=None):
    """items: list of (label, value_s, color)."""
    maxv = maxv or sum(v for _, v, _ in items)
    left, right = 10, 10
    bw = W - left - right
    out = [svg_open(W, H)]
    if title: out.append(f'<text x="0" y="18" class="svgtitle">{esc_svg(title)}</text>')
    y0 = 34
    x = left
    for label, v, col in items:
        w = max(0.8, v / maxv * bw) if v > 0 else 0
        out.append(f'<rect x="{x:.2f}" y="{y0}" width="{w:.2f}" height="34" fill="{col}" stroke="#fff" stroke-width="0.8"><title>{esc_svg(label)}: {v:.3f} s ({v/maxv*100:.1f}%)</title></rect>')
        if w > 62:
            out.append(f'<text x="{x+w/2:.2f}" y="{y0+21}" font-size="11" fill="#fff" text-anchor="middle" font-weight="600">{esc_svg(label)} {v:.2f}s</text>')
        x += w
    # legend
    lx, ly = left, y0 + 56
    for label, v, col in items:
        txt = f"{label} {v:.3f}s"
        out.append(f'<rect x="{lx}" y="{ly-10}" width="11" height="11" rx="2" fill="{col}"/>')
        out.append(f'<text x="{lx+15}" y="{ly}" font-size="11" fill="#334155">{esc_svg(txt)}</text>')
        lx += 24 + len(txt) * 6.4
        if lx > W - 150:
            lx = left; ly += 18
    out.append('</svg>')
    return "".join(out)

def svg_phase_bars():
    rows = PHAG
    maxv = max(r["wall_ms"] for r in rows) * 1.08
    W, left, right, top, rh = 980, 230, 100, 46, 32
    H = top + len(rows) * rh + 70
    bw = W - left - right
    s = [svg_open(W, H)]
    s.append('<text x="0" y="18" class="svgtitle">每层阶段拆解（200 层均值，单位 ms/层）</text>')
    keys = [("matmul_big_ms", C["mm"], "MatMul"), ("bsa_ms", C["bsa"], "BSA"), ("vector_other_ms", C["vec"], "Vector/VSA"), ("bmm_ms", C["bmm"], "BMM"), ("alltoall_ms", C["a2a"], "AllToAll"), ("idle_ms", C["idle"], "Idle")]
    for i, r in enumerate(rows):
        y = top + i * rh
        name = r["phase"]
        s.append(f'<text x="4" y="{y+17}" font-size="11.5" fill="#0f172a">{esc_svg(name)}</text>')
        x = left
        for key, col, lab in keys:
            v = float(r[key])
            if v <= 0: continue
            w = v / maxv * bw
            s.append(f'<rect x="{x:.2f}" y="{y+3}" width="{max(w,0.5):.2f}" height="19" fill="{col}"><title>{esc_svg(name)} · {lab}: {v:.2f} ms</title></rect>')
            x += w
        s.append(f'<text x="{x+5:.1f}" y="{y+17}" font-size="11" fill="#334155">{r["wall_ms"]:.1f} ms</text>')
    # legend
    lx, ly = 230, H - 22
    for key, col, lab in keys:
        s.append(f'<rect x="{lx}" y="{ly-10}" width="11" height="11" fill="{col}"/>')
        s.append(f'<text x="{lx+15}" y="{ly}" font-size="11" fill="#334155">{lab}</text>')
        lx += 90
    s.append(f'<text x="{W-230}" y="{H-22}" font-size="10.5" fill="#64748b">注：DLO AllGather 大多与计算重叠，未在此堆叠中重复计入。</text>')
    s.append('</svg>')
    return "".join(s)

def svg_generic_bars(title, rows, unit="", maxv=None, W=980, left=250, rh=30):
    """rows: list (label, value, color, value_text)"""
    maxv = maxv or max(r[1] for r in rows) * 1.15
    H = 42 + len(rows) * rh + 16
    bw = W - left - 120
    s = [svg_open(W, H)]
    s.append(f'<text x="0" y="18" class="svgtitle">{esc_svg(title)}</text>')
    for i, (label, v, col, txt) in enumerate(rows):
        y = 34 + i * rh
        w = max(1.0, v / maxv * bw) if v > 0 else 0
        s.append(f'<text x="4" y="{y+16}" font-size="11.5" fill="#0f172a">{esc_svg(label)}</text>')
        s.append(f'<rect x="{left}" y="{y+3}" width="{w:.2f}" height="18" rx="2" fill="{col}"><title>{esc_svg(label)}: {esc_svg(txt)}</title></rect>')
        s.append(f'<text x="{left+w+6:.1f}" y="{y+16}" font-size="11" fill="#334155">{esc_svg(txt)}</text>')
    s.append('</svg>')
    return "".join(s)

def svg_matmul():
    rows = []
    for r in DATA["matmul"]["big5"]:
        rows.append((r["label"], r["sum_s"], C["mm"], f'{r["sum_s"]:.3f} s · {r["tflops"]:.1f} TF · cube {r["cube_util_mean"]:.1f}%'))
    return svg_generic_bars("DiT Big5 MatMul：200 次调用累计时间", rows, maxv=5.0)

def svg_bsa_pmu():
    pmu = DATA["bsa"]["pmu"]
    entries = [
        ("aic_mac_ratio  Cube MAC 有效占比", pmu["aic_mac_ratio"]["mean"] * 100, C["bsa"]),
        ("aic_scalar_ratio  标量管线占用", pmu["aic_scalar_ratio"]["mean"] * 100, C["amber"]),
        ("aic_mte2_ratio  外部搬运占用", pmu["aic_mte2_ratio"]["mean"] * 100, C["amber"]),
        ("aic_mte1_ratio  片上搬运占用", pmu["aic_mte1_ratio"]["mean"] * 100, C["bmm"]),
        ("aic_fixpipe_ratio  Fixpipe 占用", pmu["aic_fixpipe_ratio"]["mean"] * 100, C["bmm"]),
        ("aiv_vec_ratio  AIV 向量占用", pmu["aiv_vec_ratio"]["mean"] * 100, C["vec"]),
        ("cube_utilization  Cube 利用率", pmu["cube_utilization(%)"]["mean"], C["mm"]),
    ]
    rows = [(lab, v, col, f"{v:.1f}%") for lab, v, col in entries]
    return svg_generic_bars("BSA kernel PMU 均值（200 次调用，单卡）", rows, maxv=100.0, left=300)

def svg_comm_rank():
    ranks = list(DATA["rank_summaries"].keys())
    keys = [("alltoall_sum_s", C["a2a"], "AllToAll"), ("allgather_sum_s", C["ag"], "AllGather"), ("bsa_sum_s", C["bsa"], "BSA"), ("matmul_sum_s", C["mm"], "MatMul")]
    W, left, top, rh = 980, 70, 44, 34
    H = top + len(keys) * rh * 2 + 46
    # two panels: comm (left) and compute (right)? Simpler: 4 separate rank groups with 4 bars each max 15s
    maxv = max(r["matmul_sum_s"] for r in DATA["rank_summaries"].values()) * 1.08
    bw = W - left - 80
    s = [svg_open(W, H)]
    s.append('<text x="0" y="18" class="svgtitle">4 卡逐 rank 汇总（DiT 窗口内，单位 s）</text>')
    # use log-ish? No, matmul 13 vs comm 2-3 still visible enough; draw all on 0-14 scale
    for gi, rk in enumerate(ranks):
        r = DATA["rank_summaries"][rk]
        y = top + gi * (len(keys) * 22 + 18)
        s.append(f'<text x="4" y="{y+15}" font-size="12" font-weight="700" fill="#0f172a">{rk} / device {r["device_id"]}</text>')
        for j, (key, col, lab) in enumerate(keys):
            v = r[key]
            w = max(1.0, v / maxv * bw)
            yy = y + j * 21
            s.append(f'<text x="135" y="{yy+14}" font-size="10.5" fill="#334155">{lab}</text>')
            s.append(f'<rect x="{left+40}" y="{yy+2}" width="{w:.1f}" height="14" rx="2" fill="{col}"><title>{rk} {lab}: {v:.3f}s</title></rect>')
            s.append(f'<text x="{left+40+w+5:.1f}" y="{yy+13}" font-size="10.5" fill="#334155">{v:.2f}s</text>')
    s.append('</svg>')
    return "".join(s)

def svg_top_gaps():
    gaps = DATA["bubbles"]["top_gaps"][:14]
    colmap = {"alltoall": C["a2a"], "allgather": C["ag"], "no_comm": C["nocomm"], "other_comm": C["other"]}
    rows = []
    for g in gaps:
        lab = f'{g["dur_ms"]:5.2f} ms · {g["class"]} · step{g["step"]} · t={g["start"]:.3f}s'
        rows.append((lab, g["dur_ms"], colmap.get(g["class"], C["other"]), f'{g["dur_ms"]:.2f} ms'))
    return svg_generic_bars("最大气泡/Gap（compute stream 空闲区间）", rows, maxv=45.0, left=330, rh=24)

def svg_lower_bound():
    W, H = 980, 230
    left, top, rh = 260, 44, 38
    maxv = 34.0; bw = W - left - 100
    def X(v): return left + v / maxv * bw
    s = [svg_open(W, H)]
    s.append('<text x="0" y="18" class="svgtitle">硬 FLOP 下限推导：仅 MatMul + BSA（忽略向量、通信、气泡）</text>')
    tx = X(16.218)
    s.append(f'<line x1="{tx:.1f}" y1="{top-10}" x2="{tx:.1f}" y2="{H-34}" stroke="{C["target"]}" stroke-width="1.6" stroke-dasharray="6 4"/>')
    s.append(f'<text x="{tx+5:.1f}" y="{top-15}" font-size="11" fill="{C["target"]}" font-weight="700">目标 16.218 s</text>')
    rows = [
        ("4 卡 SP=4（当前）", 12.352, 6.548, "18.900 s"),
        ("8 卡 SP=8（推荐）", 6.176, 3.274, "9.450 s"),
        ("4 卡目标线", 16.218, 0.0, "16.218 s"),
    ]
    for i, (lab, mm, bsa, txt) in enumerate(rows):
        y = top + i * 54
        s.append(f'<text x="4" y="{y+18}" font-size="12" fill="#0f172a">{esc_svg(lab)}</text>')
        if i == 2:
            s.append(f'<rect x="{left}" y="{y+4}" width="{mm/maxv*bw:.1f}" height="22" fill="none" stroke="{C["target"]}" stroke-width="1.5" stroke-dasharray="4 3"/>')
        else:
            w1 = mm / maxv * bw; w2 = bsa / maxv * bw
            s.append(f'<rect x="{left}" y="{y+4}" width="{w1:.1f}" height="22" fill="{C["mm"]}"><title>MatMul 下限 {mm:.3f}s</title></rect>')
            s.append(f'<rect x="{left+w1:.1f}" y="{y+4}" width="{w2:.1f}" height="22" fill="{C["bsa"]}"><title>BSA 下限 {bsa:.3f}s</title></rect>')
            s.append(f'<text x="{left+8}" y="{y+19}" font-size="10.5" fill="#fff">MatMul {mm:.3f}s</text>')
            s.append(f'<text x="{left+w1+8:.1f}" y="{y+19}" font-size="10.5" fill="#fff">BSA {bsa:.3f}s</text>')
        s.append(f'<text x="{left+mm/maxv*bw + (0 if i==2 else bsa/maxv*bw) + 6:.1f}" y="{y+19}" font-size="11.5" font-weight="700" fill="#0f172a">{txt}</text>')
    # note
    s.append(f'<text x="4" y="{H-12}" font-size="11" fill="#475569">4 卡不可行：18.900 s &gt; 16.218 s（超出 2.682 s）；即便所有向量/通信/气泡归零也无法达标。</text>')
    s.append('</svg>')
    return "".join(s)

# --------------------------------------------------------------------------- #
# Data shortcuts
# --------------------------------------------------------------------------- #
B0 = DATA["headers"]["baseline"]; BP = DATA["headers"]["profiled"]
S0 = B0["x-stage-durations"]; SP = BP["x-stage-durations"]
WIN = DATA["window"]; BSA = DATA["bsa"]; MMA = DATA["matmul"]; HOST = DATA["host"]
COMM = DATA["communication"]; BUB = DATA["bubbles"]; LT = DATA["layer_total"]
STEPS = DATA["steps"]; RS = DATA["rank_summaries"]
CAT = DATA["categories_dit_s"]
TARGET = S0["MiniMaxH3Pipeline.diffuse"] / 2.0
FLOOR4 = MMA["big5_theoretical_min_s"] + BSA["theoretical_min_s"]
FLOOR8 = FLOOR4 / 2.0

CSS = r"""
:root{--bg:#f6f8fb;--card:#fff;--ink:#0f172a;--muted:#5b6b81;--line:#e2e8f0;--blue:#2563eb;--violet:#7c3aed;--green:#059669;--red:#dc2626;--amber:#d97706;}
*{box-sizing:border-box} html{scroll-behavior:smooth}
body{margin:0;background:var(--bg);color:var(--ink);font-family:"Inter","Noto Sans SC","PingFang SC","Microsoft YaHei",system-ui,-apple-system,Segoe UI,Roboto,sans-serif;line-height:1.62;font-size:14.5px}
.wrap{max-width:1220px;margin:0 auto;padding:0 22px 70px}
header.hero{background:linear-gradient(135deg,#0f172a 0%,#1e3a8a 58%,#6d28d9 100%);color:#fff;padding:38px 0 30px;margin-bottom:22px}
header.hero .wrap{padding-bottom:0}
.hero h1{margin:0 0 8px;font-size:31px;line-height:1.25;letter-spacing:.2px}
.hero .sub{color:#dbeafe;font-size:15px;max-width:1000px}
.hero .meta{margin-top:16px;color:#c7d2fe;font-size:12.5px;display:flex;flex-wrap:wrap;gap:8px 18px}
.hero .meta span{background:rgba(255,255,255,.13);border:1px solid rgba(255,255,255,.2);padding:3px 10px;border-radius:999px}
nav.toc{position:sticky;top:0;z-index:20;background:rgba(255,255,255,.95);backdrop-filter:blur(8px);border-bottom:1px solid var(--line);margin-bottom:22px}
nav.toc .wrap{padding:8px 22px;display:flex;flex-wrap:wrap;gap:6px 14px;font-size:12.5px}
nav.toc a{color:#334155;text-decoration:none;padding:4px 2px;border-bottom:2px solid transparent}
nav.toc a:hover{color:var(--blue);border-bottom-color:var(--blue)}
section{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:24px 26px;margin:0 0 22px;box-shadow:0 1px 2px rgba(15,23,42,.04)}
h2{font-size:22px;margin:0 0 14px;letter-spacing:.1px}
h3{font-size:16.5px;margin:22px 0 9px;color:#1e293b}
h4{font-size:14px;margin:15px 0 6px;color:#334155}
p{margin:8px 0} ul,ol{margin:6px 0 10px;padding-left:22px} li{margin:4px 0}
code{background:#f1f5f9;border:1px solid #e2e8f0;border-radius:5px;padding:1px 5px;font-family:"JetBrains Mono","SFMono-Regular",Consolas,monospace;font-size:12.3px}
pre{background:#0f172a;color:#e2e8f0;border-radius:10px;padding:12px 14px;overflow:auto;font-size:12px;line-height:1.55}
table{border-collapse:collapse;width:100%;margin:10px 0 14px;font-size:12.8px}
th,td{border:1px solid var(--line);padding:6px 8px;text-align:left;vertical-align:top}
th{background:#f1f5f9;font-weight:650;color:#1e293b;white-space:nowrap}
tbody tr:nth-child(even){background:#fafcff}
td.num,th.num{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:12px;margin:14px 0}
.kpi{border:1px solid var(--line);border-radius:12px;padding:14px 15px;background:linear-gradient(180deg,#fff,#f8fafc)}
.kpi .v{font-size:24px;font-weight:750;letter-spacing:-.4px}
.kpi .l{font-size:12px;color:var(--muted);margin-top:2px}
.kpi .d{font-size:11.5px;color:#64748b;margin-top:4px}
.callout{border-radius:12px;padding:14px 17px;margin:12px 0;border:1px solid}
.callout.red{background:#fff1f2;border-color:#fecdd3;color:#7f1d1d}
.callout.green{background:#ecfdf5;border-color:#a7f3d0;color:#064e3b}
.callout.blue{background:#eff6ff;border-color:#bfdbfe;color:#1e3a8a}
.callout.amber{background:#fffbeb;border-color:#fde68a;color:#78350f}
.callout b{font-weight:750}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:16px}
.grid3{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}
.badge{display:inline-block;border-radius:999px;padding:1px 8px;font-size:11px;font-weight:650;white-space:nowrap}
.b-p0{background:#fee2e2;color:#991b1b}.b-p1{background:#ffedd5;color:#9a3412}.b-p2{background:#e0f2fe;color:#075985}
.b-ok{background:#dcfce7;color:#166534}.b-warn{background:#fef3c7;color:#92400e}.b-no{background:#fee2e2;color:#991b1b}
.chart{display:block;width:100%;height:auto;margin:8px 0 4px}
.svgtitle{font-size:14px;font-weight:700;fill:#0f172a}
.chart text{font-family:"Inter","Noto Sans SC",system-ui,sans-serif}
.note{font-size:12.2px;color:var(--muted)}
.small{font-size:12px}
.two-col{columns:2;column-gap:28px}
.tag{font-family:"JetBrains Mono",Consolas,monospace;font-size:11px;background:#f1f5f9;border:1px solid #e2e8f0;border-radius:4px;padding:0 4px}
details{border:1px solid var(--line);border-radius:10px;padding:8px 12px;margin:10px 0;background:#fbfdff}
summary{cursor:pointer;font-weight:650;color:#1e293b}
hr{border:none;border-top:1px solid var(--line);margin:20px 0}
footer{color:#64748b;font-size:12px;text-align:center;padding:18px 0}
@media(max-width:850px){.grid2,.grid3{grid-template-columns:1fr}.hero h1{font-size:24px}section{padding:18px 15px}}
@media print{nav.toc{display:none}body{background:#fff}section{break-inside:avoid;box-shadow:none}}
"""

def badge(text, cls):
    return f'<span class="badge {cls}">{e(text)}</span>'

def table(headers, rows, numeric_cols=None, raw=False):
    numeric_cols = set(numeric_cols or [])
    h = "".join(f'<th class="num">{e(x)}</th>' if i in numeric_cols else f'<th>{e(x)}</th>' for i, x in enumerate(headers))
    body = []
    for r in rows:
        cells = []
        for i, x in enumerate(r):
            cls = ' class="num"' if i in numeric_cols else ''
            cells.append(f'<td{cls}>{x if raw else e(x)}</td>')
        body.append("<tr>" + "".join(cells) + "</tr>")
    return f'<table><thead><tr>{h}</tr></thead><tbody>{"".join(body)}</tbody></table>'

H = []
H.append('<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">')
H.append('<title>FAST-H3 V1 4STEP 15s 768P T2VA · Ascend950DT Profiling 与 DiT -50% 优化方向分析</title>')
H.append(f'<style>{CSS}</style></head><body>')
H.append(f'''<header class="hero"><div class="wrap">
<h1>FAST-H3 V1 4STEP 15s 768P T2VA · NPU Profiling 与 DiT −50% 优化方向分析</h1>
<div class="sub">Ascend950DT（A5）· v0.34.0 · 4 卡 Ulysses SP=4（device 4–7）· VSA 稀疏率 0.9 · tile=64 · BF16 · 4 步（约束：不减步 / 不改稀疏率 / 不量化 / <b>2026-12-17 新增：仅允许使用后 4 卡 device 4–7</b>；BSA 允许改写，A5 pair-split 仅组合调用官方 BSA V3 + Triton elementwise 合并）</div>
<div class="meta"><span>4 卡基线：47.018 s header · DiT 32.436 s</span><span>目标 −50%：≤ {TARGET:.3f} s</span><span>4 卡硬下限：{FLOOR4:.3f} s（不可达）</span><span><b>仅后 4 卡实测 +A1+A2+A3-fill+A4-topk：DiT 中位 {MED4B_DIFF:.3f} s（−{(1-MED4B_DIFF/S0["MiniMaxH3Pipeline.diffuse"])*100:.2f}%）</b></span><span><b>+A5 BSA pair-split：DiT 中位 {MED4P_DIFF:.3f} s（−{(1-MED4P_DIFF/S0["MiniMaxH3Pipeline.diffuse"])*100:.2f}%）</b></span><span><b>+A6 融合 layout：DiT 中位 {MED4F_DIFF:.3f} s（−{(1-MED4F_DIFF/S0["MiniMaxH3Pipeline.diffuse"])*100:.2f}%）</b></span><span><b>+A10 融合 VSA 路由/门控：DiT 中位 {MED4A10_DIFF:.3f} s（−{(1-MED4A10_DIFF/S0["MiniMaxH3Pipeline.diffuse"])*100:.2f}%）</b></span><span>8 卡 SP=8 E0：DiT 中位 {MED8_DIFF:.3f} s（−{(1-MED8_DIFF/S0["MiniMaxH3Pipeline.diffuse"])*100:.2f}%）</span><span>8 卡 +A1+A2+A3 实测：DiT 中位 {MEDOPT_DIFF:.3f} s（−{(1-MEDOPT_DIFF/S0["MiniMaxH3Pipeline.diffuse"])*100:.2f}%）· <b>不满足“仅后 4 卡”约束，仅作参考</b></span><span>生成：{e(DATA["meta"]["generated_at"])} · 优化实测 {e(AOPT["meta"]["generated_at"])}</span></div>
</div></header>''')
H.append('''<nav class="toc"><div class="wrap">
<a href="#summary">结论摘要</a><a href="#baseline">基线与口径</a><a href="#overview">DiT 总览</a><a href="#phases">阶段拆解</a><a href="#matmul">MatMul</a><a href="#bsa">BSA</a><a href="#comm">通信与气泡</a><a href="#host">Host 同步</a><a href="#directions">优化方向</a><a href="#bound">物理下限</a><a href="#sp8">8 卡方案</a><a href="#optres">优化实测</a><a href="#plan">验证计划</a><a href="#appendix">复现与附录</a>
</div></nav><div class="wrap">''')

# ---------------- Summary ----------------
H.append('<section id="summary"><h2>0. 结论摘要（执行版）</h2>')
H.append(f'''<div class="callout red"><b>2026-12-17 约束更新：只能使用后 4 卡（device 4–7）。</b><br>
该约束使 8 卡 SP=8 方案（含 A1/A2/A3-fill 实测 16.0870 s）<b>不再满足部署条件</b>，只能作为 profiling 与优化机制参考；在仅 4 卡且其余约束（4 步 / sparsity 0.9 / BF16 不量化 / 不安装 BSA 自定义算子 / tile=64）全部保持时，<b>DiT −50%（≤ {TARGET:.3f} s）在物理上不可达</b>：仅 MatMul+BSA 的 FLOP 下限已是 {FLOOR4:.3f} s（超过目标 {FLOOR4-TARGET:.3f} s），理论最大降幅约 {(1-FLOOR4/WIN["dit_span"])*100:.1f}%。<br>
<b>已在仅后 4 卡（device 4–7）上实测 A1+A2+A3-fill+A4-topk：</b>3 次 f360 请求 DiT diffuse = {D4B[0]:.4f} / {D4B[1]:.4f} / {D4B[2]:.4f} s，<b>中位 {MED4B_DIFF:.4f} s（−{(1-MED4B_DIFF/S0["MiniMaxH3Pipeline.diffuse"])*100:.2f}%；A123 中位 {MED4A_DIFF:.4f} s）</b>，输出 md5 与 4 卡基线逐 bit 相同（<code>86e79b00d4f025d16eb655a7a9a6ef1b</code>）。<br>
<b>放开 BSA 改写后新增 A5 BSA pair-split（2026-12-17）：</b>相邻 64-block query 配对，mask 交集用官方 BSA <code>block_shape=[128,64]</code>、差集用 <code>[64,64]</code>，两路 LSE 由 Triton elementwise kernel 合并（无自编译算子）；3 次 f360 请求 DiT diffuse = <b>{D4P[0]:.4f} / {D4P[1]:.4f} / {D4P[2]:.4f} s，中位 {MED4P_DIFF:.4f} s（相对 4 卡基线 −{(1-MED4P_DIFF/S0["MiniMaxH3Pipeline.diffuse"])*100:.2f}%，相对 A4 −{(1-MED4P_DIFF/MED4B_DIFF)*100:.2f}% / −{MED4B_DIFF-MED4P_DIFF:.3f} s）</b>，请求总耗时中位 {MED4P_TOT:.3f} s，峰值显存 {int(R4P[1]["x-peak-memory-mb"]):,} MB，mp4 {int(R4P[1]["content-length"]):,} B，3 次 md5 均 <code>aa65be6f123bdcf4540cda2ff19727c7</code>。输出不再逐 bit 相同，ffmpeg SSIM vs A4 = <b>Y 0.7122 / All 0.7840</b>（与 SP4/SP8 差异 Y 0.7055/All 0.7783 同量级，目视构图/人物/场景一致）。<br>
<b>随后落地 A6 融合 layout（token-block 预排 + 单 pass transpose/pad/pool，2026-12-17）：</b>3 次 f360 请求 DiT diffuse = <b>{D4F[0]:.4f} / {D4F[1]:.4f} / {D4F[2]:.4f} s，中位 {MED4F_DIFF:.4f} s（−{(1-MED4F_DIFF/S0["MiniMaxH3Pipeline.diffuse"])*100:.2f}% vs 基线；相对 A4 −{(1-MED4F_DIFF/MED4B_DIFF)*100:.2f}%；相对 A5 −{(1-MED4F_DIFF/MED4P_DIFF)*100:.2f}% / −{MED4P_DIFF-MED4F_DIFF:.3f} s）</b>，请求总耗时中位 {MED4F_TOT:.3f} s，mp4 {int(R4F[1]["content-length"]):,} B；输出 md5 与 A5 逐 bit 相同（<code>aa65be6f…</code>，SSIM vs A5 = 1.0000）。随后继续落地 **A7 融合 Q/K RMSNorm+RoPE + A8 pair mask split** → **A9 gate AllToAll 与 VSA 路由/BSA 重叠** → **A10 gate residual Mul+Add 融合**：3 次 f360 请求 DiT diffuse = <b>{D4A10[0]:.4f} / {D4A10[1]:.4f} / {D4A10[2]:.4f} s，中位 {MED4A10_DIFF:.4f} s（−{(1-MED4A10_DIFF/S0["MiniMaxH3Pipeline.diffuse"])*100:.2f}% vs 基线；−{S0["MiniMaxH3Pipeline.diffuse"]-MED4A10_DIFF:.3f} s）</b>，请求总耗时中位 {MED4A10_TOT:.3f} s，mp4 {int(R4A10[1]["content-length"]):,} B，输出 md5 与 A7/A9 逐 bit 相同（<code>b1efca75…</code>）；峰值显存 34,256–34,356 MB。仍远高于目标（+{MED4A10_DIFF-TARGET:.3f} s）；4 卡 MatMul+BSA 硬下限 {FLOOR4:.3f} s 不变，若必须 −50% 仍需放宽至少一项约束（增加卡数 / 减步数 / 降低稀疏率 / 量化）。</div>''')
H.append(f'''<div class="callout red"><b>核心结论：在当前 4 卡 SP=4 配置下，DiT 阶段耗时降低 50%（≤ {TARGET:.3f} s）在物理上不可达。</b><br>
仅计入模型必需的 MatMul 与 BSA 稀疏 Attention 的 FLOPs，4 卡理论下限为 <b>{MMA["big5_theoretical_min_s"]:.3f} s + {BSA["theoretical_min_s"]:.3f} s = {FLOOR4:.3f} s</b>，已经高于目标 {TARGET:.3f} s（高出 {FLOOR4-TARGET:.3f} s）；即便把向量、通信与所有气泡全部消除，最多也只能做到约 <b>−{(1-FLOOR4/(WIN["dit_span"]))*100:.1f}%</b>（相对设备窗口 {WIN["dit_span"]:.3f} s）。</div>''')
H.append(f'''<div class="callout amber"><b>8 卡 Ulysses SP=8（56 heads / 8 = 7 heads/卡）+ A1/A2/A3-fill 软件优化：实测 DiT 中位 {MEDOPT_DIFF:.3f} s（−50.40%），但<u>不满足 2026-12-17 新增的“仅后 4 卡（device 4–7）”约束，不可作为当前交付路径</u>，以下仅保留其 profiling 与优化机制证据。</b><br>
E0 实测（仅改并行度/设备，不改代码）：3 次 baseline 请求 DiT diffuse = {D8[0]:.3f} / {D8[1]:.3f} / {D8[2]:.3f} s，中位 {MED8_DIFF:.3f} s（相对 4 卡 {S0["MiniMaxH3Pipeline.diffuse"]:.3f} s 为 −{(1-MED8_DIFF/S0["MiniMaxH3Pipeline.diffuse"])*100:.2f}%，距目标 +{MED8_DIFF-TARGET:.3f} s；设备窗口 {WIN8["dit_span"]:.3f} s，硬 FLOP 下限 {FLOOR8:.3f} s）。<br>
随后依次实现并实测 A2（gate_compress 专用 NPU Stream 与 q/k/v AllToAll 重叠）→ A1（静态 VSA tile64 metadata / 去 host 同步）→ A3-fill（快速 indexed zero-pad）：3 次 f360 请求 DiT diffuse = {DOPT[0]:.3f} / {DOPT[1]:.3f} / {DOPT[2]:.3f} s，<b>中位 {MEDOPT_DIFF:.3f} s（相对 4 卡 −{(1-MEDOPT_DIFF/S0["MiniMaxH3Pipeline.diffuse"])*100:.2f}%，低于目标 {TARGET:.3f} s 共 {TARGET-MEDOPT_DIFF:.3f} s，3/3 次均达标）</b>；profiled 设备窗口 {WIN_OPT["dit_span"]:.3f} s（E0 同口径 {WIN8["dit_span"]:.3f} s，−{WIN8["dit_span"]-WIN_OPT["dit_span"]:.3f} s）。输出 md5 与 E0 逐 bit 相同（<code>a51bd45bc47cb84ce3598081f0d475d3</code>），4 步 / sparsity 0.9 / BF16 不量化 / 无 BSA 自定义算子 / tile=64 约束全部保持不变。详细实现与实测见 10.2/10.3。</div>''')
H.append(f'''<div class="kpis">
<div class="kpi"><div class="v">47.018 s</div><div class="l">基线请求总耗时（header）</div><div class="d">curl 47.039 s · 360 帧 1344×768 24fps · AAC 32kHz</div></div>
<div class="kpi"><div class="v">32.436 s</div><div class="l">DiT diffuse（header stage）</div><div class="d">设备 trace 窗口 {WIN["dit_span"]:.3f} s（{WIN["dit_start"]:.3f}–{WIN["dit_end"]:.3f} s）</div></div>
<div class="kpi"><div class="v">{TARGET:.3f} s</div><div class="l">目标（DiT −50%）</div><div class="d">约束：4 步 / sparsity 0.9 / BF16 不量化</div></div>
<div class="kpi"><div class="v" style="color:var(--red)">{FLOOR4:.3f} s</div><div class="l">4 卡硬 FLOP 下限</div><div class="d">MatMul 12.352 + BSA 6.548 · 超过目标 {FLOOR4-TARGET:.3f} s</div></div>
<div class="kpi"><div class="v" style="color:var(--amber)">{MED4B_DIFF:.3f} s</div><div class="l">仅后 4 卡 +A1+A2+A3-fill+A4-topk 实测 DiT 中位</div><div class="d">−{(1-MED4B_DIFF/S0["MiniMaxH3Pipeline.diffuse"])*100:.2f}%（−{S0["MiniMaxH3Pipeline.diffuse"]-MED4B_DIFF:.3f} s）；3 次 {D4B[0]:.2f}/{D4B[1]:.2f}/{D4B[2]:.2f} s；仍距目标 +{MED4B_DIFF-TARGET:.3f} s；md5 与基线相同</div></div>
<div class="kpi"><div class="v" style="color:var(--green)">{MED4P_DIFF:.3f} s</div><div class="l">仅后 4 卡 +A5 BSA pair-split 实测 DiT 中位</div><div class="d">−{(1-MED4P_DIFF/S0["MiniMaxH3Pipeline.diffuse"])*100:.2f}%（相对 A4 −{MED4B_DIFF-MED4P_DIFF:.3f} s）；3 次 {D4P[0]:.2f}/{D4P[1]:.2f}/{D4P[2]:.2f} s；SSIM vs A4 Y 0.7122</div></div>
<div class="kpi"><div class="v" style="color:var(--green)">{MED4F_DIFF:.3f} s</div><div class="l">仅后 4 卡 +A6 融合 layout 实测 DiT 中位</div><div class="d">−{(1-MED4F_DIFF/S0["MiniMaxH3Pipeline.diffuse"])*100:.2f}%（相对 A5 −{MED4P_DIFF-MED4F_DIFF:.3f} s）；3 次 {D4F[0]:.2f}/{D4F[1]:.2f}/{D4F[2]:.2f} s；md5 与 A5 逐 bit 相同</div></div>
<div class="kpi"><div class="v" style="color:var(--green)">{MED4A10_DIFF:.3f} s</div><div class="l">仅后 4 卡 +A7/A8/A9/A10 实测 DiT 中位（当前最优）</div><div class="d">−{(1-MED4A10_DIFF/S0["MiniMaxH3Pipeline.diffuse"])*100:.2f}%（−{S0["MiniMaxH3Pipeline.diffuse"]-MED4A10_DIFF:.3f} s）；3 次 {D4A10[0]:.2f}/{D4A10[1]:.2f}/{D4A10[2]:.2f} s；仍距目标 +{MED4A10_DIFF-TARGET:.3f} s；md5 与 A7/A9 逐 bit 相同</div></div>
<div class="kpi"><div class="v" style="color:var(--amber)">{MEDOPT_DIFF:.3f} s</div><div class="l">8 卡 SP=8+A1+A2+A3 实测 DiT 中位（不满足仅后 4 卡约束，仅参考）</div><div class="d">−{(1-MEDOPT_DIFF/S0["MiniMaxH3Pipeline.diffuse"])*100:.2f}%，目标余量 {TARGET-MEDOPT_DIFF:.3f} s；3 次 {DOPT[0]:.2f}/{DOPT[1]:.2f}/{DOPT[2]:.2f} s；E0 {MED8_DIFF:.2f} → 优化 {MEDOPT_DIFF:.3f} s</div></div>
<div class="kpi"><div class="v">29.386 s</div><div class="l">DiT 设备计算忙碌总时长</div><div class="d">Big5 MatMul 13.043 + BSA 12.588 + Vector 3.507 + BMM 0.225</div></div>
<div class="kpi"><div class="v">3.129 s</div><div class="l">DiT 气泡（9.6% 窗口）</div><div class="d">AllToAll 2.487 s 100% 暴露 + AG 相关 0.299 + 无通信 0.343</div></div>
<div class="kpi"><div class="v">195.7 TF</div><div class="l">BSA 有效算力（52.0% 峰值）</div><div class="d">12.318 TFLOP/call/card · 62.94 ms/call · 峰值约 376.2 TF</div></div>
<div class="kpi"><div class="v">30.03 s</div><div class="l">host aclrtSynchronizeStream 等待</div><div class="d">1376 次（6.88/层）· item 1748 次 · is_nonzero 400 次 · index_put_ 1232 次</div></div>
</div>''')
H.append(f'''<h3>优化方向速览（按优先级；详细见第 8 节）</h3>
{table(["优先级","方向","机制 / 证据","预计 DiT 收益","约束符合性","验证难度"], [
["P0 ✅", "A1 去 host sync + 静态 VSA layout（已实现）", "2× is_nonzero/层、6.9× sync/层、bool mask index_put_；预计算并 lru_cache full_index/pad_idx/sizes_f、int8 mask、静态 empty_rows；trace: is_nonzero 400→0、item 1747→548、sync 1376→239、index_put_ 6.26 s→0.078 s",
 f"已实测：A1+A2 中位 {MED12_DIFF:.3f} s（距目标仅 +{MED12_DIFF-TARGET:.3f} s）；输出 md5 与 E0 相同", badge("已实现·完全符合","b-ok"), "已实测；输出逐 bit 一致"],
["P0 ✅", "A2 双流：gate_compress ∥ Q/K/V AllToAll（已实现）", "专用 NPU Stream 49 跑 gate GEMM（200 次 0.720 s），主 stream 做 q/k/v AllToAll，ready/done Event 排序；trace AllToAll 与计算重叠 0→0.569 s（41.8%），仍剩 0.792 s 暴露",
 f"已实测：A2 中位 {MED2_DIFF:.3f} s（−{MED8_DIFF-MED2_DIFF:.3f} s vs E0）；叠加 A1/A3 后 {MEDOPT_DIFF:.3f} s", badge("已实现·完全符合","b-ok"), "已实测；FASTH3_OVERLAP_GATE 可回退"],
["P0 ✅", "A3 VSA 调用侧融合/清理（A3-fill 已实现）", "本次先做 4 处 zero-pad：<code>index_fill_</code>→<code>x[:, pad_idx]=0</code>（微基准 0.5202→0.2405 ms）；其余 pooling/mask reuse/post-BSA 融合留作后续",
 "已实测：A1+A2+A3 中位 16.0870 s（−50.40%）；A3-fill 相对 A12 −0.137 s", badge("已实现·完全符合","b-ok"), "已实测；输出逐 bit 一致"],
["P0*", "C1 8 卡 SP=8 + A1/A2/A3（实测 −50.40%，但违反新增“仅后 4 卡”约束）", "56/8=7 heads 精确；每卡 MatMul/BSA FLOPs 减半；硬下限 9.45 s；E0 16.513 s，叠加 A1/A2/A3-fill 后 16.087 s",
 f"8 卡实测中位 {MEDOPT_DIFF:.3f} s（−{(1-MEDOPT_DIFF/S0["MiniMaxH3Pipeline.diffuse"])*100:.2f}%，3/3 次 ≤{TARGET:.3f} s）；<b>但使用 device 0–7，不满足仅后 4 卡（4–7）新约束，当前不可交付</b>", badge("不满足新约束：仅后 4 卡","b-no"), "已实测；仅作 profiling/机制参考"],
["P1", "A4 DLO 预取修复", "AllGather 4432 次 2.014 s，87.5% 已重叠；step 起始 4 个大 gap 33.8–42.2 ms（共 0.155 s）+ 稳态暴露 0.25 s",
 "−0.2 ~ −0.3 s", badge("完全符合","b-ok"), "中：需改 offload backend 调度"],
["P1", "A5 QK norm / RoPE / Cat 融合", "qkv 阶段 vector 0.532 s：RmsNorm/Slice/RoPE/Cat 多次往返；代码已有 fused_qk_norm_rope 路径可评估 NPU 启用",
 "−0.1 ~ −0.2 s", badge("完全符合","b-ok"), "中：数值比对"],
["P2", "A6 MatMul 调优（down_proj/qkv）", "Big5 13.043 s，cube 90.8–99.3%，理论 12.352 s，剩余空间 0.69 s",
 "−0.1 ~ −0.3 s", badge("完全符合","b-ok"), "低：tile/schedule 调参"],
["P2", "A7 gate_compress + qkv GEMM 合并（与 A2 互斥）", "同输入 x，N=7168+21504=28672；可省一次 launch/读 A；但会消灭 A2 可隐藏的 6.13 ms 独立 GEMM",
 "−0.38 ~ −0.45 s（单独；不如 A2，不叠加）", badge("完全符合","b-ok"), "中：离线合并权重 + 等价性"],
["P3", "A8 输出 AllToAll 深度隐藏（token/head 微批流水）", "剩下 exposed AllToAll 主要是输出 2.18 ms/层（0.44 s）；需微批拆分，可能降低 BSA/GEMM 效率",
 "−0.3 ~ −0.45 s", badge("完全符合","b-ok"), "高：调度复杂"],
["P0*", "B1 BSA 厂商 kernel 优化/配置（非自研算子）", "BSA 12.588 s，算法 FLOP 下限 6.548 s；PMU mac_ratio 65.5%、scalar 94%、MTE2 91%；当前有效 195.7 TF（52%）",
 "理论上限 −4.3 ~ −6.0 s；受“不安装 BSA 自定义算子”限制，需官方 mindiesd/上游版本", badge("受约束：需厂商","b-warn"), "高：依赖外部版本；需回归"],
["P0*", "C2 放宽约束（仅当 4 卡为硬约束）", "减少步数 / 降低稀疏率 / 量化 / 算法近似；即使全部叠加 BSA 优化也只是接近/绕过 18.9 s 下限",
 "−50% 可行但违反当前约束", badge("不符合当前约束","b-no"), "—"],
], raw=True)}
<p class="note">* “4 卡优化现实”估算口径：基线 32.515 s −（A2 1.66 s + A3 1.0 s + A1/A4/A5/A6 0.7 s）≈ 29.2 s；激进 A3/A8 再 −1.1 s ≈ 27.8–28.1 s。若 B1 厂商 BSA 降至 8.0–6.6 s（−4.6 ~ −6.0 s），4 卡可到 21.7–24.2 s；但物理下限 18.900 s 永远高于 16.218 s。</p>''')
H.append('</section>')

# ---------------- Baseline ----------------
H.append('<section id="baseline"><h2>1. 基线、约束与测量口径</h2>')
H.append(f'''<div class="grid2"><div>
<h4>请求与输出</h4>
{table(["指标","baseline","profiled（开 profiler）","差异"], [
["x-inference-time-s (header)", f'{B0["x-inference-time-s"]:.3f} s', f'{BP["x-inference-time-s"]:.3f} s', f'+{BP["x-inference-time-s"]-B0["x-inference-time-s"]:.3f} s (+{(BP["x-inference-time-s"]/B0["x-inference-time-s"]-1)*100:.2f}%)'],
["curl time_total / 脚本 wall（requests.log）", "47.039 s / 47.053 s", "47.529 s / 47.543 s", "+0.490 s (+1.04%)"],
["encode_prompt", f'{S0["MiniMaxH3Pipeline.encode_prompt"]:.3f} s', f'{SP["MiniMaxH3Pipeline.encode_prompt"]:.3f} s', "—"],
["diffuse (DiT 阶段)", f'{S0["MiniMaxH3Pipeline.diffuse"]:.3f} s', f'{SP["MiniMaxH3Pipeline.diffuse"]:.3f} s', f'+{SP["MiniMaxH3Pipeline.diffuse"]-S0["MiniMaxH3Pipeline.diffuse"]:.3f} s (+0.78%)'],
["video_vae.decode_latent", f'{S0["MiniMaxH3Pipeline.video_vae.decode_latent"]:.3f} s', f'{SP["MiniMaxH3Pipeline.video_vae.decode_latent"]:.3f} s', "—"],
["audio_vae.decode_latent", f'{S0["MiniMaxH3Pipeline.audio_vae.decode_latent"]:.3f} s', f'{SP["MiniMaxH3Pipeline.audio_vae.decode_latent"]:.3f} s', "—"],
["decode (总)", f'{S0["MiniMaxH3Pipeline.decode"]:.3f} s', f'{SP["MiniMaxH3Pipeline.decode"]:.3f} s', "—"],
["stage_0_gen_ms", f'{S0["stage_0_gen_ms"]:.1f} ms', f'{SP["stage_0_gen_ms"]:.1f} ms', "—"],
["peak memory / mp4 size", f'{int(B0["x-peak-memory-mb"])} MB / {int(B0["content-length"]):,} bytes', f'{int(BP["x-peak-memory-mb"])} MB', "1344×768 · 24 fps · 360 帧 · AAC 32kHz"],
], numeric_cols=[])}
</div><div>
<h4>锁定约束（本次分析不可违反）</h4>
<ul>
<li><b>步数：</b>4 步（FAST-H3 V1 4STEP 调度），不减步。</li>
<li><b>稀疏率：</b>CLI <code>--fastvideo-vsa-sparsity 0.9</code>；路由逻辑块 28 prefix + 1,782 video，video top-k=179，共 1,810 逻辑块（kernel blocks 1,810）；有效 block pairs 419,554/call（密度 12.81%）。</li>
<li><b>精度：</b>BF16，不量化（不引入 FP8/INT8 等）。</li>
<li><b>算子：</b>不安装 BSA 自定义算子；BSA 使用镜像内 mindiesd 3.3.0 kernel（A5 必须 <code>inner_precise=4</code>）。</li>
<li><b>tile：</b>V1/V2 tile_size=64 写死，不开放覆盖；任务 T2VA（<code>--task-type fl2va</code> + <code>extra_params.task=t2va</code>，768P 1344×768，360 帧采样）。</li>
</ul>
<h4>Trace 口径</h4>
<ul class="small">
<li>设备时间相对 trace 首个 kernel（<code>kernel_details.csv</code> Start Time 最小值）；DiT 窗口自动检测为 <b>{WIN["dit_start"]:.4f}–{WIN["dit_end"]:.4f} s</b>（{WIN["dit_span"]:.4f} s）。</li>
<li>4 rank 全部离线解析；本报告主体用 rank0（device 4），rank1–3 用于一致性/不均衡对照。</li>
<li>Profiler 开销对 DiT：+0.252 s（+0.78%），对总请求 +0.488 s（header，+1.04%）/ +0.490 s（curl/wall）；所有优化结论基于 profiled 窗口，必要时以 baseline header 校正。</li>
</ul>
</div></div>''')

# ---------------- Overview ----------------
H.append('</section>')
H.append('<section id="overview"><h2>2. DiT 总览：窗口、步骤、每层与气泡</h2>')
comp = [
 ("MatMul Big5", CAT["matmul_big"], C["mm"]),
 ("BSA", CAT["bsa"], C["bsa"]),
 ("Vector/VSA", CAT["vector_other"], C["vec"]),
 ("BMM", CAT["bmm"], C["bmm"]),
 ("Other", CAT["matmul_other"] + CAT.get("flash_attention", 0), C["other"]),
 ("AllToAll bubble", BUB["by_class"]["alltoall"]["sum_ms"]/1e3, C["a2a"]),
 ("AG-gap", BUB["by_class"]["allgather"]["sum_ms"]/1e3, C["ag"]),
 ("No-comm bubble", BUB["by_class"]["no_comm"]["sum_ms"]/1e3, C["nocomm"]),
]
H.append(stacked_bar_svg(comp, title=f'DiT 窗口 {WIN["dit_span"]:.3f} s 组成：计算内核 {DATA["compute_busy_s"]:.3f} s + 气泡 {BUB["bubble_total_s"]:.3f} s'))
H.append(f'''<p class="note">窗口内 compute stream（Stream 61）共 {DATA["layer_total"]["span_sum_s"]:.3f} s 层区间；{RS["rank0"]["kernel_count"]:,} 个计算 kernel。气泡共 {BUB["gap_count"]:,} 个 gap，合计 {BUB["bubble_total_s"]:.3f} s（{BUB["bubble_pct_of_window"]:.2f}%）：其中 AllToAll 相关 {BUB["by_class"]["alltoall"]["count"]} 个 gap {BUB["by_class"]["alltoall"]["sum_ms"]/1e3:.3f} s（100% 暴露）、AllGather 相关 {BUB["by_class"]["allgather"]["count"]} 个 {BUB["by_class"]["allgather"]["sum_ms"]/1e3:.3f} s、无通信 {BUB["by_class"]["no_comm"]["count"]} 个 {BUB["by_class"]["no_comm"]["sum_ms"]/1e3:.3f} s；&gt;0.5 ms 的 gap {BUB["over_0_5ms_count"]} 个占 {BUB["over_0_5ms_sum_s"]:.3f} s。</p>''')
H.append('<h3>2.1 四个 step 对比（边界取 refiner qkv 起点；含每步输入 prep/transition）</h3>')
rows = []
for s in STEPS:
    rows.append([f'step {s["step"]}', f'{s["start"]:.3f}', f'{s["end"]:.3f}', f'{s["dur_s"]:.3f}', f'{s["layers_span_s"]:.3f}', f'{s["transition_overhead_s"]*1e3:.1f}',
                 f'{s["bsa_s"]:.3f}', f'{s["matmul_big_s"]:.3f}', f'{s["vector_other_s"]:.3f}', f'{s["alltoall_s"]:.3f}', f'{s["allgather_s"]:.3f}', f'{s["idle_s"]:.3f}'])
H.append(table(["step","start s","end s","dur s","layers span s","transition ms","BSA s","Big5 MM s","Vector s","AllToAll s","AG(overlap) s","Idle in layer s"], rows, numeric_cols=range(1,12)))
H.append(f'''<p class="note">每 step 50 层；同 step 内层 span 均值 {STEPS[1]["layer_span_avg_ms"]:.1f}–{STEPS[2]["layer_span_avg_ms"]:.1f} ms，中位层周期 {LT["cycle_median_ms"]:.2f} ms（p10 {LT["cycle_p10_ms"]:.2f} / p90 {LT["cycle_p90_ms"]:.2f}）。step0 较长（+0.22 s vs step1）主要来自首层冷启动 AllToAll 异常（47.3 ms/5 calls）及约 155 ms 的无通信启动 gap。</p>''')
H.append(f'''<h3>2.2 单层耗时结构（200 层均值，单位 ms/层）</h3>
<div class="kpis">
<div class="kpi"><div class="v">160.67 ms</div><div class="l">层 span 均值</div><div class="d">min {LT["span_min_ms"]:.1f}（稳态 150–164）/ max {LT["span_max_ms"]:.1f}（step0 layer0 冷启动）</div></div>
<div class="kpi"><div class="v">62.94 ms</div><div class="l">BSA（39.2%）</div><div class="d">200 次 12.588 s · σ 0.87 ms · min 58.45 / max 64.24</div></div>
<div class="kpi"><div class="v">65.22 ms</div><div class="l">Big5 MatMul（40.6%）</div><div class="d">5×200 次 13.043 s · σ 1.19 ms</div></div>
<div class="kpi"><div class="v">17.46 ms</div><div class="l">Vector/VSA（10.9%）</div><div class="d">3.507 s · σ 0.09 ms</div></div>
<div class="kpi"><div class="v">12.34 ms</div><div class="l">AllToAll 暴露（7.7%）</div><div class="d">5 次/层 · 中位 11.98 ms · p95 13.92 ms</div></div>
<div class="kpi"><div class="v">1.13 ms</div><div class="l">BMM（VSA 路由/压缩）</div><div class="d">400 次 / 200 层 · 0.225 s</div></div>
</div>''')
H.append(svg_phase_bars())
H.append(f'''<p class="note">注：每层 AllGather 原始时长 {LT["allgather_sum_s"]/200*1e3:.2f} ms，但 87.5% 与 QKV MatMul 重叠；表中仅把暴露部分体现在 idle/gap 中。层内 idle 中位数仅 0.65 ms，说明稳态单层几乎无空闲；主要可消除的 wall 时间是 AllToAll 暴露、VSA 向量碎片与 BSA/MatMul 本身。</p>''')

# ---------------- Phases ----------------
H.append('</section>')
H.append('<section id="phases"><h2>3. 层内阶段拆解与关键算子</h2>')
phase_desc = {
 "pre_attn_norm": "上一层 post_gate + 本层 adaLN / pre-attn RMSNorm（indexed scale-shift）",
 "qkv_qk_norm": "QKV MatMul → Q/K RMSNorm + RoPE + Cat；DLO AllGather 在此阶段与 MatMul 大量重叠",
 "gate_proj_alltoall_vsa_prep": "gate_compress MatMul（与 QKV 同输入 x）→ 4 次 AllToAll（q,k,v,gate）→ VSA zero-pad/gather/pool/score/TopK/mask",
 "bsa": "MindIE-SD BlockSparseAttention V3（1,810 blocks，64×64，14 heads/卡，头维 128，inner_precise=4）",
 "post_bsa_compress_out_alltoall": "BSA 后 gather/untile + gate compression（softmax(scores)@v_pool * gate）→ 输出 AllToAll",
 "out_proj": "Attention 输出投影 MatMul [27408,7168]×[5376,7168]",
 "pre_mlp_norm": "MLP 前 adaLN/norm（indexed gate rms norm scale shift）",
 "gate_up_swiglu": "MLP gate_up MatMul（28672 输出）+ SwiGlu 激活",
 "down": "MLP down_proj MatMul [27408,14336]×[5376,14336]",
 "post_gate": "输出 gate 残差/调制（indexed gate kernel）→ 下一层",
}
rows = []
for r in PHAG:
    rows.append([f'<code>{e(r["phase"])}</code>', f'{r["wall_ms"]:.2f}', f'{r["compute_ms"]:.2f}', f'{r["matmul_big_ms"]:.2f}', f'{r["bsa_ms"]:.2f}', f'{r["vector_other_ms"]:.2f}', f'{r["bmm_ms"]:.2f}', f'{r["alltoall_ms"]:.2f}', f'{r["allgather_ms"]:.2f}', f'{r["idle_ms"]:.2f}', e(phase_desc.get(r["phase"], ""))])
H.append(table(["phase","wall ms/层","compute ms","MatMul ms","BSA ms","Vector ms","BMM ms","AllToAll ms","AG(sum) ms","Idle ms","说明"], rows, numeric_cols=range(1,10), raw=True))
H.append('''<h3>3.1 关键发现</h3><ul>
<li><b>VSA 调用侧向量碎片是除 MatMul/BSA 外的最大计算项：</b>VSA 相关 vector ≈ 2.26 s（prep 1.421 s + post compress 0.840 s）+ VSA BMM 0.225 s ≈ <b>2.49 s</b>；单层约 12.4 ms。算子碎片：Transpose 0.587 s（2,010 次，10/层）、TopK 0.308 s（200 次，1.54 ms/层）、Cast 0.258 s（2,014 次）、MaskedFill 0.253 s（800 次）、IndexSelect 0.200 s（820 次）、ReduceSum 0.165 s（608 次）、Slice/RoPE/Cat 等。</li>
<li><b>gate_compress 与 QKV 完全独立：</b>源码 <code>MiniMaxH3Attention.forward</code> 中 <code>qkv_proj(x)</code> 与 <code>to_gate_compress(x)</code> 共享同一输入 x；trace 中 4 次 pre-AllToAll 正好对应 q/k/v/gate 四个 [27408,56,128]→[109599,14,128] 重排（每次 ~2.18 ms）。这给双流重叠（A2）提供了直接机会。</li>
<li><b>TopK 路由与压缩分支：</b><code>_build_h3_region_block_map</code> 对 video 1,782 blocks 做 topk(179)，prefix 28 blocks 全 dense；scores 为 [1,14,1810,1810] fp32。gate compression 分支 <code>softmax(scores) @ v_pool</code> 只依赖 BSA 之前的张量（可在 BSA 前完成/重排），但 BSA kernel 占用 28 AIC + 56 AIV 全部核心（Block Num 28 / Mix 56），并发向量 kernel 能否重叠需实测。</li>
</ul>''')

# ---------------- MatMul ----------------
H.append('</section>')
H.append('<section id="matmul"><h2>4. MatMul 分析（Big5 13.043 s）</h2>')
rows = []
for r in MMA["big5"]:
    rows.append([f'<code>{e(r["label"])}</code>', f'{r["count"]}', f'<code>{e(r["shape"])}</code>', f'{r["sum_s"]:.4f}', f'{r["avg_ms"]:.2f}', f'{r["flops_per_call"]/1e12:.3f}', f'{r["tflops"]:.1f}', f'{r["cube_util_mean"]:.2f}%'])
H.append(table(["层内名称","次数","Input Shapes A;B","总耗时 s","均值 ms/call","FLOP/call TFLOP","实测 TFLOPS/卡","cube_util"], rows, numeric_cols=[1,3,4,5,6,7], raw=True))
H.append(svg_matmul())
H.append(f'''<div class="callout blue"><b>结论：</b>Big5 合计 {MMA["big5_sum_s"]:.4f} s，FLOPs {MMA["big5_total_flops"]/1e15:.3f} PFLOP，平均 {MMA["big5_tflops"]:.1f} TFLOPS/卡（峰值估算 {MMA["peak_tflops_est"]:.1f} TF 的 {MMA["big5_tflops"]/MMA["peak_tflops_est"]*100:.1f}%）；按峰值理论下限 <b>{MMA["big5_theoretical_min_s"]:.3f} s</b>，仅剩 <b>{MMA["big5_sum_s"]-MMA["big5_theoretical_min_s"]:.3f} s</b> 空间。
cube 利用率：out_proj 99.3%、gate_up 99.0%，但 qkv 91.7%、gate_compress 91.8%、down 90.8%——形状 N/K 较小或流水 tail 导致约 8–9% 损失，调优/换 tile 计划可回收约 0.3–0.5 s。</div>''')
H.append('''<p class="note">注：<code>gate_compress</code> 与 <code>qkv_proj</code> 同输入 x，合并为 N=28672 的单 GEMM 可望达到 gate_up（N=28672）的 99.0% cube 水平：耗时 ~22.5–22.7 ms/层 vs 当前 24.54 ms/层，节省 ~1.9–2.4 ms/层 = <b>0.38–0.48 s</b>。但它会消灭 A2 双流可隐藏的独立 gate GEMM（6.13 ms/层 = 1.23 s），两者互斥；优先 A2。</p>''')

# ---------------- BSA ----------------
H.append('</section>')
H.append('<section id="bsa"><h2>5. BSA 稀疏 Attention 分析（12.588 s）</h2>')
H.append(f'''<div class="grid2"><div>
<h4>路由与 FLOPs 推导（单卡）</h4>
<ul class="small">
<li>seq_len = 115,840 = 1,810 logical blocks × 64；prefix segments (537, 1206) → prefix_blocks 28；video_shape (107,24,42) → video_blocks 1,782；video_topk_by_region = (179,)。</li>
<li>prefix 28 query blocks 全 dense（28×1,810）；video 1,782 query blocks 各看 28 prefix + 179 video = 207 keys。</li>
<li>有效 block pairs/call = 28×1,810 + 1,782×207 = <b>419,554</b>（相对 dense 1,810²=3,276,100，密度 12.81%）。</li>
<li>FLOPs/call/卡 = 4 × H(14) × D(128) × pairs × 64²（QK^T + PV 各 2·H·D 每 pair）= <b>12.318 TFLOP</b>；200 calls = 2.4636 PFLOP/卡。</li>
<li>按峰值 {BSA["peak_tflops"]:.2f} TF/卡：理论下限 <b>{BSA["theoretical_min_s"]:.3f} s</b>；实测有效算力 195.7 TF（52.0% 峰值）。</li>
<li>FSDP/BSA 输入：<code>{e(BSA["input_shapes"])}</code>；输出：<code>{e(BSA["output_shapes"])}</code>；Block Num 28 / Mix 56 / MIX_AIC，inner_precise=4。</li>
</ul>
</div><div>
<h4>BSA PMU 均值（200 calls）</h4>
{table(["指标","均值","解读"], [
["耗时", f'{BSA["avg_ms"]:.2f} ms (min {BSA["min_ms"]:.2f} / p90 {BSA["p90_ms"]:.2f} / max {BSA["max_ms"]:.2f})', "极稳定，无异常长尾"],
["aicore_time", f'{BSA["pmu"]["aicore_time(us)"]["mean"]/1e3:.2f} ms', "≈ 总耗时"],
["aic_mac_time", f'{BSA["pmu"]["aic_mac_time(us)"]["mean"]/1e3:.2f} ms (ratio 65.5%)', "MAC 活跃时间 × 峰值 ≈15.5 TFLOP，高于算法 12.32 T（padding/负载/overhead）"],
["aic_scalar_ratio", f'{BSA["pmu"]["aic_scalar_ratio"]["mean"]*100:.1f}%', "标量管线几乎全程占用（调度/地址/循环）"],
["aic_mte2_ratio", f'{BSA["pmu"]["aic_mte2_ratio"]["mean"]*100:.1f}%', "外部搬运高占用，L2/MTE2 复用不足或稀疏块访存碎片"],
["aic_fixpipe_ratio", f'{BSA["pmu"]["aic_fixpipe_ratio"]["mean"]*100:.1f}%', "写回占比中等"],
["aiv_vec_ratio", f'{BSA["pmu"]["aiv_vec_ratio"]["mean"]*100:.1f}%', "AIV 承担 mask/辅助向量，67% 占用"],
["cube_utilization", f'{BSA["pmu"]["cube_utilization(%)"]["mean"]:.1f}%', "硬反馈利用率看似高，但相对有效稀疏 FLOPs 仅 52%"],
], raw=False)}
</div></div>''')
H.append(svg_bsa_pmu())
H.append(f'''<div class="callout amber"><b>BSA 头寸与约束：</b>BSA 是单一最大优化空间（12.588 s，理论 −6.04 s 至 6.548 s；按当前 MAC 活跃占空比 65.5% 估算，即便只消除非 MAC stall 至 mac-active 时间也约 8.25 s，可省 ~4.34 s）。但当前约束<b>不安装 BSA 自定义算子</b>，且 tile=64、sparsity=0.9 锁定；BSA 本体只能依赖镜像内/官方 mindiesd 版本升级、配置调优或上游改动，不能在本项目内手写替换 kernel。调用侧仅能去除 wrapper 中 22 ms 的 GatherV2 等零头。因此 4 卡方案不把 BSA kernel 优化计入“自研可交付收益”，只作为依赖项列出。</div>''')
H.append('</section>')

# ---------------- Comm & bubbles ----------------
H.append('<section id="comm"><h2>6. 通信与气泡分析</h2>')
a2a = COMM["alltoall"]; ag = COMM["allgather"]
H.append(f'''<div class="grid2"><div>
<h4>AllToAll（Ulysses q/k/v/gate + output）</h4>
<ul class="small">
<li>共 {a2a["count"]} 次 = <b>5 次/层</b>（BSA 前 4 次 q,k,v,gate；BSA+compress 后 1 次输出）；总时长 <b>{a2a["sum_s"]:.4f} s</b>。</li>
<li>单次：min {a2a["min_ms"]:.3f} / p50 {a2a["p50_ms"]:.3f} / p90 {a2a["p90_ms"]:.3f} / p99 {a2a["p99_ms"]:.3f} / max {a2a["max_ms"]:.3f} ms；稳态约 2.18–2.20 ms。</li>
<li>与计算重叠：<b>0.000 s（0%）</b>；100% 暴露，恰好对应 1000 个 gap、{BUB["by_class"]["alltoall"]["sum_ms"]/1e3:.3f} s。</li>
<li>层 0 冷启动异常：[7.5, 6.9, 7.7, 8.2, 16.9] ms（合计 47.3 ms）；其余层 11–13 ms/层，中位 11.98 ms。</li>
<li>4 rank 差异显著：alltoall 总计 rank0 2.469 / rank1 3.591 / rank2 2.238 / rank3 3.409 s（最大差 1.35 s），说明同步串行下的 rank skew/慢 rank 会直接拖长 wall；SP=8 前需评估。</li>
</ul>
</div><div>
<h4>AllGather（DLO 逐层权重预取）</h4>
<ul class="small">
<li>共 {ag["count"]} 次（≈22.2 次/层）；总时长 <b>{ag["sum_s"]:.4f} s</b>；单次 p50 0.378 / p90 0.562 / max 2.93 ms。</li>
<li>与计算重叠 <b>{ag["overlap_compute_s"]:.3f} s（{ag["overlap_compute_s"]/ag["sum_s"]*100:.1f}%）</b>；未重叠 {ag["nonoverlap_s"]:.3f} s。</li>
<li>与 AG 相关 gap {BUB["by_class"]["allgather"]["sum_ms"]/1e3:.3f} s，主要来自 4 个 step 起始处大 gap：42.2 / 41.6 / 37.2 / 33.8 ms（合计 0.155 s），是下一层权重预取与 step 切换/refiner 未对齐。</li>
<li>逐 rank 总时长 rank0 2.014 / rank1 3.597 / rank2 3.293 / rank3 3.599 s，但大部分被 MatMul 掩盖；需在 SP=8 后复查重叠率是否保持。</li>
<li>HcclLaunchAicpuKernel {COMM["hccl_launch"]["count"]} 次 {COMM["hccl_launch"]["sum_s"]:.3f} s（AI_CPU core，单次均值 {COMM["hccl_launch"]["avg_ms"]:.3f} ms），本身不是气泡但占用 host/AICPU 发射。</li>
</ul>
</div></div>''')
H.append(svg_comm_rank())
H.append('<h3>6.1 最大 Gap / 气泡明细（Top 14）</h3>')
H.append(svg_top_gaps())
H.append('''<div class="callout amber"><b>关键观察：</b>稳态每层 idle 仅 ~0.65 ms，<b>纯调度气泡很小</b>；真正的大块可回收 wall 时间是：① AllToAll 2.487 s 100% 暴露；② 4 个 step 起始 AG gap 0.155 s + 稳态 AG 暴露 ~0.1 s；③ step0 冷启动无通信 gap ~0.155 s（多个 11–30 ms gap 集中在 0.94–1.47 s，属于首层 host prep/同步/冷缓存）；④ VSA 向量碎片 2.26 s（计算项本身）与 BSA/MatMul 算力效率。</div>''')
H.append(f'''<details><summary>按 step 分解气泡（总 {BUB["bubble_total_s"]:.3f} s）</summary>
{table(["step","gap 数","合计 ms","alltoall ms","allgather ms","no_comm ms"], [[s["step"], len(BUBBLES[BUBBLES["step"]==s["step"]]), f'{BUBBLES[BUBBLES["step"]==s["step"]]["dur_ms"].sum():.1f}', f'{BUBBLES[(BUBBLES["step"]==s["step"])&(BUBBLES["class"]=="alltoall")]["dur_ms"].sum():.1f}', f'{BUBBLES[(BUBBLES["step"]==s["step"])&(BUBBLES["class"]=="allgather")]["dur_ms"].sum():.1f}', f'{BUBBLES[(BUBBLES["step"]==s["step"])&(BUBBLES["class"]=="no_comm")]["dur_ms"].sum():.1f}'] for s in STEPS], numeric_cols=range(1,6))}
<p class="note">no_comm gap 共 7,179 个（343 ms），其中 &gt;1 ms 仅 23 个共 184 ms（step0 启动/首层为主）；其余 7,156 个合计 159 ms 为亚毫秒/微秒级调度间隙（launch/host 同步产物）。</p></details>''')

# ---------------- Host sync ----------------
H.append('</section>')
H.append('<section id="host"><h2>7. Host 侧决定性发现：VSA 路径的同步与布尔索引锁步</h2>')
H.append(f'''<p>在 DiT 窗口内对 host SQLite（<code>ascend_pytorch_profiler_0.db</code>）统计：</p>''')
block = {x["name"]: x for x in HOST["blocking_ops"]}
api = {x["name"]: x for x in HOST["pytorch_api_top"]}
cann = {x["name"]: x for x in HOST["cann_api_top"]}
rows = [
 ["<code>aten::item</code>", f'{api["aten::item"]["count"]:,}', f'{api["aten::item"]["total_ms"]/1e3:.2f} s', f'{api["aten::item"]["max_ms"]:.1f} ms', "8.74 次/层；等待标量（any/nonzero 结果）"],
 ["<code>aten::_local_scalar_dense</code>", f'{api["aten::_local_scalar_dense"]["count"]:,}', f'{api["aten::_local_scalar_dense"]["total_ms"]/1e3:.2f} s', f'{api["aten::_local_scalar_dense"]["max_ms"]:.1f} ms', "item 的底层实现"],
 ["<code>aten::is_nonzero</code>", f'{block["aten::is_nonzero"]["count"]:,}', f'{block["aten::is_nonzero"]["total_ms"]/1e3:.2f} s', f'{block["aten::is_nonzero"]["max_ms"]:.1f} ms', "2 次/层（400 次），对应 pad_mask.any() 与 empty_rows.any()"],
 ["<code>aten::index_put_</code>", f'{block["aten::index_put_"]["count"]:,}', f'{block["aten::index_put_"]["total_ms"]/1e3:.2f} s', f'{block["aten::index_put_"]["max_ms"]:.1f} ms', "~6.16 次/层；&gt;1 ms 200 次（每层一次大同步）"],
 ["<code>aclrtSynchronizeStreamWithTimeout</code>", f'{cann["aclrtSynchronizeStreamWithTimeout"]["count"]:,}', f'{cann["aclrtSynchronizeStreamWithTimeout"]["total_ms"]/1e3:.2f} s', f'{cann["aclrtSynchronizeStreamWithTimeout"]["max_ms"]:.1f} ms', "6.88 次/层；host 等待 device stream 完成"],
 ["<code>launch</code>", f'{cann["launch"]["count"]:,}', f'{cann["launch"]["total_ms"]/1e3:.3f} s', f'{cann["launch"]["max_ms"]:.1f} ms', "36,775 次 kernel/runtime 发射（~184 次/层）"],
 ["<code>aclnnNonzeroV2</code>", f'{cann["aclnnNonzeroV2"]["count"]:,}', f'{cann["aclnnNonzeroV2"]["total_ms"]/1e3:.3f} s', f'{cann["aclnnNonzeroV2"]["max_ms"]:.1f} ms', "布尔索引内部 nonzero 同步"],
]
H.append(table(["Host API / CANN API","次数","累计 time","max","说明"], rows, numeric_cols=[1,2,3], raw=True))
H.append(f'''<div class="callout red"><b>源码定位（<code>fastvideo_h3.py::_forward_h3_npu</code>）：</b>
<ul>
<li><code>:329–332</code> <code>full_index = torch.zeros(...); full_index[non_pad] = partition; pad_mask = torch.ones(...); pad_mask[non_pad] = False</code> → <b>bool mask 索引赋值</b>，触发 host 同步/nonzero（每层重复构造；几何量每 step 完全相同）。</li>
<li><code>:337–340</code> <code>if pad_mask.any(): q_tiled[:, pad_mask] = 0; k_tiled[:, pad_mask] = 0; v_tiled[:, pad_mask] = 0</code> → <b>每层 1 次 is_nonzero + 3 次 bool mask index_put_</b>；对当前路由 <code>pad_mask.any()</code> 恒为 True（115,840 槽位中 6,241 个 pad）。</li>
<li><code>:381–384</code> <code>empty_rows = ~block_map.any(dim=-1); if bool(empty_rows.any()): ...</code> → <b>每层 1 次同步</b>；当前 layout 有 28 个 prefix dense 列覆盖所有行且 logical_blocks 偶数（pair_pad=0），<code>empty_rows.any()</code> 恒为 False，可由几何元数据静态证明，无需 GPU 求值。</li>
<li><code>:422</code> <code>gate_tiled[:, pad_mask] = 0</code> → 每层另一处 bool mask index_put_；设备侧 IndexPutV2 仅 425 次共 3.29 ms，但 host 侧为等待/同步付出巨大串行代价。</li>
</ul></div>''')
H.append(f'''<h3>7.1 如何正确解读“30 s host 等待”</h3>
<p><code>aten::item</code> 累计 {api["aten::item"]["total_ms"]/1e3:.2f} s 与 <code>aclrtSynchronizeStreamWithTimeout</code> 累计 {cann["aclrtSynchronizeStreamWithTimeout"]["total_ms"]/1e3:.2f} s 与设备计算 busy {DATA["compute_busy_s"]:.2f} s 基本同量级——它<b>不是额外叠加在 32.5 s 之外的 30 s</b>，而是 host 阻塞等待设备执行的主体时间。真正代价有两层：① 直接设备气泡：启动/每层亚毫秒间隙与 step0 冷启动 gap，合计约 0.3–0.5 s；② 更关键的是<b>锁步阻止了异步流水</b>：每层 ~6.9 次 stream sync 使 host 无法提前发射下一层/下一流，从而无法把 AllToAll、DLO AllGather、独立 gate GEMM 与计算流重叠，也无法做跨层 lookahead。消除这些同步和 bool-mask index_put 是 A2/A4/A8 的前置条件。</p>
<h4>A1 改造草案（不改数学、不违反模型约束）</h4>
<ul class="small">
<li>在 <code>_get_h3_tile_metadata</code> 的 <code>lru_cache</code> 中一并返回预计算 <code>full_index</code>（含 sentinel 零行索引）、<code>pad_indices</code>、<code>untile</code>、<code>sizes_f</code>；全 step/全层复用，不重复 <code>zeros/ones/index_put_</code>。</li>
<li>把 q/k/v/gate 的 zero-pad 合并进 gather：cat 单个零 token 到输入末尾（[B,S+1,H,D]），让 pad 位置索引 sentinel；<code>index_select(1, full_index_with_zero_slot)</code> 一步完成 gather+zero-pad，删除 3 次 <code>masked_fill</code> 与 <code>masked_fill</code> gate 分支。</li>
<li>用 host 几何元数据（prefix_blocks&gt;0 且 logical_blocks 偶数/或静态计算）替换 <code>pad_mask.any()</code> 与 <code>empty_rows.any()</code>；保留一个每 step 一次性断言/调试开关，而非每层 GPU→CPU 同步。</li>
<li>把 mask int8 构造、prefix dense 预填充与 scatter 合并，避免 bool mask → int8 额外 cast；使用 <code>torch.empty</code>/可复用 buffer 减少 Zero/Fill 内核。</li>
<li>目标：DiT 窗口内 host 侧 <code>aten::is_nonzero/index_put_/aclrtSynchronizeStream</code> 计数从 400/1232/1376 降到 ~0（仅保留必要 step 级同步），并验证输出逐帧/逐 latent 一致（max abs diff=0 或 BF16 等价）。</li>
</ul>
</section>''')

# ---------------- Directions ----------------
H.append('<section id="directions"><h2>8. 优化方向详解（收益、约束、风险、验证）</h2>')
H.append(f'''<p class="note">收益均为相对 baseline DiT diffuse {S0["MiniMaxH3Pipeline.diffuse"]:.3f} s（设备窗口 {WIN["dit_span"]:.3f} s）的 wall-clock 估算；同一子系统的收益不重复叠加。所有方向均在“4 步 / sparsity 0.9 / BF16 不量化 / tile=64 / 无 BSA 自定义算子 / <b>仅后 4 卡（device 4–7）</b>”下评估。8.9 为 4 卡规划估算；8.10 给出 2026-12-17 仅后 4 卡实测（A1+A2+A3-fill）与逐项可达上限。</p>''')
H.append('''<h3>8.1 P0 ✅：A1 静态 VSA metadata + 去 host 同步（已实现并实测）</h3>
<ul>
<li><b>问题：</b>每层 2 次 <code>.any()</code>（<code>pad_mask.any</code>、<code>empty_rows.any</code>）→ <code>aten::is_nonzero</code> 400 次（累计 host 等待 17.31 s）；bool-mask <code>index_put_</code> 1,232 次（~6.2/层），其中 200 次 &gt;1 ms；<code>aclrtSynchronizeStreamWithTimeout</code> 1,376 次（6.9/层）累计 30.03 s。设备侧这些 IndexPut 内核总计仅 ~3.3 ms，问题在 host-device 锁步与无法流水。</li>
<li><b>改法：</b>把 <code>full_index</code>/<code>pad_mask</code>/<code>sizes_f</code>/zero-sentinel 预计算放入 <code>_get_h3_tile_metadata</code> 缓存；zero-pad 折进 gather；按几何静态证明 empty_rows 恒 False；mask 用 int8 直接构造；移除每层 bool mask 赋值。仅纯 PyTorch/现有算子，不改数学。</li>
<li><b>收益：</b>直接恢复约 0.2–0.4 s 启动/层间气泡（step0 冷启动 no_comm gap 155 ms 中约一半 + 稳态亚毫秒间隙 159 ms 的一部分）；<b>核心价值是使能 A2/A4/A8</b>（无同步阻塞才能跨流提前发射）。</li>
<li><b>风险：</b>极低；需注意 <code>send/recv buffer 生命周期</code> 与多流 event 依赖。验证：逐层输出 max abs diff（期望 0）、host trace 中 is_nonzero/index_put_/sync 计数接近 0、设备窗口不增。</li>
</ul>
<h3>8.2 P0 ✅：A2 双流重叠 gate_compress ∥ Q/K/V AllToAll（已实现并实测）</h3>
<ul>
<li><b>证据：</b>源码 <code>MiniMaxH3Attention.forward</code> 中 <code>qkv_proj(x)</code> 与 <code>to_gate_compress(x)</code> 同输入 x、互相独立；trace 每层 4 次 pre-AllToAll 各 ~2.18 ms，恰好对应 q/k/v/gate（4×[27408,56,128]→[109599,14,128]），后接 1 次输出 AllToAll ~2.18 ms。当前 gate GEMM（6.13 ms）在 4 次 AllToAll 之前串行执行；AllToAll 与 compute 0% 重叠。</li>
<li><b>改法：</b>在 host 去同步（A1）基础上引入 aux stream + event：qkv GEMM + QK norm/RoPE 完成后，main compute stream 启动 q/k/v 的 3 次 AllToAll（或在新 comm stream 上按序发射），aux compute stream 同时跑 <code>to_gate_compress(x)</code>（6.13 ms）；两者 join 后 gate 的 AllToAll 放到 comm stream，与 compute stream 的 VSA prep（7.1 ms/层）并行；在 gate compression 阶段前等待 gate AllToAll event。最后输出 AllToAll 仍按依赖执行。</li>
<li><b>收益：</b>gate GEMM 被 3×2.18=6.54 ms 的 q/k/v AllToAll 窗口完全隐藏 → 1.23 s；gate AllToAll（2.18 ms）隐藏在 VSA prep 7.1 ms 内 → 0.44 s；合计 <b>−1.66 s</b>（23.3 ms/层中隐藏 8.3 ms）。剩余暴露 AllToAll 约 8.7 ms/层（q/k/v 6.5 + output 2.2）≈1.74 s。</li>
<li><b>风险：</b>HCCL 集合通信与 AIC 计算并发是否真并行、HCCL stream 顺序/事件依赖正确性；需要加 output 校验与 profiler 验证重叠率（期望 alltoall overlap 从 0% 提升到 ≥30%）。注意 <b>与 A7 互斥</b>（合并 gate+qkv 后无独立 gate GEMM 可隐藏，只省 0.4 s &lt; A2 1.66 s）。</li>
</ul>
<h3>8.3 P0 ✅：A3 VSA 调用侧融合与布局清理（A3-fill 已实现并实测）</h3>
<ul>
<li><b>证据：</b>VSA 相关 vector 2.261 s（prep 1.421 + post 0.840）+ VSA BMM 0.225 s；细项：Transpose 0.587 s/2,010 次、TopK 0.308 s、Cast 0.258 s、MaskedFill 0.253 s、IndexSelect 0.200 s、ReduceSum 0.165 s、RoPE/Slice/Cat、Mul/Add/Index/TensorMove/AsStrided 等。</li>
<li><b>可做（PyTorch 级，不改数学）：</b>
<ol class="small">
<li>zero-pad 折进 gather（与 A1 同改）：省 3×0.31 ms（q/k/v）+ 0.35 ms（gate）≈ 0.25 s。</li>
<li>pooling：<code>q_pool/k_pool/v_pool</code> 当前 <code>cast(fp32)+view+sum/div sizes_f</code>（每层 3 次 Cast + 3 次 ReduceSum ≈0.75 ms/层 ≈0.15 s）；用融合 <code>mean(dim=3)</code>/预计算 <code>sizes_f</code> 并消除 Cast（或 bf16 精度验证）可省 ~0.15–0.2 s。</li>
<li>mask 路径：<code>zeros_like(bool)</code> + scatter + bool→int8 cast；改为可复用 int8 buffer/直接 scatter int8；<code>topk(sorted=False)</code>（若 NPU 支持）或减少 prefix 重复写；预计 0.1–0.2 s（TopK 0.308 s 本身是必要计算，只能优化常数/布局）。</li>
<li>post-BSA gate 融合：<code>out_head + compressed.unsqueeze(3)*gate_bnhd</code> 当前 Mul+Add 两次 pass（~0.8 ms/层）；用 <code>addcmul_</code>/融合 pointwise 写入 output buffer，减少一次 HBM pass，省 ~0.08–0.12 s；同步减少 transpose/TensorMove。</li>
<li>Q/K gather + permute+contiguous：能否用单个 fused gather-transpose（非 BSA 自研算子，可用 torch_npu/官方融合 op 或后续 Triton/AscendC 普通算子）；或将 q/k/v 合并为单次 batched transpose 减少 dispatch；激进收益约 0.4–0.8 s，风险中等。</li>
<li>Compression 分支前置/双流：<code>compressed=softmax(scores)@v_pool</code> 只依赖 pre-BSA 张量，当前在 BSA 后串行执行（每层约 4.8 ms vector + 0.58 ms BMM）；可移到 BSA 前或与 comm stream 重叠。但 BSA 占满 28 AIC + 56 AIV，与 BSA 并发大概率无法获得满额收益；可先与 gate AllToAll/DLO 通信重叠，预计 0.1–0.3 s，需实测。</li>
</ol></li>
<li><b>收益：</b>低风险 PyTorch 重写 <b>−0.6 ~ −0.9 s</b>；加上融合 kernel/布局激进优化 <b>−1.2 ~ −1.8 s</b>（上限按 VSA vector 2.26 s 去掉路由/softmax/BMM 必要部分估算）。</li>
<li><b>风险：</b>bf16/fp32 精度与 TopK tie-break 可能改变 mask；必须固定 seed/输入做逐元素 mask 比对与视频帧回归。禁止用近似 top-k/降低稀疏率。</li>
</ul>
<h3>8.4 P1：A4 DLO 预取修复 / step 起始 gap 消除</h3>
<ul>
<li><b>证据：</b>AllGather 4,432 次 2.014 s，87.5% 已与计算重叠；4 个 step 起始 gap 42.2/41.6/37.2/33.8 ms 共 0.155 s；稳态非重叠 0.25 s（含 AG 相关 gap 0.299 s）；rank1/3 AG 总时长 ~3.6 s vs rank0/2 ~2.0–3.3 s（不平衡但大多被掩盖）。</li>
<li><b>改法：</b>在 refiner/step 切换期间提前预取下一 step 的 layer0/refiner 权重（双缓冲提前一阶段）；检查 DLO layerwise backend 的 wait/prefetch 边界；预热首层/首 step（避免 step0 冷启动 155 ms no_comm gap 与层0 47 ms AllToAll 异常由首次初始化引起）。</li>
<li><b>收益：</b>−0.2 ~ −0.3 s；风险低-中（需改 offloader 调度与显存预算）；验证：step 起始 gap &lt;5 ms、AG nonoverlap 下降、输出一致。</li>
</ul>
<h3>8.5 P1：A5 QK norm / RoPE / Cat 融合</h3>
<ul>
<li><b>证据：</b>qkv 阶段 vector 0.532 s（2.66 ms/层）：RmsNorm 0.113 s、RoPE 两个 kernel 共 0.186 s、Slice 0.097 s、Cat 0.126 s；代码已有 <code>fused_qk_norm_rope</code> 但当前 trace 仍出现分离的 RmsNorm/RoPE/Slice/Cat，说明 NPU 路径可能未走融合或融合前仍有冗余 layout（TensorMove/slice/cat）。</li>
<li><b>改法：</b>评估/接通 <code>fused_qk_norm_rope</code> 的 NPU 实现，或将 q/k norm 与 RoPE、q/k cat 融合为更少 kernel；保留数学与精度。收益 <b>−0.1 ~ −0.2 s</b>，风险中（数值/精度测试）；若可复用现有融合路径则实施成本低。</li>
</ul>
<h3>8.6 P2：A6 MatMul 调优 / A7 gate+qkv 合并</h3>
<ul>
<li><b>A6：</b>Big5 cube 利用率 qkv 91.67%、gate_compress 91.79%、down 90.82%，对比 out_proj 99.29%；调优 M/N/K tile、L2 swizzle、stream-K / 调度可回收 0.1–0.3 s（绝对上限 0.691 s 到 12.352 s）。风险低，仅需数值等价与性能回归。</li>
<li><b>A7：</b>gate_compress+qkv 同 x，合并权重 N=28672 单 GEMM 预计省 0.38–0.48 s（22.5 vs 24.54 ms/层）；但会消灭 A2 的 6.13 ms 独立 GEMM，与 A2 互斥且收益更小 → <b>仅作为 A2 失败时的备选</b>。离线融合需重排权重 load 脚本并验证输出逐元素等价。</li>
</ul>
<h3>8.7 P3：A8 输出 AllToAll 深度隐藏（微批/流水）</h3>
<ul>
<li><b>证据：</b>A2 后仍暴露输出 AllToAll ~2.18 ms/层（0.436 s）与 q/k/v 窗口残差 ~0.4 ms/层；稳态 idle 0.65 ms/层。</li>
<li><b>方案：</b>沿 token 维拆 2 个微批，在一个微批执行 BSA/MLP 时把另一微批的输出 AllToAll 放在 comm stream；或在 head-group 级别分块并让 out_proj 流水消费。风险高（BSA 需要全序列 KV、跨微批路由一致性、kernel 变小效率下降），预计净收益 0.3–0.45 s；需实测再决定。</li>
</ul>
<h3>8.8 P0* 依赖项：B1 BSA 厂商 kernel / 配置优化</h3>
<ul>
<li><b>为什么是最大头：</b>BSA 12.588 s，占窗口 38.7%；算法有效 FLOP 下限 6.548 s（−6.04 s 空间）。PMU 显示 MAC 活跃占比 65.5%（对应 41.23 ms/call；按峰值折算 15.5 TFLOP vs 有效 12.32 TFLOP，约 26% 额外 MAC/padding/负载开销），标量 94%、MTE2 91%、AIV vec 67%——既有非 MAC stall，也有约 26% 额外 MAC 工作。</li>
<li><b>可做的层级：</b>① 调用侧：确保 mask int8、输入连续、NPU tile64 layout 无不必要 padding（wrapper 内仅 22 ms GatherV2，收益有限）；② 官方 mindiesd 3.3.0 是否有 A5 调优参数/新版本（inner_precise=4 必须保留以正确计算；更改精度需验证是否违反“不量化/不改稀疏率”且可能影响质量）；③ 向上游/华为提 BSA A5 优化（L2/MTE2 复用、scalar 循环开销、稀疏块调度负载均衡、padding 块跳过），但<b>不在本仓库安装自定义 BSA 算子</b>。</li>
<li><b>收益与限制：</b>若厂商 kernel 能把有效算力从 195.7 TF 提升到 300–376 TF（对应 8.2–6.55 s），4 卡可省 4.4–6.0 s；仅靠调用侧无法获得这部分收益。实现“不安装自定义 BSA 算子”下，该项不可由本项目代码独立交付，列为 4 卡路线的外部依赖/阻塞项。</li>
</ul>
<h3>8.9 4 卡最优组合估算（不含 B1 厂商 BSA 优化）</h3>
''')
rows = [
 ["基线设备窗口", f'{WIN["dit_span"]:.3f}', "—", "trace 窗口；header diffuse 32.436"],
 ["A2 双流隐藏 gate GEMM + gate AllToAll", "−1.66", f'{WIN["dit_span"]-1.66:.2f}', "前提 A1；需实测并发正确性"],
 ["A1 去 host sync + 静态 layout 直接气泡", "−0.30", f'{WIN["dit_span"]-1.96:.2f}', "0.2–0.4 s 取中值"],
 ["A3 VSA 调用侧融合（低风险档）", "−0.80", f'{WIN["dit_span"]-2.76:.2f}', "0.6–0.9 s；激进档可再 −0.7"],
 ["A4 DLO step 预取修复", "−0.25", f'{WIN["dit_span"]-3.01:.2f}', "0.2–0.3 s"],
 ["A5 QK norm/RoPE 融合", "−0.15", f'{WIN["dit_span"]-3.16:.2f}', "0.1–0.2 s"],
 ["A6 MatMul 调优", "−0.15", f'{WIN["dit_span"]-3.31:.2f}', "0.1–0.3 s"],
 ["合计（保守）", "−3.31", "≈ 29.2 s", f'相对 baseline −{(1-29.2/WIN["dit_span"])*100:.1f}%（约 −10%）'],
 ["激进档（A3 激进 + A8 流水）", "−4.4 ~ −5.0", "≈ 27.5–28.1 s", "风险高，仍需实测"],
 ["若再加 B1 厂商 BSA 至 8.0–6.55 s", "−4.6 ~ −6.0", "≈ 21.7–25.2 s", "仍 > 16.218 目标；物理下限 18.900"],
]
H.append(table(["项目","DiT 节省 s","剩余 DiT s","说明"], rows, numeric_cols=[1,2]))
H.append(f'''<div class="callout amber"><b>实测更新（8 卡，仅参考）：</b>上表为 4 卡规划估算。8 卡上已按 A2 → A1 → A3-fill 顺序落地并实测：E0 中位 {MED8_DIFF:.3f} s → A2 {MED2_DIFF:.3f} s → A1+A2 {MED12_DIFF:.3f} s → A1+A2+A3-fill <b>{MEDOPT_DIFF:.3f} s（−{(1-MEDOPT_DIFF/S0["MiniMaxH3Pipeline.diffuse"])*100:.2f}%，3/3 达标）</b>。但 8 卡使用 device 0–7，不满足 2026-12-17 新增的仅后 4 卡约束；仅后 4 卡实测见 8.10（A1+A2+A3-fill 中位 {MED4A_DIFF:.4f} s，仅 −{(1-MED4A_DIFF/S0["MiniMaxH3Pipeline.diffuse"])*100:.2f}%）。</div>''')
H.append(f'''<h3>8.10 仅后 4 卡（device 4–7）实测与可达上限（2026-12-17）</h3>
<p class="note">服务启动：<code>ASCEND_RT_VISIBLE_DEVICES=4,5,6,7</code>、<code>--num-gpus 4 --usp 4 --ring 1 --text-encoder-tp-size 4 --vae-parallel-mode tile --vae-use-tiling --vae-patch-parallel-size 4</code>，加载当前 A1+A2+A3-fill 代码；warmup 124 帧 + 3 次 f360 同步请求（与 baseline 同 prompt/seed/尺寸/步数/稀疏率）。</p>''')
_rows_4card = [
 ["4 卡 baseline（device 4–7，原始代码）", f'{S0["MiniMaxH3Pipeline.diffuse"]:.4f}', "—", f'{B0["x-inference-time-s"]:.3f}', f'{int(B0["x-peak-memory-mb"]):,}', "86e79b00…"],
 ["4 卡 +A1+A2+A3-fill（仅后 4 卡实测）", " / ".join(f'{x:.4f}' for x in D4A), f'{MED4A_DIFF:.4f}', " / ".join(f'{x:.3f}' for x in TOT4A), f'{int(R4A[1]["x-peak-memory-mb"]):,}', "86e79b00…"],
 ["4 卡 +A1+A2+A3-fill+A4-topk", " / ".join(f'{x:.4f}' for x in D4B), f'{MED4B_DIFF:.4f}', " / ".join(f'{x:.3f}' for x in TOT4B), f'{int(R4B[1]["x-peak-memory-mb"]):,}', "86e79b00…"],
 ["4 卡 +A5 BSA pair-split", " / ".join(f'{x:.4f}' for x in D4P), f'{MED4P_DIFF:.4f}', " / ".join(f'{x:.3f}' for x in TOT4P), f'{int(R4P[1]["x-peak-memory-mb"]):,}', "aa65be6f…"],
 ["4 卡 +A6 融合 layout", " / ".join(f'{x:.4f}' for x in D4F), f'{MED4F_DIFF:.4f}', " / ".join(f'{x:.3f}' for x in TOT4F), f'{int(R4F[1]["x-peak-memory-mb"]):,}', "aa65be6f…"],
 ["4 卡 +A7/A8 融合 QK norm+RoPE + mask split", " / ".join(f'{x:.4f}' for x in D4A7), f'{MED4A7_DIFF:.4f}', " / ".join(f'{x:.3f}' for x in TOT4A7), f'{int(R4A7[1]["x-peak-memory-mb"]):,}', "b1efca75…"],
 ["4 卡 +A9 gate AllToAll 重叠", " / ".join(f'{x:.4f}' for x in D4A9), f'{MED4A9_DIFF:.4f}', " / ".join(f'{x:.3f}' for x in TOT4A9), f'{int(R4A9[1]["x-peak-memory-mb"]):,}', "b1efca75…"],
 ["4 卡 +A10 gate residual 融合（当前最优）", " / ".join(f'{x:.4f}' for x in D4A10), f'{MED4A10_DIFF:.4f}', " / ".join(f'{x:.3f}' for x in TOT4A10), f'{int(R4A10[1]["x-peak-memory-mb"]):,}', "b1efca75…"],
 ["变化（A10 中位 / 基线）", f'−{S0["MiniMaxH3Pipeline.diffuse"]-MED4A10_DIFF:.4f} s（−{(1-MED4A10_DIFF/S0["MiniMaxH3Pipeline.diffuse"])*100:.2f}%）；相对 A4 −{MED4B_DIFF-MED4A10_DIFF:.4f} s；相对 A6 −{MED4F_DIFF-MED4A10_DIFF:.4f} s', f'距目标 +{MED4A10_DIFF-TARGET:.4f} s', f'总耗时中位 {MED4A10_TOT:.3f} s', "34,256–34,356 MB（A9/A10 多 stream）", "与 A7/A9 逐 bit 相同（vs A4 SSIM Y 0.7032/All 0.7766）"],
]
H.append(table(["配置（仅后 4 卡）", "DiT diffuse 3 次 / 变化 (s)", "中位 / 距目标 (s)", "请求总耗时 (s)", "峰值显存 MB", "输出 md5 前 8 位"], _rows_4card, numeric_cols=[]))
H.append(f'''<div class="callout blue"><b>4 卡实测拆解：</b>3 次 A123 输出均与 4 卡 baseline 逐 bit 相同（md5 <code>86e79b00d4f025d16eb655a7a9a6ef1b</code>），ffprobe 规格 h264 1344×768 / 24 fps / 362 帧 + AAC 32 kHz 立体声不变。实测收益仅 {S0["MiniMaxH3Pipeline.diffuse"]-MED4A_DIFF:.3f} s（−{(1-MED4A_DIFF/S0["MiniMaxH3Pipeline.diffuse"])*100:.2f}%），低于 8.9 的规划估算（−1.66~−3.3 s），原因：① 4 卡 local rows=27,408 是 8 卡的 2 倍，gate GEMM（1.226 s）与 AllToAll 窗口更长，双流并发时 HCCL/计算争用使重叠收益被部分抵消；② 4 卡 host 同步与 VSA vector 绝对开销更大，A1/A3-fill 收益占比小；③ 运行方差（31.38–31.88 s，±0.25 s）。同时峰值显存由 20,468 MB 升至 ~24,634 MB（+4.2 GB）。</div>''')
H.append(table(["优化方向（仅后 4 卡）", "4 卡基线实测/估算", "可达上限与说明", "约束/状态"], [
["A1+A2+A3-fill（已实现）", f"实测合计 −{S0["MiniMaxH3Pipeline.diffuse"]-MED4A_DIFF:.3f} s（中位 {MED4A_DIFF:.3f} s）", "已落地；输出逐 bit 相同；剩余气泡/向量见下", "✅ 实测（仅后 4 卡）"],
["Big5 MatMul（A6 调优）", f'{MMA["big5_sum_s"]:.3f} s（理论下限 {MMA["big5_theoretical_min_s"]:.3f} s）', f"最多再省 {MMA["big5_sum_s"]-MMA["big5_theoretical_min_s"]:.3f} s（已 90.8–99.3% cube 利用率）", "P2；收益有限"],
["BSA 稀疏 Attention（B1）", f'{BSA["time_sum_s"]:.3f} s（有效 {BSA["effective_tflops"]:.1f} TF = {BSA["effective_pct_peak"]:.1f}% 峰值）', f"理论下限 {BSA['theoretical_min_s']:.3f} s，最多省 {BSA['time_sum_s']-BSA['theoretical_min_s']:.3f} s；需厂商/自定义 kernel", "受“不装 BSA 自定义算子”约束；即使做到下限仍不够"],
["VSA 调用侧 vector + BMM（A3 其余）", f'{CAT["vector_other"]:.3f} s + {CAT["bmm"]:.3f} s', "低风险再省 ~0.4–0.9 s；激进融合 ~1.0–1.8 s（上限受必要 softmax/topk 限制）", "P0/P1；需精度回归"],
["气泡/通信（A4/A8）", f'气泡 {DATA["bubbles"]["bubble_total_s"]:.3f} s（AllToAll 暴露 {DATA["bubbles"]["by_class"]["alltoall"]["sum_ms"]/1e3:.3f} s）', "A2 已部分重叠；剩余微批/预取再省 ~0.5–1.0 s；全消除上限 3.129 s", "P1/P3；风险中高"],
["Host 锁步（A1 已做）", f'is_nonzero 400 / item 1748 / index_put_ 1232 / sync 1376', "已去同步；剩余启动期同步，直接气泡上限 ~0.3–0.5 s", "✅ 已实现（A1）"],
["合计（仅 4 卡，全部软件优化，不含 B1）", "—", f"现实 ~27.8–30.5 s（−6%~−14%）；即使所有非 MatMul/BSA 开销归零，仍 ≥ {FLOOR4:.3f} s（−{(1-FLOOR4/S0['MiniMaxH3Pipeline.diffuse'])*100:.1f}%）", "❌ 无法达到 16.2179 s"],
], raw=False))
H.append(f'''<div class="callout red"><b>仅后 4 卡结论：</b>目标 ≤ {TARGET:.4f} s（−50%）。仅 Big5 MatMul + BSA 的 FLOP 下限已是 <b>{FLOOR4:.4f} s</b>（MatMul {MMA["big5_theoretical_min_s"]:.4f} + BSA {BSA["theoretical_min_s"]:.4f}），比目标高 <b>{FLOOR4-TARGET:.4f} s</b>；即使把 vector {CAT["vector_other"]:.3f} s、BMM {CAT["bmm"]:.3f} s、通信/气泡 {DATA["bubbles"]["bubble_total_s"]:.3f} s 与 host 开销全部归零，仍无法低于 {FLOOR4:.4f} s。要越过该下限，必须改变 FLOPs 或精度/步数：例如 8 卡（已实测 16.087 s 但不满足仅后 4 卡约束）、4 步→2 步（下限约 9.45 s，但违反不减步数）、提高稀疏率（需改稀疏率且需质量回归）、量化（违反不量化）或使用自定义/厂商 BSA kernel（仍受 18.9 s 下限约束，无法单独达标）。</div>''')
H.append(f'''<h3>8.11 穷尽性验证：调用侧与系统侧可行手段逐项实测（2026-12-17）</h3>
<p class="note">在 4 卡 + A1+A2+A3-fill 基础上继续实测所有合法优化方向（4 步 / sparsity 0.9 / BF16 不量化 / 无 BSA 自定义算子 / tile=64 / 仅 device 4–7），结果如下。</p>''')
H.append(table(["方向", "实测数据（device 4 或 4 卡 trace）", "结论 / 是否落地"], [
["A4：路由 topk(sorted=False)", "微基准 TopK 1627→848 µs（−0.78 ms/layer）；仅取索引集合 scatter，mask 逐 bit 相同；4 卡 3 次 DiT = 31.3419 / 31.5948 / 31.8585 s，中位 31.5948 s（相对 A123 中位 −0.019 s，处于 ±0.25 s 运行噪声内）；md5 仍为 86e79b00…", "✅ 已落地（逐 bit 相同；收益 ~0.02–0.15 s）"],
["BSA kernel 调用侧（独立基准，full H=14/B=1810/S=115840）", "CANN BNSD 65.1–66.1 ms；head 拆分 h=7 (2 calls) 66.5 ms / h=2 (7 calls) 67.0 ms / h=1 (14 calls) 67.3 ms；TND 77.0 ms；BSND 不支持；eagle 无二进制；inner_precise=0 86.1 ms 且非逐 bit；inner_precise=1/2/3 非法；ada_bsa/get_estimate_mask 在 A5 上明确抛出 unsupported", "❌ 无合法调用侧提速空间；BSA 固定 ~64.7 ms/call × 200 = 12.9 s"],
["GEMM 峰值（device 4 独立基准）", "BF16 大矩阵 362–377 TF/卡；A123 trace Big5 MatMul 11.788 s 已达 ~96–99% 峰值（含 gate stream 1.418 s 合计 13.206 s）；理论下限 12.352 s，仅剩 ~0.7 s 且受并发争用", "❌ 仅靠 kernel 调优无法显著降低 MatMul"],
["Ulysses a2a_permute（NPUSHMEM + Triton pull）", "环境检查通过（Triton-Ascend + cann-shmem，symm_mem backend=NPUSHMEM），但 4 rank qkv 对称 workspace 1,207,959,552 B 分配失败：<code>shmem_malloc return nullptr with size 1207959552</code> / ERR02006 memory error；且该路径要求 enforce-eager + 单 stream，只替换 AllToAll/Transpose，不改变 BSA/MatMul 硬下限", "❌ 不可用/不可交付（分配失败 + 约束与收益不匹配）"],
["Triton 融合 pooling（cast+sum+div）", "单 kernel 189 µs vs torch 706 µs（3.7×），但 fp32 归约顺序与 torch ReduceSum 差 1 ulp（maxdiff 4.77e-7），会破坏与基线逐 bit md5 一致；理论上限仅省 ~0.31 s（600 次 × 0.52 ms）", "❌ 未落地（非逐 bit；收益远小于 15 s 差距）"],
["Triton 融合 gate residual（mul+add）", "逐 bit 相同，但 675 µs vs torch 779 µs，200 次仅省 ~0.021 s", "❌ 未落地（收益可忽略，增加代码复杂度）"],
["MindIE split_qkv_norm_rope_concat / norm_rope_concat", "split fused 3577 µs vs 当前 qk norm+rope 2563 µs（更慢）且非逐 bit（maxdiff q 0.125 / k 0.25）；norm_rope_concat 要求 4D BSND contiguous 与额外布局转换", "❌ 不采用"],
["A123 profiled trace 残余结构（31.337 s 窗口）", "main compute 28.246 s：BSA 12.934 s + matmul_big 11.788 s + vector 3.274 s + bmm 0.228 s；gate stream 1.418 s（与 main 重叠 0.156 s，填补气泡 1.262 s）；main 气泡 3.092 s，扣除 gate 填补后 1.830 s（AllToAll 1.229 s + AllGather 0.308 s + nocomm 0.292 s）；AllToAll sum 2.485 s 100% 暴露；AllGather nonoverlap 0.204 s", "残余气泡/向量即使全部消除，仍受 18.900 s 硬下限约束"],
], raw=False))
H.append(f'''<div class="callout amber"><b>穷尽性结论：</b>4 卡上已实现的全部合法优化为 A1（静态 tile64 metadata/去 host 同步）+ A2（gate_compress 专用 stream 与 qkv AllToAll 重叠）+ A3-fill（indexed zero-pad）+ A4（topk sorted=False），DiT 中位由 32.4357 s 降至 <b>{MED4B_DIFF:.4f} s（−{(1-MED4B_DIFF/S0["MiniMaxH3Pipeline.diffuse"])*100:.2f}%，−{S0["MiniMaxH3Pipeline.diffuse"]-MED4B_DIFF:.4f} s）</b>，输出与基线逐 bit 相同。随后在放开 BSA 改写后（8.12 节）以 pair-split 进一步将中位降至 {MED4P_DIFF:.4f} s（−{(1-MED4P_DIFF/S0["MiniMaxH3Pipeline.diffuse"])*100:.2f}%）。其余方向经独立基准与 trace 验证：BSA 调用侧单独无可提速参数（~64.7 ms/call；改写见 8.12）、Big5 MatMul 已达 ~96–99% 峰值、a2a_permute 分配失败、Triton/MindIE 融合或非逐 bit 或更慢或收益 <0.03 s。4 卡 DiT −50% 仍被 18.900 s 硬 FLOP 下限排除（目标 16.2179 s）。</div>''')
H.append('</section>')


H.append(f"""<h3>8.12 BSA 改写（A5 BSA pair-split）与 DiT 除 BSA 外运算拆解（2026-12-17）</h3>
<p class="note">在明确允许改写/实现 BSA 后，先做 device 4 单卡微基准与真实 mask 采样（4 rank × 2 层，真实 f360 请求 dump <code>block_map</code>），再实现调用侧 pair-split；完整脚本/日志见 <code>analysis/bsa_op_dev/</code>，补丁见 <code>optimizations/a5_bsa_pair.patch</code> 与 <code>optimizations/bsa_pair.py</code>。</p>""")
H.append(table(["BSA 实验（device 4, H=14, S=115840, tile64）", "实测结果", "结论/后续"], [
["A123 trace PMU（200 次均值, 64.67 ms/call）", "aic_mac_ratio 0.655 · aic_mte2_ratio 0.910 · aic_scalar_ratio 0.939 · aiv_vec_ratio 0.669 · aic_mte1 0.456 · aic_fixpipe 0.516", "MAC/MEM/Vector 三线接近均衡；调用侧无参数可调"],
["mask 密度线性扫描 + 复用测试", "topk=45/90/179/358 → 27.57/40.21/65.07/114.09 ms（≈15 ms prefix + 0.28 ms/block）；random/same/window/stride 四类同密度 mask 均 65.2–66.0 ms", "时间 ∝ selected blocks；L2 复用不产生收益（内部搬运/流水受限）"],
["非对称 block_shape=[128,64] / [64,128] / [128,128]", "[128,64] 合法：905×138@1810 = 32.27 ms（等效 FLOPs 吞吐 ≈ ×1.43 vs [64,64]）；[64,128] 81.6 ms；[128,128] 等效 48.64 ms", "选定 [128,64] 作为 pair 交集共享 pass；支持 block 64/128 两种粒度"],
["softmax_lse_flag=1", "返回自然对数 logsumexp（maxdiff 1.75e-4）；开销 [64,64] +1.0 ms、[128,64] +3.5 ms", "用于两路 partial attention 精确合并"],
["GBSA / Triton 自写替代", "GBSA blockShapeX 仅支持 1（per-token/GQA，排除）；纯 Triton tl.dot FA full shape 126.0 ms（CANN 2× 慢）；Triton mask split 0.65 vs torch 0.67 ms 无收益", "不采用；复用官方 BSA V3 kernel + Triton 仅做 elementwise 合并"],
["真实 mask 相邻重合（4 rank × 2 层）", "相邻 64-block 行 top-179 视频块重合 61–70%（dev0-3 平均 0.613/0.696/0.661/0.648）；含 prefix 28 后 pair 交集 138/207 → 共享 FLOPs 占比 66.8–74.0%（全体 ~70.6%）；G=4 union/G=95 但 ≥2.1× 多余 FLOPs 不划算", "pair-split 收益上限 ~15% BSA；更大分组不划算"],
["pair-split 单卡原型（真实 mask）", "baseline 61.5 ms → shared [128,64] 31.1 ms + excl [64,64] 21.2 ms + split 0.72 ms + combine 0.74 ms ≈ 52.4–54.6 ms（×1.12–1.19）；精度 max_abs 2.4e-4 / mean 1.4e-5 / cos 0.999995", "✅ 落地为 A5（FASTH3_BSA_PAIR 默认开；block_size=128 回退单次官方 [128,128]）"],
["A5 端到端（仅后 4 卡 f360 ×3）", f"DiT diffuse = {D4P[0]:.4f} / {D4P[1]:.4f} / {D4P[2]:.4f} s，<b>中位 {MED4P_DIFF:.4f} s（−{(1-MED4P_DIFF/S0['MiniMaxH3Pipeline.diffuse'])*100:.2f}% vs 基线，−{(1-MED4P_DIFF/MED4B_DIFF)*100:.2f}% vs A4 / −{MED4B_DIFF-MED4P_DIFF:.3f} s）</b>；请求总耗时 {TOT4P[0]:.3f}/{TOT4P[1]:.3f}/{TOT4P[2]:.3f} s（中位 {MED4P_TOT:.3f} s）；峰值显存 {int(R4P[0]['x-peak-memory-mb']):,}–{int(R4P[2]['x-peak-memory-mb']):,} MB；mp4 {int(R4P[1]['content-length']):,} B；3 次 md5 均 aa65be6f…；ffprobe h264 1344×768/24fps/362帧+AAC 32kHz", f"仍距目标 +{MED4P_DIFF-TARGET:.3f} s；硬下限 18.900 s 不变"],
["A5 输出质量（vs A4）", "ffmpeg SSIM Y 0.7122 / U 0.9269 / V 0.9281 / All 0.7840；PSNR y 19.31 / avg 21.00；历史 SP4 vs SP8：Y 0.7055 / All 0.7783；抽帧 t=1/5/10/14 s 目视构图/人物/场景一致，仅细节像素级差异（quality/contact_a4_vs_a5.jpg）", "⚠ 与基线不再逐 bit 相同；差异与已接受的 SP4/SP8 并行切分差异同量级，需业务侧确认"],
["A6 融合 layout（token-block 预排 + 单 pass transpose/pad/pool）", f"真实几何微基准 per tensor 1.305→0.606 ms（pool maxdiff=0 逐 bit 相同）；端到端 DiT = {D4F[0]:.4f} / {D4F[1]:.4f} / {D4F[2]:.4f} s，<b>中位 {MED4F_DIFF:.4f} s（−{(1-MED4F_DIFF/S0['MiniMaxH3Pipeline.diffuse'])*100:.2f}% vs 基线，相对 A4 −{(1-MED4F_DIFF/MED4B_DIFF)*100:.2f}%，相对 A5 −{MED4P_DIFF-MED4F_DIFF:.3f} s）</b>；请求总耗时中位 {MED4F_TOT:.3f} s；输出 md5 与 A5 逐 bit 相同（SSIM vs A5 = 1.0000）", "✅ 已落地；仍距目标 +" + f"{MED4F_DIFF-TARGET:.3f} s；4 卡硬下限 18.900 s 不变"],
["A7/A8 融合 Q/K norm+RoPE + pair mask split", f"微基准 norm+RoPE 2.56→1.67 ms/层（mean diff 3e-8），mask split 0.68→0.19 ms/层（逐 bit）；DiT = {D4A7[0]:.4f}/{D4A7[1]:.4f}/{D4A7[2]:.4f} s，<b>中位 {MED4A7_DIFF:.4f} s（−{(1-MED4A7_DIFF/S0['MiniMaxH3Pipeline.diffuse'])*100:.2f}%）</b>；md5 b1efca75…", "✅ 已落地；SSIM vs A6 Y 0.7210 / All 0.7914"],
["A9 gate AllToAll 与 VSA 路由/BSA 重叠", f"gate AllToAll 移 aux stream（qkv_done + gate matmul done event），主 stream 继续 routing/BSA；DiT = {D4A9[0]:.4f}/{D4A9[1]:.4f}/{D4A9[2]:.4f} s，<b>中位 {MED4A9_DIFF:.4f} s（相对 A7 −{MED4A7_DIFF-MED4A9_DIFF:.3f} s）</b>；md5 与 A7 逐 bit 相同", "✅ 已落地；峰值显存升至 34,276–34,476 MB"],
["A10 gate residual 融合", f"单 Triton kernel 融合 compressed cast+Mul+Add（in-place，微基准 0.790→0.633 ms/层 bit-exact）；DiT = {D4A10[0]:.4f}/{D4A10[1]:.4f}/{D4A10[2]:.4f} s，<b>中位 {MED4A10_DIFF:.4f} s（−{(1-MED4A10_DIFF/S0['MiniMaxH3Pipeline.diffuse'])*100:.2f}% vs 基线，相对 A9 −{MED4A9_DIFF-MED4A10_DIFF:.3f} s）</b>；md5 与 A9 逐 bit 相同", "✅ 当前最优；仍距目标 +" + f"{MED4A10_DIFF-TARGET:.3f} s；4 卡硬下限 18.900 s 不变"],
], raw=False))
H.append("""<div class="callout green"><b>DiT 除 BSA 外运算拆解（4 卡 A123 trace 窗口 30.92 s，200 层；200 个 DiT kernel 采样）：</b>Big5 MatMul 11.778 s（qkv 3.637 / gate_up 4.529 / down 2.473 / out_proj 1.132，~96–99% 峰值，理论下限 12.352 s，仅 ≤0.4 s 空间）；gate_compress MatMul 1.412 s（stream49，与 AllToAll 重叠并填补 main 气泡 1.262 s）；BSA 12.934 s（A5 后约 10.6–11.1 s）；Vector+gather/routing 3.274 s（Transpose 0.581；Norm/gate 融合 0.667；TopK 0.308；pooling Cast 0.248+ReduceSum 0.165；Gather/IndexSelect 0.200；RoPE 0.184；SwiGlu 0.145；Concat 0.125；Slice/Contiguous 0.220；Add/Mul/Muls ~0.18；Index/AsStrided/TensorMove ~0.15）；BMM 0.228 s（routing scores 400 次）；AllToAll sum 2.485 s（暴露 1.229 s）；AllGather 2.014 s（87.5% 重叠，nonoverlap 0.204 s）；残余气泡 1.830 s。可融合优化估算：gather+transpose+pooling 融合 −0.5~0.6 s、norm/rope 融合 −0.2~0.4 s、split/combine 融合 −0.1 s、输出 a2a 微批流水 −0.3~0.5 s；但即使全部归零，4 卡 MatMul+BSA 硬下限仍为 18.900 s > 16.2179 s。</div>""")

# ---------------- Bound ----------------
H.append('<section id="bound"><h2>9. 物理下限与目标差距（关键结论）</h2>')
H.append(f'''<div class="callout red"><b>约束更新（2026-12-17）：只能使用后 4 卡（device 4–7）。</b><br>
可用设备数回到 4 卡（SP=4），因此 8 卡 SP=8 的 16.087 s 结果不可用于交付；在其余约束不变时，4 卡硬 FLOP 下限 {FLOOR4:.3f} s 已高于目标 {TARGET:.3f} s（超出 {FLOOR4-TARGET:.3f} s），DiT −50% 不可达。若接受现实目标，4 卡上 A1/A2/A3 等调用侧优化的合理预期约为 27.8–29.3 s（相对 32.436 s 约 −10%~−14%）；若必须达到 −50%，必须放宽至少一项约束（增加卡数、减步数、降低稀疏率、量化或允许 BSA 自定义算子/厂商 kernel 优化）。</div>''')
H.append(svg_lower_bound())
H.append(f'''<div class="callout red"><b>不可达证明（4 卡 SP=4）：</b><br>
MatMul FLOPs：Big5 合计 {MMA["big5_total_flops"]/1e15:.3f} PFLOP ÷ 峰值 {MMA["peak_tflops_est"]:.1f} TF/卡 = <b>{MMA["big5_theoretical_min_s"]:.3f} s</b>；<br>
BSA 有效 FLOPs：每卡每 call 12.318 TFLOP × 200 calls = 2.4636 PFLOP ÷ {BSA["peak_tflops"]:.1f} TF/卡 = <b>{BSA["theoretical_min_s"]:.3f} s</b>；<br>
硬下限合计 = <b>{FLOOR4:.3f} s &gt; 目标 {TARGET:.3f} s</b>（超出 {FLOOR4-TARGET:.3f} s，需额外 {(FLOOR4/TARGET-1)*100:.1f}% 算力吞吐）。这里甚至还未计入 Vector 3.5 s、BMM 0.23 s、AllToAll/AllGather、host 开销与任何气泡；真实可达时间必然 &gt; 18.900 s。<br>
<b>因此 4 卡上无论怎样做运行时优化（通信隐藏、融合、去同步、调优），都不可能达到 DiT −50%。</b></div>''')
H.append(f'''<div class="callout blue"><b>8 卡 SP=8 的物理下限与实测：</b>56 attention heads / 8 ranks = 7 heads/rank（精确整除，无 padding）；每卡 local rows 27,408→13,704；MatMul/BSA 每卡 FLOPs 均减半 → 硬下限 <b>{FLOOR8:.3f} s</b>（MatMul {MMA["big5_theoretical_min_s"]/2:.3f} + BSA {BSA["theoretical_min_s"]/2:.3f}），相对基线理论最大 −70.9%。<b>E0 实测：headers 中位 DiT {MED8_DIFF:.3f} s（−{(1-MED8_DIFF/S0["MiniMaxH3Pipeline.diffuse"])*100:.2f}%）；叠加 A1+A2+A3-fill 后中位 {MEDOPT_DIFF:.3f} s（−{(1-MEDOPT_DIFF/S0["MiniMaxH3Pipeline.diffuse"])*100:.2f}%，低于目标 {TARGET:.3f} s 共 {TARGET-MEDOPT_DIFF:.3f} s）。</b></div>''')
rows = [
 ["基线实测（4 卡）", f'{S0["MiniMaxH3Pipeline.diffuse"]:.3f}', "—", "header diffuse；设备窗口 32.515"],
 ["目标（−50%）", f'{TARGET:.3f}', "−50.0%", "约束不变"],
 ["4 卡物理下限（仅 MatMul+BSA）", f'{FLOOR4:.3f}', f'−{(1-FLOOR4/S0["MiniMaxH3Pipeline.diffuse"])*100:.1f}%', "理论极限，不含向量/通信/气泡"],
 ["4 卡 +A1+A2+A3-fill 实测（仅后 4 卡，3 次中位）", f'{MED4A_DIFF:.3f}', f'−{(1-MED4A_DIFF/S0["MiniMaxH3Pipeline.diffuse"])*100:.2f}%', f'3 次 {D4A[0]:.3f}/{D4A[1]:.3f}/{D4A[2]:.3f} s；md5 与基线相同；仍距目标 +{MED4A_DIFF-TARGET:.3f} s'],
 ["4 卡 +A1+A2+A3-fill+A4-topk 实测（仅后 4 卡，3 次中位）", f'{MED4B_DIFF:.3f}', f'−{(1-MED4B_DIFF/S0["MiniMaxH3Pipeline.diffuse"])*100:.2f}%', f'3 次 {D4B[0]:.3f}/{D4B[1]:.3f}/{D4B[2]:.3f} s；md5 与基线相同；仍距目标 +{MED4B_DIFF-TARGET:.3f} s'],
 ["4 卡 +A5 BSA pair-split 实测（仅后 4 卡，3 次中位）", f'{MED4P_DIFF:.3f}', f'−{(1-MED4P_DIFF/S0["MiniMaxH3Pipeline.diffuse"])*100:.2f}%', f'3 次 {D4P[0]:.3f}/{D4P[1]:.3f}/{D4P[2]:.3f} s；BSA 拆分官方 [128,64]+[64,64]+LSE；仍距目标 +{MED4P_DIFF-TARGET:.3f} s'],
["4 卡 +A6 融合 layout 实测（仅后 4 卡，3 次中位）", f'{MED4F_DIFF:.3f}', f'−{(1-MED4F_DIFF/S0["MiniMaxH3Pipeline.diffuse"])*100:.2f}%', f'3 次 {D4F[0]:.3f}/{D4F[1]:.3f}/{D4F[2]:.3f} s；token-block 预排+单 pass transpose/pad/pool；md5 与 A5 相同'],
["4 卡 +A7/A8/A9/A10 实测（仅后 4 卡，3 次中位，当前最优）", f'{MED4A10_DIFF:.3f}', f'−{(1-MED4A10_DIFF/S0["MiniMaxH3Pipeline.diffuse"])*100:.2f}%', f'3 次 {D4A10[0]:.3f}/{D4A10[1]:.3f}/{D4A10[2]:.3f} s；融合 QK norm+RoPE、mask split、gate AllToAll 重叠、gate residual 融合；仍距目标 +{MED4A10_DIFF-TARGET:.3f} s'],
 ["4 卡优化估算（不含 B1，全部软件方向）", "27.8–30.5", "−6% ~ −14%", "A1–A6/A8 保守；激进 ~27.5–28.1"],
 ["4 卡 + 厂商 BSA（8.0–6.55 s）估算", "21.7–25.2", "−22% ~ −33%", "仍无法到 16.2 s；物理下限 18.9 s"],
 ["8 卡 SP=8 实测（E0，3 次 header，中位；仅参考，不满足仅后 4 卡约束）", f'{MED8_DIFF:.3f}', f'−{(1-MED8_DIFF/S0["MiniMaxH3Pipeline.diffuse"])*100:.1f}%', f'3 次 {D8[0]:.3f}/{D8[1]:.3f}/{D8[2]:.3f} s；设备窗口 {WIN8["dit_span"]:.3f} s（−{(1-WIN8["dit_span"]/WIN["dit_span"])*100:.1f}%）；距目标 +{MED8_DIFF-TARGET:.3f} s'],
 ["8 卡 SP=8 + A1+A2+A3-fill 实测（3 次中位；仅参考，不满足仅后 4 卡约束）", f'{MEDOPT_DIFF:.3f}', f'−{(1-MEDOPT_DIFF/S0["MiniMaxH3Pipeline.diffuse"])*100:.2f}%', f'3 次 {DOPT[0]:.3f}/{DOPT[1]:.3f}/{DOPT[2]:.3f} s 全部 ≤{TARGET:.3f} s；profiled 窗口 {WIN_OPT["dit_span"]:.3f} s；md5 不变'],
 ["8 卡 SP=8 物理下限（仅参考）", f'{FLOOR8:.3f}', f'−{(1-FLOOR8/S0["MiniMaxH3Pipeline.diffuse"])*100:.1f}%', "仅 MatMul+BSA，理论极限"],
]
H.append(table(["场景","DiT s","相对 baseline","说明"], rows, numeric_cols=[1,2]))
H.append('</section>')

# ---------------- SP=8 ----------------
H.append('<section id="sp8"><h2>10. 8 卡 Ulysses SP=8 方案（⚠ 不满足 2026-12-17 新增的“仅后 4 卡”约束，仅作 profiling 与优化机制参考）</h2>')
H.append(f'''<div class="grid2"><div>
<h4>为什么 SP=8 能成立</h4>
<ul class="small">
<li>模型配置：<code>num_attention_heads=56</code>，<code>attention_head_dim=128</code>，50 层；SP=4 时每卡 14 heads（BSA 输入 <code>[1,14,115840,128]</code>），SP=8 时 <b>7 heads/卡</b>、整除无额外 padding。</li>
<li>Ulysses 重排：每个 rank 本地 rows 27,408 → 13,704；QKV/Gate/MLP 的 MatMul 沿 M 维减半；所有 local-token 向量算子（norms/RoPE/SwiGLU/QK 等）也近似减半。</li>
<li>BSA：global seq 109,599→pad 115,840 不变，但每卡 heads 14→7 → FLOPs/卡 减半至 6.159 TFLOP/call；按当前 195.7 TF 有效算力估计 ~31.5 ms/call × 200 = <b>~6.3 s</b>（若 kernel 效率随 7 heads 下降需实测）。</li>
<li>AllToAll 数据量/卡减半：每卡 pre 张量 [13704,56,128]→send 7/8 份额；按带宽受限估算单次 2.18→1.3–1.8 ms，5 次/层总 1.3–1.8 s（当前 2.47 s）；但 8 卡 HCCL 同步延迟/straggler 可能抵消部分收益。</li>
<li>DLO：权重总量不变，8 rank allgather 每层 payload/rank 仍为完整层权重；当前总 2.014 s（87.5% 与计算重叠，暴露 0.25 s），8 卡时计算窗口减半（~75 ms/层）仍远大于 AG 10 ms/层，理论上可维持高重叠，但需验证 rank 不均衡与 step 起始 gap。</li>
<li>显存：模型 70.1 GB transformer (14 shards) + VAE/文本编码器；单卡 98 GB HBM。当前服务占卡 4–7，需确认卡 0–3 空闲与 HBM 可用；注意 SP=8 进程数/端口范围 <code>HCCL_NPU_SOCKET_PORT_RANGE</code> 与 worker 启动方式。</li>
</ul>
</div><div>
<h4>4 卡实测 vs 8 卡估算（单卡/窗口 s；8 卡实测见 10.1）</h4>
<table><thead><tr><th>项目</th><th class="num">4 卡实测</th><th class="num">8 卡估算</th><th>依据</th></tr></thead><tbody>
<tr><td>Big5 MatMul</td><td class="num">13.043</td><td class="num">~6.52–7.0</td><td>FLOPs 减半；M 13704 效率可能略降</td></tr>
<tr><td>BSA (200 calls)</td><td class="num">12.588</td><td class="num">~6.29–6.8</td><td>7 heads 减半；效率待测</td></tr>
<tr><td>Vector/VSA</td><td class="num">3.507</td><td class="num">~1.8–2.1</td><td>local tokens 与 heads 减半；部分固定开销</td></tr>
<tr><td>BMM</td><td class="num">0.225</td><td class="num">~0.11</td><td>heads 减半</td></tr>
<tr><td>AllToAll（当前暴露）</td><td class="num">2.469</td><td class="num">~1.3–1.8</td><td>带宽/延迟与 8 卡 skew</td></tr>
<tr><td>AllGather</td><td class="num">2.014 (87.5% 重叠)</td><td class="num">~2.0–3.2 (暴露 0.25–0.5)</td><td>权重总量不变；rank 数增加</td></tr>
<tr><td>Enable/bubbles/step</td><td class="num">3.129 气泡 / 0.38 过渡</td><td class="num">~0.5–1.0 暴露</td><td>通信/启动/step 边界</td></tr>
<tr><td><b>DiT 合计（实测/估算）</b></td><td class="num"><b>32.515</b></td><td class="num"><b>实测 16.368；优化目标 15.4–15.9</b></td><td>目标 ≤16.218</td></tr>
<tr><td>硬 FLOP 下限</td><td class="num">18.900</td><td class="num">9.450</td><td>MatMul+BSA</td></tr>
</tbody></table>
</div></div>''')
H.append(f'''<div class="callout amber"><b>约束冲突提示：</b>本节及 10.1–10.3 的 8 卡 SP=8 实测需要 device 0–7，<b>违反 2026-12-17 新增的“仅后 4 卡（device 4–7）”约束</b>，不能作为当前可交付方案。保留该记录仅用于证明 A2/A1/A3-fill 的优化机制、trace 证据与扩展性分析；在仅 4 卡条件下 DiT −50% 物理不可达（见第 9 节）。</div>''')
H.append(f'''<div class="callout blue"><b>执行结果（历史记录，8 卡）：</b>E0 已按此完成并验证 SP=8 的扩展性（见 10.1）；随后 A2（双流隐藏 gate_compress GEMM）、A1（静态 VSA metadata/去 host 同步）与 A3-fill（快速 indexed zero-pad）均已在 8 卡服务上实现并实测，DiT 中位从 {MED8_DIFF:.3f} s 降到 <b>{MEDOPT_DIFF:.3f} s（−{(1-MEDOPT_DIFF/S0["MiniMaxH3Pipeline.diffuse"])*100:.2f}%，3/3 次达标）</b>，见 10.2/10.3。</div>''')
H.append('<h3>10.1 E0 实测验证：8 卡 SP=8 基线（2026-12-16，已完成）</h3>')
H.append(f'''<div class="callout green"><b>E0 结果：</b>在不改任何代码/约束的前提下，仅将并行度从 4 卡 SP=4 改为 8 卡 SP=8（<code>ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7</code>、<code>--num-gpus 8 --usp 8 --ring 1 --text-encoder-tp-size 8 --vae-parallel-mode tile --vae-use-tiling --vae-patch-parallel-size 8</code>），服务约 158 s 就绪。3 次同步 baseline 请求 DiT diffuse = {D8[0]:.3f} / {D8[1]:.3f} / {D8[2]:.3f} s，<b>中位 {MED8_DIFF:.3f} s（相对 4 卡 {S0["MiniMaxH3Pipeline.diffuse"]:.3f} s 为 −{(1-MED8_DIFF/S0["MiniMaxH3Pipeline.diffuse"])*100:.2f}%，距 −50% 目标仅 +{MED8_DIFF-TARGET:.3f} s）</b>；设备 trace 窗口 <b>{WIN8["dit_span"]:.3f} s</b>（相对 4 卡窗口 {WIN["dit_span"]:.3f} s 为 −{(1-WIN8["dit_span"]/WIN["dit_span"])*100:.2f}%）。请求总耗时中位 {MED8_TOT:.3f} s（相对 4 卡 47.018 s 为 −{(1-MED8_TOT/B0["x-inference-time-s"])*100:.1f}%），encode_prompt 与 video VAE decode 也因 8 卡并行显著加快。</div>''')
_enc_m = _med(ENC8); _vvae_m = _med(VVAE8)
_rows8 = [
 ["请求总耗时 header", f'{B0["x-inference-time-s"]:.3f} s', f'{TOT8[0]:.3f} / {TOT8[1]:.3f} / {TOT8[2]:.3f} s（中位 {MED8_TOT:.3f}；−{(1-MED8_TOT/B0["x-inference-time-s"])*100:.1f}%）'],
 ["DiT diffuse（header stage）", f'{S0["MiniMaxH3Pipeline.diffuse"]:.3f} s', f'{D8[0]:.3f} / {D8[1]:.3f} / {D8[2]:.3f} s（中位 {MED8_DIFF:.3f}；−{(1-MED8_DIFF/S0["MiniMaxH3Pipeline.diffuse"])*100:.2f}%）'],
 ["encode_prompt", f'{S0["MiniMaxH3Pipeline.encode_prompt"]:.3f} s', f'{min(ENC8):.3f}–{max(ENC8):.3f} s（中位 {_enc_m:.3f}）'],
 ["video_vae.decode_latent", f'{S0["MiniMaxH3Pipeline.video_vae.decode_latent"]:.3f} s', f'{min(VVAE8):.3f}–{max(VVAE8):.3f} s（中位 {_vvae_m:.3f}）'],
 ["audio_vae.decode_latent", f'{S0["MiniMaxH3Pipeline.audio_vae.decode_latent"]:.3f} s', f'{min(AVAE8):.3f}–{max(AVAE8):.3f} s'],
 ["decode（总）", f'{S0["MiniMaxH3Pipeline.decode"]:.3f} s', f'{min(DEC8):.3f}–{max(DEC8):.3f} s'],
 ["peak memory / mp4 bytes", f'{int(B0["x-peak-memory-mb"])} MB / {int(B0["content-length"]):,}', f'{int(R8[0]["x-peak-memory-mb"])} MB / {int(R8[0]["content-length"]):,}（{int(R8[0]["content-length"])-int(B0["content-length"]):+,} B，−0.21%）'],
]
H.append(table(["指标（header）", "4 卡基线（SP=4）", "8 卡 SP=8 实测（3 次 baseline）"], _rows8, numeric_cols=[]))
_prof8 = A8["headers"]["profiled"]
H.append(f'''<p class="note">8 卡另跑 1 次 profiled 请求（torch profiler，仅 rank0 离线解析）：header 总耗时 {_prof8["x-inference-time-s"]:.3f} s、diffuse {_prof8["x-stage-durations"]["MiniMaxH3Pipeline.diffuse"]:.3f} s（相对 3 次中位 +{_prof8["x-stage-durations"]["MiniMaxH3Pipeline.diffuse"]-MED8_DIFF:.3f} s；总耗时 +{_prof8["x-inference-time-s"]-MED8_TOT:.3f} s）。ffprobe 验证输出规格与 4 卡一致：h264 1344×768 / 24 fps / 362 帧 + AAC 32 kHz 立体声；mp4 字节数 {int(R8[0]["content-length"]):,} vs 4 卡 {int(B0["content-length"]):,}（−0.21%）。同一配置重复请求逐 bit 相同（4 卡 baseline/profiled md5 均为 86e79b00…；8 卡 4 次 md5 均为 a51bd45b…）；<b>SP=4 与 SP=8 之间输出不同</b>（SSIM Y 0.7055 / All 0.7783；抽帧 t=1/5/10/14 s 并排目视构图、人物、场景一致，细节/像素级有差异，音轨规格一致但未做逐样本对比）——该差异可能来自并行切分后的数值路径在 BF16 4 步扩散中的放大，需业务侧确认可接受。</p>''')
_c4 = {x["name"]: x for x in HOST["cann_api_top"]}
_c8 = {x["name"]: x for x in H8["cann_api_top"]}
_rows_dev = [
 ["DiT 设备窗口", f'{WIN["dit_span"]:.3f} s', f'{WIN8["dit_span"]:.3f} s', f'−{(1-WIN8["dit_span"]/WIN["dit_span"])*100:.2f}%'],
 ["Compute busy（Stream 61）", f'{DATA["compute_busy_s"]:.3f} s', f'{A8["compute_busy_s"]:.3f} s', f'−{(1-A8["compute_busy_s"]/DATA["compute_busy_s"])*100:.2f}%'],
 ["气泡合计（窗口占比）", f'{BUB["bubble_total_s"]:.3f} s（{BUB["bubble_pct_of_window"]:.2f}%）', f'{BUB8["bubble_total_s"]:.3f} s（{BUB8["bubble_pct_of_window"]:.2f}%）', f'−{(1-BUB8["bubble_total_s"]/BUB["bubble_total_s"])*100:.1f}%；占比略升（通信未随计算同比例缩短）'],
 [" · AllToAll gap（100% 暴露）", f'{BUB["by_class"]["alltoall"]["sum_ms"]/1e3:.3f} s / 1000 次', f'{BUB8["by_class"]["alltoall"]["sum_ms"]/1e3:.3f} s / 1000 次（p50 {CM8["alltoall"]["p50_ms"]:.3f} / p90 {CM8["alltoall"]["p90_ms"]:.3f} / max {CM8["alltoall"]["max_ms"]:.2f} ms）', f'−{(1-BUB8["by_class"]["alltoall"]["sum_ms"]/BUB["by_class"]["alltoall"]["sum_ms"])*100:.1f}%；仍 0 重叠'],
 [" · AG gap（AG 总计/重叠）", f'{BUB["by_class"]["allgather"]["sum_ms"]/1e3:.3f} s；AG {COMM["allgather"]["sum_s"]:.3f} s / 重叠 {COMM["allgather"]["overlap_compute_s"]/COMM["allgather"]["sum_s"]*100:.1f}%', f'{BUB8["by_class"]["allgather"]["sum_ms"]/1e3:.3f} s；AG {CM8["allgather"]["sum_s"]:.3f} s / 重叠 {CM8["allgather"]["overlap_compute_s"]/CM8["allgather"]["sum_s"]*100:.1f}%', f'AG 暴露 {CM8["allgather"]["nonoverlap_s"]:.3f} s；step 起始 4 个大 gap 17–23 ms'],
 [" · no_comm gap", f'{BUB["by_class"]["no_comm"]["sum_ms"]/1e3:.3f} s / {BUB["by_class"]["no_comm"]["count"]} 个', f'{BUB8["by_class"]["no_comm"]["sum_ms"]/1e3:.3f} s / {BUB8["by_class"]["no_comm"]["count"]} 个', f'step0 首 gap {BUB8["top_gaps"][0]["dur_ms"]:.1f} ms'],
 ["Big5 MatMul（200 次/种）", f'{MMA["big5_sum_s"]:.3f} s（下限 {MMA["big5_theoretical_min_s"]:.3f} s；{MMA["big5_tflops"]:.1f} TF）', f'{M8["big5_sum_s"]:.3f} s（下限 {M8["big5_theoretical_min_s"]:.3f} s；{M8["big5_tflops"]:.1f} TF/卡）', f'−{(1-M8["big5_sum_s"]/MMA["big5_sum_s"])*100:.2f}%（接近 2×）'],
 ["BSA（200 次）", f'{BSA["time_sum_s"]:.3f} s（{BSA["avg_ms"]:.2f} ms/call，{BSA["effective_tflops"]:.1f} TF）', f'{BS8["time_sum_s"]:.3f} s（{BS8["avg_ms"]:.2f} ms/call，{BS8["effective_tflops"]:.1f} TF = {BS8["effective_pct_peak"]:.1f}% 峰值）', f'−{(1-BS8["time_sum_s"]/BSA["time_sum_s"])*100:.2f}%；PMU mac {BS8["pmu"]["aic_mac_ratio"]["mean"]*100:.1f}% / scalar {BS8["pmu"]["aic_scalar_ratio"]["mean"]*100:.1f}% / MTE2 {BS8["pmu"]["aic_mte2_ratio"]["mean"]*100:.1f}% / cube {BS8["pmu"]["cube_utilization(%)"]["mean"]:.1f}%'],
 ["Vector/VSA + BMM", f'{CAT["vector_other"]:.3f} s + {CAT["bmm"]:.3f} s', f'{CAT8["vector_other"]:.3f} s + {CAT8["bmm"]:.3f} s', f'−{(1-CAT8["vector_other"]/CAT["vector_other"])*100:.1f}% / −{(1-CAT8["bmm"]/CAT["bmm"])*100:.1f}%'],
 ["每层 span 均值 / 中位周期", f'{LT["span_avg_ms"]:.2f} / {LT["cycle_median_ms"]:.2f} ms', f'{T8["span_avg_ms"]:.2f} / {T8["cycle_median_ms"]:.2f} ms', f'layer0 冷启动 max {T8["span_max_ms"]:.1f} ms'],
 ["Host sync 等待（累计）", f'{_c4["aclrtSynchronizeStreamWithTimeout"]["total_ms"]/1e3:.2f} s / {_c4["aclrtSynchronizeStreamWithTimeout"]["count"]} 次', f'{_c8["aclrtSynchronizeStreamWithTimeout"]["total_ms"]/1e3:.2f} s / {_c8["aclrtSynchronizeStreamWithTimeout"]["count"]} 次（is_nonzero 400、index_put_ 1232 计数不变，等待随设备减半）', '锁步仍存在，A1/A2 仍必要'],
]
H.append('<h4>8 卡 rank0 设备 trace 拆解（profiled 请求，窗口 0.510–16.877 s）</h4>')
H.append(table(["项目", "4 卡实测（SP=4）", "8 卡 SP=8 实测", "变化 / 说明"], _rows_dev, numeric_cols=[]))
_rows_mm8 = []
for r in M8["big5"]:
    _rows_mm8.append([f'<code>{e(r["label"])}</code>', f'{r["count"]}', f'<code>{e(r["shape"])}</code>', f'{r["sum_s"]:.4f}', f'{r["avg_ms"]:.2f}', f'{r["tflops"]:.1f}', f'{r["cube_util_mean"]:.2f}%'])
H.append('<h4>8 卡 Big5 MatMul 明细（M=13704，FLOPs/卡减半）</h4>')
H.append(table(["层内名称", "次数", "Input Shapes A;B", "总耗时 s", "均值 ms", "实测 TFLOPS/卡", "cube_util"], _rows_mm8, numeric_cols=[1,3,4,5,6], raw=True))
_ph4 = {r["phase"]: r for r in PHAG}
_rows_ph8 = []
for _k, _v in A8["phase_summary"].items():
    _v4 = _ph4[_k]
    _rows_ph8.append([f'<code>{e(_k)}</code>', f'{_v4["wall_ms"]:.2f}', f'{_v["wall_ms_avg"]:.2f}', f'{_v["matmul_big_s"]*1e3/200:.2f}', f'{_v["bsa_s"]*1e3/200:.2f}', f'{_v["vector_other_s"]*1e3/200:.2f}', f'{_v["bmm_s"]*1e3/200:.2f}', f'{_v["alltoall_s"]*1e3/200:.2f}', f'{_v["allgather_s"]*1e3/200:.2f}', f'{_v["idle_s"]*1e3/200:.2f}'])
H.append('<h4>8 卡阶段均值（ms/层，200 层）</h4>')
H.append(table(["phase", "4 卡 wall", "8 卡 wall", "MatMul", "BSA", "Vector", "BMM", "AllToAll", "AG(sum)", "Idle"], _rows_ph8, numeric_cols=range(1,10), raw=True))
_vsa8 = A8["phase_summary"]["gate_proj_alltoall_vsa_prep"]["vector_other_s"] + A8["phase_summary"]["post_bsa_compress_out_alltoall"]["vector_other_s"]
_gate8 = M8["big5"][3]["sum_s"]
H.append(f'''<div class="callout amber"><b>E0 时点的差距与后续路线（随后已在 10.2 解决达标）：</b>8 卡实测 header 中位 {MED8_DIFF:.3f} s 距目标 {TARGET:.3f} s 仅差 <b>{MED8_DIFF-TARGET:.3f} s（{(MED8_DIFF/TARGET-1)*100:.2f}%）</b>，设备窗口 {WIN8["dit_span"]:.3f} s 距目标 {WIN8["dit_span"]-TARGET:.3f} s。也就是只需再削减约 0.3 s（≈1.8%）即可达标。剩余空间：① 气泡 {BUB8["bubble_total_s"]:.3f} s 中 AllToAll {BUB8["by_class"]["alltoall"]["sum_ms"]/1e3:.3f} s 仍 100% 暴露（1000 次，p50 {CM8["alltoall"]["p50_ms"]:.3f} ms），A1 去 host 同步后 A2 可把 gate_compress GEMM {_gate8:.3f} s（{_gate8*1e3/200:.2f} ms/层）与 q/k/v AllToAll 重叠、gate AllToAll 与 VSA prep（{A8["phase_summary"]["gate_proj_alltoall_vsa_prep"]["wall_ms_avg"]:.2f} ms/层）重叠，预计再省 0.6–1.0 s；② step 起始 AG gap 4 个共 ~0.08 s + step0 起始 {BUB8["top_gaps"][0]["dur_ms"]:.1f} ms no_comm gap，A4/A1 可省 ~0.1 s；③ VSA 调用侧 vector {_vsa8:.3f} s + BMM {CAT8["bmm"]:.3f} s，A3 低风险可省 0.3–0.45 s。仅需任一项（A1/A3）即可越过 −50%，A1+A2 预计到 15.4–15.9 s（−51%~−53%）。</div>''')
H.append(f'''<p class="note"><b>与 4 卡结论的关系：</b>4 卡 SP=4 仍受限于硬 FLOP 下限 {FLOOR4:.3f} s &gt; 目标 {TARGET:.3f} s，无法通过任何软件优化达标；8 卡 SP=8 物理下限 {FLOOR8:.3f} s，E0 实测 {MED8_DIFF:.3f} s（−{(1-MED8_DIFF/S0["MiniMaxH3Pipeline.diffuse"])*100:.2f}%），叠加 A1+A2+A3-fill 后达到 <b>{MEDOPT_DIFF:.3f} s（−{(1-MEDOPT_DIFF/S0["MiniMaxH3Pipeline.diffuse"])*100:.2f}%）</b>，且未改变 4 步、未改稀疏率 0.9/BF16 不量化/未安装 BSA 自定义算子。故满足约束的可交付路径确定为：<b>8 卡 SP=8 + A1/A2/A3-fill</b>；SP=4 与 SP=8 的输出像素级差异（SSIM Y 0.7055）仍需业务侧确认。</p>''')
_opt_gate_stream = COMP_OPT["streams"]["49"]
_opt_main_stream = COMP_OPT["streams"]["61"]
_rows_chain = []
for _lab, _runs, _diffs_ in [
    ("E0 基线（无代码改动）", R8, D8),
    ("+A2 overlap（gate GEMM 专用流）", R2, D2),
    ("+A1 静态 VSA metadata / 去 host sync", R12, D12),
    ("+A3-fill indexed zero-pad (最终)", ROP, DOPT),
]:
    _med_d = _med(_diffs_)
    _tots_ = _tots(_runs)
    _rows_chain.append([
        _lab,
        " / ".join(f'{x:.4f}' for x in _diffs_),
        f'{_med_d:.4f}',
        f'−{(1-_med_d/S0["MiniMaxH3Pipeline.diffuse"])*100:.2f}%',
        f'{_med_d-TARGET:+.4f}',
        f'{_med(_tots_):.3f}',
        f'{int(_runs[0]["x-peak-memory-mb"])}',
        f'{int(_runs[0]["content-length"]):,}',
        'a51bd45b…',
    ])
H.append('<h3 id="optres">10.2 A1+A2+A3-fill 实现与实测：8 卡 SP=8 达成 DiT −50%（2026-12-16；⚠ 不满足仅后 4 卡新约束，仅作参考）</h3>')
H.append(f'''<div class="callout green"><b>最终结果：</b>3 次 f360 同步请求 DiT diffuse = <b>{DOPT[0]:.4f} / {DOPT[1]:.4f} / {DOPT[2]:.4f} s</b>，中位 <b>{MEDOPT_DIFF:.4f} s</b>，相对 4 卡基线 {S0["MiniMaxH3Pipeline.diffuse"]:.4f} s 为 <b>−{(1-MEDOPT_DIFF/S0["MiniMaxH3Pipeline.diffuse"])*100:.2f}%</b>，低于目标 {TARGET:.4f} s 共 <b>{TARGET-MEDOPT_DIFF:.4f} s</b>，且 3/3 次均 ≤ 目标。请求总耗时中位 {MEDOPT_TOT:.3f} s，峰值显存 {int(ROP[0]["x-peak-memory-mb"])} MB，mp4 {int(ROP[0]["content-length"]):,} B；所有 A2/A12/A123 及 profiled 输出 md5 均为 <code>a51bd45bc47cb84ce3598081f0d475d3</code>，与 E0 逐 bit 相同。约束复核：4 步、sparsity 0.9（路由 1810 blocks / topk 179 / tile=64 与 E0 一致）、BF16 不量化、仅使用官方 mindiesd BSA（无自定义 BSA 算子）。<b>⚠ 但该结果使用 device 0–7，不满足 2026-12-17 新增的“仅后 4 卡（device 4–7）”约束，不能作为当前交付结论。</b></div>''')
H.append(table(["配置", "DiT diffuse 3 次 (s)", "中位 (s)", "相对 4 卡基线", "距目标 s（负=达标）", "请求总耗时中位 (s)", "峰值显存 MB", "content-length B", "输出 md5 前 8 位"], _rows_chain, numeric_cols=[]))
H.append(table(["优化", "修改文件", "实现机制（不改数学/步数/稀疏率/精度）", "实测证据"], [
["A2 双流重叠 gate GEMM", "<code>minimax_h3_blocks.py</code><br><code>ulysses.py</code>",
 "qkv 投影/归一化/RoPE 后在<b>专用 <code>torch.npu.Stream</code></b> 上执行 <code>to_gate_compress(x)</code>（与 q/k/v 的 Ulysses AllToAll 并行）；主 stream 记录 ready event 供 aux stream 等待，aux stream 记录 done event，在 gate AllToAll 前由 <code>ulysses.py</code> 等待；<code>gate_compress.record_stream(cur_stream)</code> 保生命周期。环境变量 <code>FASTH3_OVERLAP_GATE=1</code> 默认开启，异常自动回退主 stream。",
 f"优化 trace 中专用 Stream 49 共 200 次 gate MatMul = {_opt_gate_stream['busy_s']:.3f} s（{_opt_gate_stream['busy_s']*1e3/200:.2f} ms/层，{_opt_gate_stream['kernel_sum_s']:.3f} s kernel 和）；AllToAll 1000 次 {COMM_OPT['alltoall']['sum_s']:.3f} s 中 <b>{COMM_OPT['alltoall']['overlap_all_compute_s']:.3f} s（{COMM_OPT['alltoall']['overlap_all_compute_s']/COMM_OPT['alltoall']['sum_s']*100:.1f}%）与计算重叠</b>（E0 为 0）。"],
["A1 静态 VSA tile64 metadata + 去 host 同步", "<code>fastvideo_h3.py</code>",
 "新增 <code>_get_h3_npu_tile64_indices</code>（<code>lru_cache</code>）按几何缓存 <code>full_index</code>/<code>pad_idx</code>/<code>sizes_f</code>；去除每层 <code>pad_mask.any()</code> / <code>empty_rows.any()</code> 两个 host 同步；<code>_build_h3_region_block_map</code> 直接输出 int8 并移除 bool→int8 Cast；pair_pad 末行静态置 block0。保留非 tile64 回退路径。",
 f"host trace：<code>aten::is_nonzero</code> 400→<b>0</b>；<code>aten::item</code> 1747→<b>548</b>；<code>aten::index_put_</code> 1232 次 6.26 s→832 次 <b>0.078 s</b>；<code>aclrtSynchronizeStream*</code> 1376→<b>239</b>（剩余主要为启动期 aclnnNonzero 64 次 6.28 s）。profile 设备窗口可见性改善。"],
["A3-fill 快速 indexed zero-pad", "<code>fastvideo_h3.py</code>",
 "将 4 处 <code>tiled.index_fill_(1, pad_idx, 0)</code> 替换为 <code>tiled[:, pad_idx] = 0</code>（q/k/v/gate 各 1 处，共 800 次/请求）；微基准单次 0.5202→0.2405 ms。",
 f"相对 A1+A2 中位再降 {MED12_DIFF-MEDOPT_DIFF:.4f} s（{MED12_DIFF:.4f}→{MEDOPT_DIFF:.4f} s），理论 ~0.2 s/200 层；输出逐 bit 不变。"],
], raw=True))
_opt_host_p = {x["name"]: x for x in HOST_OPT["pytorch_api_top"]}
_opt_host_c = {x["name"]: x for x in HOST_OPT["cann_api_top"]}
E0_sync = {x["name"]: x for x in HOST["cann_api_top"]}.get("aclrtSynchronizeStreamWithTimeout", {})
OPT_sync = _opt_host_c.get("aclrtSynchronizeStream", {})
_rows_opt_trace = [
 ["DiT 设备窗口", f'{WIN8["dit_span"]:.3f} s', f'{WIN_OPT["dit_span"]:.3f} s', f'−{WIN8["dit_span"]-WIN_OPT["dit_span"]:.3f} s（−{(1-WIN_OPT["dit_span"]/WIN8["dit_span"])*100:.2f}%）'],
 ["step 时长（4 个）", " / ".join(f'{x["dur"]:.3f}' for x in WIN8["steps"]) + " s", " / ".join(f'{x["dur"]:.3f}' for x in WIN_OPT["steps"]) + " s", f'step1–3 ≈ {WIN_OPT["steps"][1]["dur"]:.2f} s（E0 {WIN8["steps"][1]["dur"]:.2f} s）'],
 ["compute busy（全计算流并集）", f'{A8["compute_busy_s"]:.3f} s（Stream 61）', f'{COMP_OPT["all_compute_busy_s"]:.3f} s（Stream 61+49）；主 stream 仅 {COMP_OPT["main_stream_busy_s"]:.3f} s', f'主 stream −{A8["compute_busy_s"]-COMP_OPT["main_stream_busy_s"]:.3f} s；aux gate {_opt_gate_stream["busy_s"]:.3f} s 与主 stream 并行'],
 ["气泡（全计算流并集之外）", f'{BUB8["bubble_total_s"]:.3f} s（{BUB8["bubble_pct_of_window"]:.2f}%）', f'{COMP_OPT["all_compute_bubble_s"]:.3f} s（{COMP_OPT["all_compute_bubble_pct"]:.2f}%）', f'−{BUB8["bubble_total_s"]-COMP_OPT["all_compute_bubble_s"]:.3f} s（−{(1-COMP_OPT["all_compute_bubble_s"]/BUB8["bubble_total_s"])*100:.1f}%）'],
 ["AllToAll（1000 次）", f'sum {CM8["alltoall"]["sum_s"]:.3f} s / overlap 0', f'sum {COMM_OPT["alltoall"]["sum_s"]:.3f} s / overlap {COMM_OPT["alltoall"]["overlap_all_compute_s"]:.3f} s ({COMM_OPT["alltoall"]["overlap_all_compute_s"]/COMM_OPT["alltoall"]["sum_s"]*100:.1f}%)', f'nonoverlap {CM8["alltoall"]["nonoverlap_s"]:.3f}→{COMM_OPT["alltoall"]["nonoverlap_all_compute_s"]:.3f} s；p50 {CM8["alltoall"]["p50_ms"]:.3f}→{COMM_OPT["alltoall"]["p50_ms"]:.3f} ms'],
 ["AllGather（4432 次）", f'sum {CM8["allgather"]["sum_s"]:.3f} s / overlap {CM8["allgather"]["overlap_compute_s"]:.3f} s ({CM8["allgather"]["overlap_compute_s"]/CM8["allgather"]["sum_s"]*100:.1f}%)', f'sum {COMM_OPT["allgather"]["sum_s"]:.3f} s / overlap {COMM_OPT["allgather"]["overlap_all_compute_s"]:.3f} s ({COMM_OPT["allgather"]["overlap_all_compute_s"]/COMM_OPT["allgather"]["sum_s"]*100:.1f}%)', f'nonoverlap {CM8["allgather"]["nonoverlap_s"]:.3f}→{COMM_OPT["allgather"]["nonoverlap_all_compute_s"]:.3f} s（run 间方差）'],
 ["gate_compress GEMM", f'{M8["big5"][3]["sum_s"]:.3f} s（主 stream，200 次）', f'{_opt_gate_stream["busy_s"]:.3f} s（aux Stream 49，200 次）', f'独立成流后可被 AllToAll 隐藏 ~{COMM_OPT["alltoall"]["overlap_all_compute_s"]/_opt_gate_stream["busy_s"]*100:.0f}% gate GEMM 时长'],
 ["BSA（200 次）", f'{BS8["time_sum_s"]:.3f} s（{BS8["avg_ms"]:.2f} ms/call）', f'{BS_OPT["sum_s"]:.3f} s（{BS_OPT["avg_ms"]:.2f} ms/call）', f'profiled run 波动 +{(BS_OPT["sum_s"]/BS8["time_sum_s"]-1)*100:.1f}%（非优化回退；header 中位数仍达标）'],
 ["Big5 MatMul（200 次/种）", f'{M8["big5_sum_s"]:.3f} s（含 gate 0.623 s）', f'{M_OPT["big5_sum_s"]:.3f} s（含 aux gate 0.720 s）', f'主 stream 4 项 {M8["big5_sum_s"]-M8["big5"][3]["sum_s"]:.3f}→{M_OPT["big5_sum_s"]-_opt_gate_stream["busy_s"]:.3f} s（profiled run 波动 +1.6%）'],
 ["Host 同步指标", f'is_nonzero 400 / item 1747 / index_put_ 1232 (6.26 s) / sync 1376', f'is_nonzero 0 / item 548 / index_put_ 832 (0.078 s) / sync 239', '逐层 host-device 锁步基本消除；剩余 sync 为启动期 aclnnNonzero'],
]
H.append('<h3>10.3 优化后 profiler trace 复核（rank0，profiled 请求）</h3>')
H.append(f'''<p class="note">对 A1+A2+A3-fill 服务调用 <code>/start_profile</code> → f360 同步请求 → <code>/stop_profile</code>，仅 rank0 离线 <code>analyse()</code>；profiled header：总耗时 {OPTP["x-inference-time-s"]:.3f} s、diffuse {OPTP_DIFF:.4f} s（相对最终 3 次中位 +{OPTP_DIFF-MEDOPT_DIFF:.3f} s 的 profiler/run 开销），输出 md5 仍为 <code>a51bd45b…</code>。规范解析脚本 <code>analysis/analyze_v1_8card_optimized.py</code> → <code>analysis/8card_optimized/analysis_results.json</code>。</p>''')
H.append(table(["项目", "E0 基线 rank0 trace", "A1+A2+A3-fill rank0 trace", "变化 / 说明"], _rows_opt_trace, numeric_cols=[]))
H.append(f'''<div class="callout blue"><b>trace 解读注意：</b>本次 profiled run 中 BSA 与 MatMul 内核本身比 E0 profiled run 慢约 1.5–4.7%（同一模型/输入/4 步/稀疏率不变，属运行波动/并发资源争用），但总窗口仍缩短 {WIN8["dit_span"]-WIN_OPT["dit_span"]:.3f} s、气泡减少 {BUB8["bubble_total_s"]-COMP_OPT["all_compute_bubble_s"]:.3f} s；说明优化收益来自 AllToAll 与 gate GEMM 重叠及 host 同步消除，而非内核变快。验收仍以非 profiled 3 次 header 中位 {MEDOPT_DIFF:.4f} s 为准。</div>''')
H.append(table(["残余优化方向（未实现）", "8 卡估算收益", "证据与说明"], [
["A4 DLO 预取修复", "−0.10 ~ −0.15 s", f"优化 trace AllGather 4432 次 {COMM_OPT['allgather']['sum_s']:.3f} s，已 92.7% 重叠，nonoverlap {COMM_OPT['allgather']['nonoverlap_all_compute_s']:.3f} s + step 起始 gap；低风险"],
["A5 QK norm/RoPE/Cat 融合", "−0.05 ~ −0.10 s", "qkv 阶段 vector 随 8 卡减半后收益收窄；需数值回归"],
["A6 MatMul 调优", "−0.05 ~ −0.15 s", "8 卡 Big5 距峰值下限仅 ~0.29 s 空间；profiled run 方差已占相当部分"],
["A7 gate+qkv 合并 GEMM", "≈ −0.20 s", "未实现；需离线合并权重且与 A2 双流隐藏互斥（合并后无独立 gate GEMM 可重叠）"],
["A3 其余调用侧融合（pooling/mask/post-BSA）", "−0.10 ~ −0.20 s", "本次仅完成 A3-fill；pooling 融合、mask 复用、post-BSA Mul+Add 融合需精度回归"],
["A8 输出 AllToAll 微批流水", "−0.30 ~ −0.45 s", f"优化 trace AllToAll 仍剩 {COMM_OPT['alltoall']['nonoverlap_all_compute_s']:.3f} s 暴露（q/k/v+output），微批拆分复杂度高、可能降低 kernel 效率"],
["A2 进一步重叠均衡", "−0.05 ~ −0.15 s", f"gate GEMM {_opt_gate_stream['busy_s']:.3f} s 已隐藏 {COMM_OPT['alltoall']['overlap_all_compute_s']:.3f} s；剩余暴露主要来自 q/k/v 与输出 AllToAll 依赖链"],
["B1 厂商 BSA kernel/配置", "不计入", "受“不安装 BSA 自定义算子”约束；需官方 mindiesd/上游优化"],
], raw=False))
H.append('''<h4>SP=8 部署检查清单（E0 已按此执行）</h4>
<ul class="small">
<li>确认 8 张卡状态（<code>npu-smi info</code>）与 HBM 空闲 ≥ ~25–30 GB/卡（DLO 残留需清理旧 worker）；停止当前 cards 4–7 profiling 服务后再启动，避免 HBM/端口冲突。</li>
<li>确认服务并行度传参：当前 4 卡通过 <code>--ulysses-degree / SP 配置</code>；需查 README / vllm-omni 启动参数确认 SP=8 写法（<code>ulysses_degree=8</code> 或等价），并设 <code>ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7</code>。</li>
<li>HCCL 端口范围覆盖 8 rank（当前 22000–22999 足够），<code>HCCL_EXEC_TIMEOUT=3600</code>、<code>HCCL_CONNECT_TIMEOUT=7200</code>，spawn worker 方法保持；注意 DLO 权重 allgather 在 8 rank 可能首次启动较慢。</li>
<li>先跑 1 次 warmup 请求再记录 3 次同步请求；使用相同官方 T2VA prompt、seed、360 帧请求；保存 headers、output mp4（byte size/hash 允许非确定 kernel 微小差异，需做视觉/音频抽检与 baseline 对比）。</li>
<li>若启用 profiler，4/8 rank trace 体积翻倍（当前每 rank 679 MB 原始 trace），确保磁盘空间；解析可仅先解析 rank0–1 摘要。</li>
</ul>''')
H.append('</section>')

# ---------------- Validation plan ----------------
H.append('<section id="plan"><h2>11. 推荐实验顺序与验收标准</h2>')
H.append(f'''{table(["阶段","实验","改动范围","测量指标","通过标准","失败回退"], [
["E0 ✅", "8 卡 SP=8 基线（不优化，已完成，见 10.1）", "仅启动配置/并行度", "DiT diffuse、header 总耗时、输出质量", f"实测中位 {MED8_DIFF:.3f} s（−{(1-MED8_DIFF/S0["MiniMaxH3Pipeline.diffuse"])*100:.2f}%），距目标 +{MED8_DIFF-TARGET:.3f} s；规格一致，SP=4/8 间 SSIM Y 0.7055（目视构图/人物/场景一致，像素级有差异，待业务确认）", "已保留 4 卡基线；Phase 1 取证"],
["E1 ✅", "A1 静态 tile64 layout + 去 host sync（已实现，A1+A2 组合实测；仅后 4 卡组合 A1+A2+A3-fill 实测中位 " + f"{MED4A_DIFF:.3f} s" + "，输出 md5 与 4 卡基线相同）", "fastvideo_h3.py 局部；输出逐 bit 比对", "DiT、host is_nonzero/index_put_/sync 计数、kernel_details 窗口", f"is_nonzero 400→0、item 1747→548、index_put_ 6.26 s→0.078 s、sync 1376→239；A1+A2 中位 {MED12_DIFF:.4f} s（距目标 +{MED12_DIFF-TARGET:.4f} s）；输出 md5 与 E0 相同", "tile64 缓存路径与非 64 回退路径并存；异常可回退"],
["E2 ✅", "A2 双流 gate GEMM ∥ q/k/v AllToAll（已实现并实测）", "minimax_h3_blocks.py + ulysses.py；aux NPU Stream/Event", "AllToAll overlap%、DiT、输出 md5", f"A2 中位 {MED2_DIFF:.4f} s（−{MED8_DIFF-MED2_DIFF:.4f} s vs E0）；AllToAll overlap 0→{COMM_OPT['alltoall']['overlap_all_compute_s']/COMM_OPT['alltoall']['sum_s']*100:.1f}%（0.569 s）；输出 md5 与 E0 相同", "FASTH3_OVERLAP_GATE=0 或异常自动回退主 stream；ready/done Event 排序"],
["E3 ✅", "A3-fill 快速 indexed zero-pad（已实现并实测）；其余 A3 融合未做", "fastvideo_h3.py 4 处 index_fill_ → x[:, pad_idx]=0", "DiT、输出逐 bit、微基准", f"最终 A1+A2+A3 中位 {MEDOPT_DIFF:.4f} s（−{(1-MEDOPT_DIFF/S0["MiniMaxH3Pipeline.diffuse"])*100:.2f}%，3/3 达标）；A3-fill 相对 A12 −{MED12_DIFF-MEDOPT_DIFF:.4f} s；输出 md5 与 E0 相同", "保持 tensor index 赋值；pooling/mask/post-BSA 融合后续分步提交"],
["E4", "A4 DLO 预取修复 + warmup", "offloader distributed_layerwise_backend", "step 起始 gap、AG nonoverlap、DiT", "4 个 step 起始 gap 合计从 0.155→<0.05 s；输出一致", "回退调度改动"],
["E5", "A5/A6 QK 融合 / MatMul 调优", "attention norm/rope 路径、matmul tile 调参", "qkv 阶段 vector、Big5 cube/TF、DiT", "qkv vector 降 ≥20%；Big5 不降精度，DiT 小降；输出一致", "逐项回退"],
["E6", "A7 gate+qkv 合并（仅当 E2 未达预期）", "离线权重合并 + 加载/模型映射", "Big5、DiT、输出一致性", "省 ≥0.35 s 且输出一致；注意与 A2 互斥", "保留原权重路径"],
["E7", "B1 厂商 BSA 版本/配置评估", "mindiesd 官方镜像/参数（不自研算子）", "BSA PMU、有效 TF、DiT", "在质量/稀疏率不变前提下 BSA 时间下降", "保持当前 mindiesd 3.3.0；该依赖不可控"],
], raw=False)}''')
H.append(f'''<div class="callout amber"><b>验收口径：</b>“DiT 阶段耗时”以同步接口 <code>x-stage-durations</code> 的 <code>MiniMaxH3Pipeline.diffuse</code> 为准（baseline {S0["MiniMaxH3Pipeline.diffuse"]:.3f} s；目标 ≤ {TARGET:.3f} s）；同时报告中位数≥3 次请求、方差、峰值显存与输出 mp4 大小/抽检。设备 trace 窗口（4 卡 {WIN["dit_span"]:.3f} s、8 卡 {WIN8["dit_span"]:.3f} s）与 header diffuse 差值：4 卡 baseline 32.436 vs 窗口 32.515（窗口 +0.079 s；profiled header 32.687 含 host 尾差 +0.172 s）；8 卡 baseline 中位 {MED8_DIFF:.3f} vs 窗口 {WIN8["dit_span"]:.3f}（+{MED8_DIFF-WIN8["dit_span"]:.3f} s；profiled header 16.596 含 profiler 开销与尾差 +{A8["headers"]["profiled"]["x-stage-durations"]["MiniMaxH3Pipeline.diffuse"]-WIN8["dit_span"]:.3f} s）；8 卡优化后 3 次中位 <b>{MEDOPT_DIFF:.4f} s</b> vs profiled 窗口 {WIN_OPT["dit_span"]:.3f}（profiled header {OPTP_DIFF:.4f}）。验收以 header 为主、trace 解释原因为辅。</div>''')
H.append('</section>')

# ---------------- Appendix ----------------
H.append('<section id="appendix"><h2>12. 复现、证据文件与方法学备注</h2>')
H.append(f'''<h3>12.1 复现命令</h3>
<pre># 解析与分析（会读取 4 rank 的 kernel_details.csv，约 50 s）
cd /mnt/nvme3n1/w00889129/H3-case/profiling_20261216/analysis
python3 analyze_v1_profile.py          # 4 卡：生成 analysis_results.json + 6 个 CSV
python3 analyze_v1_8card.py            # 8 卡 E0 rank0：生成 8card/analysis_results.json + 6 个 CSV（需先 analyse rank0 trace）
python3 analyze_v1_8card_optimized.py  # 8 卡 A1+A2+A3-fill rank0：生成 8card_optimized/analysis_results.json 等（自动取最新 NRE 目录）
python3 build_report.py                # 生成 ../profiling_report.html（合并 4 卡、8 卡 E0 与优化实测）

# profiler trace 离线解析（若需重解析某个 rank；每 rank 约 115 s）
# python3 -c "from torch_npu.profiler.profiler import analyse; analyse('&lt;rank_trace_dir&gt;')"
</pre>
<h3>12.2 产物清单</h3>
<table><thead><tr><th>路径</th><th>说明</th></tr></thead><tbody>
<tr><td><code>profiling_20261216/profiling_report.html</code></td><td>本单文件离线报告（内联 CSS/SVG，无外链）</td></tr>
<tr><td><code>profiling_20261216/analysis/analyze_v1_profile.py</code></td><td>可复现分析脚本（rank0 详细 + rank1–3 汇总 + host sqlite）</td></tr>
<tr><td><code>profiling_20261216/analysis/build_report.py</code></td><td>HTML 报告生成脚本</td></tr>
<tr><td><code>profiling_20261216/analysis/analysis_results.json</code></td><td>全部结构化指标（含 headers、window、steps、phase、matmul、bsa、comm、host、rank summaries）</td></tr>
<tr><td><code>per_layer_times.csv / phase_summary.csv / phase_aggregate.csv / dit_op_breakdown.csv / matmul_shapes.csv / bubbles_top.csv</code></td><td>逐层、逐阶段、逐算子、MatMul 形状、气泡明细</td></tr>
<tr><td><code>profiling_20261216/traces/diffusion_rank{{0..3}}/NRE-*/ASCEND_PROFILER_OUTPUT/</code></td><td>4 rank 解析后的 kernel_details.csv、DB、op_statistic、step_trace 等</td></tr>
<tr><td><code>profiling_20261216/headers/v1_t2va_f360_{{baseline,profiled}}.hdr</code></td><td>同步请求响应头（stage durations、peak memory、size）</td></tr>
<tr><td><code>profiling_20261216/analysis/analyze_v1_8card.py + 8card/</code></td><td>8 卡 E0 分析脚本与 rank0 结果（analysis_results.json + 6 CSV + log）</td></tr>
<tr><td><code>profiling_20261216/analysis/analyze_v1_8card_optimized.py + 8card_optimized/</code></td><td>8 卡 A1+A2+A3-fill 分析脚本与 rank0 结果（含 Stream 49/61、AllToAll overlap、host sync 对比）</td></tr>
<tr><td><code>profiling_20261216/headers/v1_t2va_f360_8card_*.hdr</code></td><td>8 卡 E0 响应头（run1–3、profiled、warmup）、A2/A1+A2/A1+A2+A3 各 3 次、warmup 与优化 profiled 响应头</td></tr>
<tr><td><code>profiling_20261216/headers/v1_t2va_f360_4card_a123_run{1,2,3}.hdr</code></td><td>仅后 4 卡（device 4–7）A1+A2+A3-fill 实测响应头（3 次 f360，中位 DiT 31.6141 s，md5 与 4 卡基线相同）</td></tr>
<tr><td><code>profiling_20261216/logs/omni_service_v1_4card_a123.log</code></td><td>仅后 4 卡 A1+A2+A3-fill 服务日志（warmup + 3 次 f360 请求）</td></tr>
<tr><td><code>profiling_20261216/optimizations/</code></td><td>A2/A1/A3-fill 源码备份、补丁 diff 与说明（sha256 见 manifest）</td></tr>
<tr><td><code>profiling_20261216/logs/omni_service_v1_8card_a123.log</code></td><td>A1+A2+A3-fill 服务日志（含 f360 请求、profiler start/stop）</td></tr>
<tr><td><code>profiling_20261216/run_v1_8card.sh / traces8/</code></td><td>8 卡服务启动脚本（cards 0–7、usp 8、port 9100）与 rank0 解析输出（3.6 GB trace 不入库）</td></tr>
<tr><td><code>profiling_20261216/run_v1_profiled.sh / run_t2va.sh / inputs/ outputs/ logs/</code></td><td>4 卡服务启动、请求复现、输入输出与日志（requests.log 含 4 卡+8 卡请求）</td></tr>
</tbody></table>
<h3>12.3 方法学与修正备注</h3>
<ul class="small">
<li><b>BSA FLOPs 口径修正：</b>必须按 block-pair 同时计入 QK<sup>T</sup> 与 PV，即 <code>4·H·D·pairs·block²</code>（H=14 heads/卡，D=128，pairs=419,554，block=64），得 12.318 TFLOP/call/卡；此前遗漏 PV 项/prefix dense 的 5.11 s 口径已废弃。峰值 376.2 TF/卡由 Big5 实测 TF/cube_util 反推（28 AIC）；若用名义频率略有差异，但同一峰值下 4 卡 MatMul+BSA 下限 {FLOOR4:.3f} s 的结论不变。</li>
<li><b>时间窗口：</b>DiT 窗口由 trace 自动检测为 {WIN["dit_start"]:.4f}–{WIN["dit_end"]:.4f} s（首个 prep kernel 到最后 forward kernel，之后 0.5 s+ 间隙进入 VAE decode）；header diffuse {S0["MiniMaxH3Pipeline.diffuse"]:.3f} s（profiled {SP["MiniMaxH3Pipeline.diffuse"]:.3f} s）包含 host 侧调度/同步尾差，二者差 ≤0.25 s。</li>
<li><b>气泡定义：</b>compute stream（Stream 61）内核区间并集之外的 gap；按 gap 内是否存在 AllToAll/AllGather/HCCL kernel 分类。AllGather gap 中包含非重叠 AG 时间及其前后少量空白；AllToAll 100% 未重叠所以其 gap 与 AllToAll 总时长几乎一致（2.487 vs 2.469 s，差为边界 clip/亚毫秒）。</li>
<li><b>阶段归属：</b>用每层锚点（<code>_rms_norm_indexed_scale_shift_kernel</code> 200 次、5 个 Big5 MatMul shape 各 200 次、BSA 200 次、<code>_indexed_gate_kernel</code> 200 次等）切 10 个 phase；DLO AllGather 在 qkv 阶段内大多与 MatMul 重叠，因此 phase wall 不重复累加重叠 AG。</li>
<li><b>Rank 一致性：</b>4 rank 的 BSA/MatMul 总时长相差 ±5%（BSA 12.024–12.690 s，MatMul_sum 12.551–13.211 s），主要来自 kernel 运行时抖动/慢 rank；当前 wall 由最慢路径（同步点）决定；优化后需用 rank max 而非 rank0 评估。rank1/3 的 AllGather 与 AllToAll 总量高于 rank0/2，但多数被计算掩盖。</li>
<li><b>优化后 trace 口径：</b>8 卡优化后 trace 的 compute busy / 气泡使用全计算流并集（主 Stream 61 + gate 专用 Stream 49），并单独报告主 stream 口径（busy {COMP_OPT["main_stream_busy_s"]:.3f} s / bubble {COMP_OPT["main_stream_bubble_s"]:.3f} s，{COMP_OPT["main_stream_bubble_pct"]:.2f}%）；AllToAll overlap 相对全计算流并集计算，故 E0 为 0、优化后为 {COMM_OPT["alltoall"]["overlap_all_compute_s"]:.3f} s。profiled run 有 +0.076 s 左右的 profiler/run 开销与 BSA/MatMul 内核波动，验收以非 profiled header 中位为准。</li>
<li><b>约束边界：</b>本报告未修改 4 步调度、未改变 VSA 稀疏率 0.9/1,810 blocks/top-k 179、未使用量化、未安装 BSA 自定义算子；所有自研优化均为宿主/调用侧 PyTorch、流调度（A2）、静态 metadata/去同步（A1）与 indexed 赋值（A3-fill）；A2/A12/A123 与 E0 输出 md5 逐 bit 相同。<b>2026-12-17 新增约束“仅允许使用后 4 卡（device 4–7）”：8 卡 SP=8 结果不再满足交付条件，仅作 profiling/机制参考；仅 4 卡下 DiT −50% 不可达。</b></li>
</ul>''')
H.append('</section>')
H.append(f'<footer>FAST-H3 V1 4STEP 15s 768P T2VA · Ascend950DT profiling report · generated {e(DATA["meta"]["generated_at"])} · optimized trace {e(AOPT["meta"]["generated_at"])} · 2026-12-17 constraint update: last 4 cards only (device 4–7); 4-card A1+A2+A3-fill+A4-topk median DiT {MED4B_DIFF:.4f} s; +A5 BSA pair-split median DiT {MED4P_DIFF:.4f} s; +A6 fused layout median DiT {MED4F_DIFF:.4f} s; +A7/A8/A9/A10 VSA routing/gate fusions median DiT {MED4A10_DIFF:.4f} s (−{(1-MED4A10_DIFF/S0["MiniMaxH3Pipeline.diffuse"])*100:.2f}%); 8-card result is reference only · all numbers reproducible from analysis_results.json / 8card_optimized/analysis_results.json / headers</footer>')
H.append('</div></body></html>')

html_out = "".join(H)
OUT.write_text(html_out, encoding="utf-8")
print(f"wrote {OUT} ({len(html_out):,} chars)")
