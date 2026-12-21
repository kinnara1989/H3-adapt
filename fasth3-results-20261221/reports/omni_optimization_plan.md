# Omni Ref2VA DiT optimization plan

## Fixed contract

The active work covers V1 and Omni. Omni Ref2VA comparisons keep:

- BF16, no quantization;
- 8 inference steps / 8 transformer forwards;
- tile/block size 128;
- target sparsity 0.9 and reference keep-rate 0.1;
- P2 multi-region routing;
- SP=4 on NPU 4--7;
- VAE, audio, encoder, scheduler and request dimensions unchanged.

V1 T2VA uses 4 steps, tile64, sparsity 0.9, BF16 and the same SP group. Validate
it separately against its own baseline. V2 is download-only.

## What counts as success

The acceptance metric is the `MiniMaxH3Pipeline.diffuse` stage from the same
request, not an isolated kernel time. A candidate is accepted only if all of
the following hold:

1. at least 40% measured DiT reduction per case (median of at least three
   warmed runs per variant, report range); projections never count as acceptance;
2. all configured steps complete with HTTP 200 and valid frame count/geometry;
3. fixed-input output is compared with the control using SSIM, PSNR, visual
   frame contact sheets and MD5 records;
4. peak memory does not exceed the control's available budget;
5. verify expected operator counts (400 Omni or 200 V1 layer calls per rank,
   adjusted for splits), and check exposed communication and synchronization.

No candidate is promoted because a single microbenchmark is faster.

## Candidate triage by exposed DiT time

Screen first on one representative fixture. Prioritize hypotheses with >=10%
potential DiT reduction; defer <3% unless needed for a larger change. Use
`analysis/critical_budget.py` for optimistic layer-window estimates only.
For Omni pool3 image124, 10% of the window requires cutting BSA by 19.23%
or five GEMMs by 25.19% assuming all savings are exposed. For V1 base362
the corresponding cuts are 25.29% and 24.36%. Reprofile current Omni VA and
V1 pair-split before projecting to either production path. Simulated whole-head
redistribution saves only 2.334 ms on Omni image124 and zero on V1 base362.

`analysis/kv_reuse_budget.py` over all 2400 V1 rank-layer captures: grouping
four adjacent queries instead of pairs reduces ideal logical KV fetches by
33.16/31.34/30.64% for 124/243/362 frames. Groups of eight: 52.76/50.63/49.03%.
These are unions, not measured HBM traffic. Test L2 hits and MTE2 stalls on
the pair path first. Individual query masks must remain distinct; computing
the full union for each query would add work and change attention semantics.

## Current budget and implication

Single-run targets in seconds, from ab.QOumuaTi and v1.3Ej063U4; remeasure
with repeats before acceptance. Each cell is control -> 60% of control.

```text
                 124 frames       243 frames       362 frames
Omni VA          52.400->31.440   89.635->53.781   126.009->75.606
Omni images      33.418->20.051   61.057->36.634    97.921->58.753
V1 T2VA           8.702-> 5.221   18.887->11.332    32.297->19.378
```

Only the 124-frame image pool3 trace is available for this breakdown. In 399
BSA intervals rank2 has 16.9394 s BSA and 11.7595 s main MatMul in 33.122 s.
Even halving BSA alone saves at most 8.47 s before synchronization effects;
the gap from 32.740 to 20.051 s is 12.689 s. Do not extrapolate to 362 frames.
Across all eight steps the per-step median BSA is 42.51–42.90 ms on rank2
vs 36.99–37.82 ms on rank1. Gate/up MatMul is 10.52–10.75 vs 10.30 ms.
Replay identical QKV, mask and projection on all devices, then rotate inputs
to distinguish device effects from head/region effects before kernel tuning.

## Measured V1 / Omni execution flow

Run `python3 H3-case/profiling_20261216/analysis/h3_flow.py` to regenerate
`h3_flow.csv`. Each time column is ms per intra-step QKV-to-QKV interval
(196 V1, 392 Omni per rank); PMU columns are medians over 200/400 BSA calls.
The windows omit the last layer of each step. They are not end-to-end times.

`minimax_h3_blocks.a2_overlap.py`: norm/modulation → local QKV and QK norm/RoPE
→ gate projection from the same x. `ulysses.a9.py`: Q/K/V exchange sequence
shards for head shards; gate exchange waits for its projection and QKV exchange.
`fastvideo_h3.a10.py`: layout and pooled QK → region mask → BSA → wait for gate
→ compressed residual and untile. Inverse AllToAll → output projection →
residual/norm → MLP up, SwiGLU, down → residual. A2 moves gate projection off
the main stream; A9 also defers gate exchange consumption. A123 predates A9.

| Trace | Local rows | BSA domain per head | Gate GEMM overlapping A2A | BSA MAC / MTE2 / vector |
|---|---:|---|---:|---|
| V1 baseline 362 | 27408 | 28 dense + 1782 video, top179, tile64 | 0 ms | 65% / 91–92% / 67% |
| V1 A123 362 rank0 | 27408 | same | 6.279 ms | 65% / 91% / 67% |
| Omni pool3 img124 | 12576 | 103 dense + 360 video, top36, tile128 | 2.668–2.971 ms | 96% / 75–77% / 98% |

PMU ratios overlap and are not additive. For VA124, routing logs instead show
63 dense + 360 reference + 360 target, top36 per region. No VA timing is
inferred from the image trace. V1 baseline is not the final V1 pair kernel.

Using V exchange completion as each rank's time origin, compare the last
and first rank to enter output exchange in each layer. Mean differences:

| Case | Pre-BSA | BSA | Post-BSA | Output entry | Output completion |
|---|---:|---:|---:|---:|---:|
| V1 baseline | 0.094 | 3.359 | 0.209 | 3.663 | 0.056 |
| Omni pool3 | 0.231 | 5.441 | 0.026 | 5.697 | 0.003 |

The output exchange includes arrival skew; do not add this to slow-rank BSA.
Median BSA cycles differ by under 0.4% across ranks within each model despite
wall-time differences. A no-collective device replay then used the same mask on
all four physical devices, followed by rotating the masks. Omni tile128 medians
were:

```text
device4 41.343 ms   device5 38.779 ms
device6 42.173 ms   device7 39.376 ms
rotated  device4 41.646 ms   device5 38.904 ms
         device6 42.438 ms   device7 39.437 ms
```

V1 tile64 showed the same order: `66.750 / 64.474 / 67.720 / 64.933 ms`.
Thus the slow rank is primarily a stable physical-device/runtime skew, not a
P2 mask assignment problem. The replay is in `analysis/replay_skew.log`; it
does not identify whether frequency, power, concurrent HCCL or driver state is
responsible, so device placement must be held constant in every A/B test.
Overlap is measured intersection, not proof of free bandwidth or a causal DAG.

## Direction selected from the evidence

V1 and Omni share QKV, gate projection, Ulysses exchange, BSA, output exchange
and MLP structure, but their BSA hardware signatures differ:

```text
V1 tile64:  MAC 65%, MTE2 91–92%, vector 67%
Omni tile128: MAC 96%, MTE2 75–77%, vector 98%
```

Therefore the shared optimization point is the **execution schedule and
communication overlap**, while the BSA kernel optimization must branch:

- V1: reduce KV movement/prefetch stalls; tile64 pair-split is the relevant
  candidate.
- Omni: do not copy the tile64 approach. Reduce exact QK/PV work or fuse the
  online-softmax/rescale path for P2 multi-region tile128. Layout-only changes
  cannot provide the required gain.

The prefix-row BSA A/B is now rejected as a global optimization: all six output
MD5s were identical, but DiT changed from `-1.52%` to `+1.47%` across cases.
It is disabled by default.

## Candidate order

### A. Establish a clean current control

Use the native tile128 BSA path with all experimental Omni switches off, then
profile one 362-frame request. Save the exact service overlay hash, flags,
request fields, stage timings, peak memory, and trace. This is the only valid
reference for subsequent Omni candidates.

### B. Analyze the actual BSA work, not only operator totals

From the new trace, split the 400 calls by:

- prefix-only versus video-query rows;
- number of prefix regions;
- selected KV blocks per region;
- padded versus logical blocks;
- BSA duration by shape and mask density.

Operator summaries do not expose per-row work; use fixed-tensor replay and
device counters to determine whether BSA time is spent in repeated dense
prefix work, sparse video work, mask-to-index conversion, or KV movement. The
kernel must be chosen from that answer.

### C. Test one native-kernel candidate at a time

The first allowed candidate is a tile128 fused BSA implementation that keeps
the exact P2 mask and online-softmax/LSE semantics. It must support variable
prefix regions and the final partial/padded block. Prefix-row splitting is only
a probe; its current synthetic result is about -1% to +5%, so it is not a
40%-route and remains disabled unless the full DiT trace proves otherwise.

The second candidate is a fused BSA output path that combines attention output,
gate multiplication and untile without creating an extra full-size tensor. It
must be benchmarked at real 124/243/362-frame shapes; the previous long-
sequence gate-untile version was slower and is rejected.

### D. Only then inspect MatMul fusion

The trace's large MatMul shapes are measured directly. Grouped MatMul was
already 1.49% slower and is rejected. A viable replacement must fuse the
actual BF16 gate/up/down projection sequence or improve its execution overlap;
merely changing the API is insufficient.

## Required result table for every candidate

```text
candidate | BSA ms | MatMul ms | comm exposed ms | DiT s | peak MB |
SSIM | PSNR | video valid | decision
```

The pool3 overlay versus container control reduced DiT by 1.65--2.77%.
`ab.qN2wPWzh/comparison.csv` shows 52,518 MB for VA362 even with pool3 off
for both runs. The memory increase cannot be attributed to pool3 alone.
The paired-prefix experiment saved 1.976 s over 451.671 s across six cases
(0.44% aggregate, one run each), with identical paired MD5s. Keep it disabled.

## Synchronized compute/HCCL interference probe

The four-rank probe (`analysis/hccl_probe.py`, results in
`analysis/hccl_20261218_083509_summary.csv`) ran exact-output BF16 BSA and
projection calls in three modes: compute alone, collective after compute, and
collective on an auxiliary stream concurrent with compute. For Omni tile128:

```text
                 solo      HCCL concurrent   change
BSA device 4     39.829 ms 39.837 ms         +0.008 ms
BSA device 5     36.424 ms 36.274 ms         -0.150 ms
BSA device 6     40.907 ms 41.466 ms         +0.559 ms
BSA device 7     36.697 ms 36.858 ms         +0.161 ms
QKV device 4      7.771 ms  7.773 ms         +0.002 ms
QKV device 5      7.749 ms  7.759 ms         +0.010 ms
QKV device 6      7.821 ms  8.016 ms         +0.195 ms
QKV device 7      7.749 ms  7.761 ms         +0.012 ms
```

All rows reported `exact=True`. The HCCL spans were 1.15--1.39 ms for Omni;
the compute slowdown was at most 0.559 ms on device 6. The corresponding V1
tile64 BSA changes were within ±0.392 ms. Therefore HCCL contention is a small
secondary effect, not the source of the 5.4 ms per-layer Omni rank skew.
The skew is already present in solo replay and correlates with the sampled
PPU frequency (Omni BSA mean: device 4=1381 MHz, 5=1496, 6=1281, 7=1479).

The maximum gain from eliminating the measured Omni rank skew is approximately
5.7 ms per layer, about 6.7% of the 124-frame image layer interval. It cannot
meet 40% by itself. The next kernel work must target the Omni BSA critical
path's actual QK/PV work, while keeping the physical-device placement fixed.

## Real routing capture and compact prefix decision

`masks.vms4CRJ1/masks`: six requests × four ranks × 400 calls. Every row's
region budget and dense prefix were verified, excluding the dummy pair-pad.
All six captured MP4s matched `ab.qN2wPWzh/control` by MD5. Capture synchronizes
the NPU, so capture times are excluded. `work.csv` in each rank directory
records token-pair counts by step and layer. The skip column counts QK/PV
work under hypothetical 16-aligned execution, **not** DiT time. Same-mask
compares video rows of the same head/layer on consecutive steps.

| Fixture | Skip % | Same-mask % | Required TF/s after compaction | Prefix-only NPU time reduction % |
|---|---:|---:|---:|---:|
| img124 | 20.17 | 3.350 | 395.5 | 7.76 |
| img243 | 15.20 | 0.726 | 406.4 | -1.34 |
| img362 | 17.12 | 0.283 | 387.1 | 5.93 |
| va124 | 27.27 | 0.673 | 381.2 | 11.23 |
| va243 | 20.14 | 0.218 | 385.8 | 7.04 |
| va362 | 21.05 | 0.090 | 379.9 | 9.23 |

Required TF/s = (five GEMMs from `dit_work_budget.py` + largest rank sum of
`cube16` × 512) / (0.6 × `ab.QOumuaTi` control DiT seconds). Even ignoring
all other costs, all cases exceed the observed ~376 TF/s large GEMM reference.
This reference is not a hardware upper bound. V1's eight saved 362-frame masks
have only 8.86–9.95% potential savings at the same alignment.

`check_real_compact.py` verified sampled queries in the first captured head
and layer: FP64 output error ≤1.60e-14 and LSE error ≤1.78e-15. Exact Q/K/V
row matches were confined to layer 0's sampled reference start (392/5880 per
VA fixture); there were none at layers 24 and 49. No cross-step cache enabled.

`bench_real_prefix.py` uses that BF16 head on device 4. Prefix-only comparison
includes gather, BSA, denominator correction and scatter with prebuilt indices.
The maximum absolute output difference was 0.0625 and maximum LSE difference
4.33e-6 or less. It rounds the partial output to BF16 before rescaling. Do not
deploy: only 4.05–7.78% of all BSA pairs removed, one regression and no bitwise
equivalence. An in-kernel correction would need to precede BF16 rounding.

## Variable-length kernel prototype result

`analysis/bench_variable_bsa.py` is a Triton prototype using captured real
masks. It schedules valid 64/32-token subtiles and adds the zero-K contribution
before normalization. The measured result is:

```text
V1 t2va_f124  native 0.7634 ms  compact 2.8187 ms
V1 t2va_f243  native 2.0632 ms  compact 7.9758 ms
V1 t2va_f362  native 4.5918 ms  compact 16.4557 ms
Omni img_f124 native 2.5022 ms  compact 7.2268 ms
Omni img_f243 native 5.3285 ms  compact 14.8156 ms
Omni img_f362 native 9.0376 ms  compact 24.3397 ms
Omni va_f124  native 3.9107 ms  compact 10.1181 ms
Omni va_f243  native 7.6703 ms  compact 19.8464 ms
Omni va_f362  native 11.7025 ms compact 29.8517 ms
```

The prototype is slower because it serializes subtiles and pays indexing,
normalization and output overhead. Its full BF16 output differences were
0.21875--0.3125 and LSE differences 0.0169--0.0408; sampled FP64 reference
checks were also not an acceptance result. It is rejected and remains disabled.

The V1 capture is complete as well (200 calls/rank, 4 steps); all three output
videos match the existing V1 optimized outputs by MD5. The aligned V1 skip
budget is 8.97--20.63%, but the same prototype is slower. A production
variable-length kernel must fuse task creation, QK, online softmax, PV and the
zero-K correction in Ascend-C while preserving the LSE/output contract.

## Ascend-C mask2idx + KV256 replay

The production kernel already trims the final Q tile through `qSTileSizeAct`
and passes that value to both QK and PV. I built a private Ascend-C replay
(`analysis/build_qtrim.py`) that keeps the native mask2idx and online-softmax
path, changes the internal KV base tile from 128 to 256, and tests balanced
task ordering. It was never installed into the service.

The test used 14 real masks from rank 0 call 0, copies of the captured head-0
BF16 Q/K/V, and synchronous submission. Task order and row counts were prebuilt.
Every valid output and LSE comparison was exact (`True True`) against
the native operator. Results from `analysis/qtrim14.log`:

```text
fixture       native ms  balanced ms  change
Omni img124     38.0285      37.3317   -1.83%
Omni img243     75.8704      74.4749   -1.84%
Omni img362    129.8142     127.4067   -1.86%
Omni va124      59.2688      54.2205   -8.52%
Omni va243     115.8332     106.9788   -7.65%
Omni va362     171.2276     165.9302   -3.09%
V1 t2va124      9.8552      10.2593   +4.10%
V1 t2va243     30.8457       31.0259   +0.58%
V1 t2va362     66.1880       66.4585   +0.41%
```

This is a real kernel-level improvement for the Omni video path, but it is
not close to the required 40% and regresses V1. It therefore remains a
benchmark-only candidate. The current evidence rules out claiming that
KV256/task ordering completes the objective; a production change would need
to be gated by the Omni partition and then validated end-to-end with the
original eight/ four steps, sparsity 0.9, BF16, MD5 and quality checks.
