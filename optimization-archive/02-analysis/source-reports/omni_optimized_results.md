# Omni Ref2VA BF16 optimization test

Configuration: FastH3-Omni-8-Step-Fused/Ref2VA, `--task-type ref2va`, device
4-7, SP=4, 8 steps, sparsity=0.9. No quantization and no step/sparsity change.
Only the DiT-side overlay was changed; VAE was not optimized.

The overlay includes the A1/A2/A3/A4/A6/A7/A9/A10 code paths and a generalized
tile128 fused transpose/pad/pool path. A5/A8 tile64 pair-split was not forced
onto Ref2VA because Ref2VA's native routing is tile128.

| Input | Frames | Baseline total | Optimized total | Total change | Baseline DiT | Optimized DiT | DiT change | SSIM All | HTTP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| video+audio | 124 | 71.891 | 75.634 | -5.21% | 53.317 | 52.742 | 1.08% | 0.709407 | 200 |
| video+audio | 243 | 115.342 | 110.850 | 3.89% | 91.344 | 87.391 | 4.33% | 0.588317 | 200 |
| video+audio | 362 | 156.682 | 151.740 | 3.15% | 128.771 | 124.142 | 3.59% | 0.646632 | 200 |
| 3 images | 124 | 42.884 | 39.894 | 6.97% | 34.333 | 32.271 | 6.01% | 0.634919 | 200 |
| 3 images | 243 | 75.062 | 71.848 | 4.28% | 62.448 | 59.940 | 4.02% | 0.740025 | 200 |
| 3 images | 362 | 116.880 | 112.724 | 3.56% | 100.060 | 96.152 | 3.91% | 0.662768 | 200 |

The optimized outputs are in `optimized_outputs/omni_opt_*.body`; headers are
in `optimized_headers/omni_opt_*.hdr`. The first failed tile128 run is not
counted; it exposed and fixed an uninitialized `sizes_f` path before rerun.

Comparison uses ffmpeg frame-aligned SSIM (Y/U/V/All) against the six original
baseline MP4s. The different seeds/outputs are not expected to be byte-identical;
these scores are quality deltas for the full BF16 optimization overlay.

This test does not meet the requested 40% DiT gain. It does establish that the
generalized tile128 path is numerically runnable and gives a measured 3.6-6.0%
DiT gain on the tested inputs, with SSIM against the old videos recorded above.

## Tile128 pair-split experiment

The exported Ref2VA trace identified the dominant device time as:

```text
BlockSparseAttention  15.314 s / 42.655%
MatMulV3              13.787 s / 38.402%
```

Therefore a native tile128 analogue of the existing tile64 pair-split was
implemented behind `FASTH3_BSA_PAIR_128=1`. It uses shared `256x128` and
exclusive `128x128` BSA calls and the same exact LSE merge contract. The
contract/unit checks pass, and all six Ref2VA requests returned HTTP 200, but
the first controlled rerun did not improve the previous overlay:

| Input | Previous optimized DiT | Tile128 pair-split DiT | Change |
|---|---:|---:|---:|
| video+audio 124 | 52.742 s | 56.302 s | -6.75% |
| video+audio 243 | 87.391 s | 91.451 s | -4.65% |
| video+audio 362 | 124.142 s | 125.157 s | -0.82% |
| 3 images 124 | 32.271 s | 32.893 s | -1.93% |
| 3 images 243 | 59.940 s | 60.579 s | -1.07% |
| 3 images 362 | 96.152 s | 97.141 s | -1.03% |

The tile128 pair-split is therefore rejected for production. It adds a second
large BSA launch and LSE merge without reducing enough work in the native
tile128 kernel. The trace evidence shows that reaching 40% requires replacing
or fusing the dominant native `BlockSparseAttention` and large `MatMulV3`
work, not another Python-side scheduling split.

## BF16 grouped-MatMul check

The largest repeated MLP shape from the trace was tested without quantization:

```text
M=12576 K=5376 N=28672
dense torch.matmul: 10.3271 ms
npu_grouped_matmul: 10.4812 ms
```

The grouped result was numerically exact in this probe:

```text
max=0.0 mean=0.0 cosine=1.0000001192092896
```

It is `1.49%` slower, so BF16 grouped MatMul is rejected as an MLP
acceleration for this shape. The dominant MatMulV3 time cannot be reduced by
simply swapping the API; it requires a hardware-specific fused/tiling kernel.

## Native tile128 BSA shape probes

The next direct kernel candidate was the supported asymmetric MindIE layout
`block_shape=[128,64]`, which could reuse each 64-token KV block while keeping
the 128-token query tile. On an Omni-scale synthetic mask (`H=14`, `905`
query blocks, `90` selected video blocks, BF16), the result was:

```text
[128,128]  46.4401 ms
[128,64]   49.1308 ms
speedup    0.9452x
max_abs    0.0
mean_abs   0.0
cosine     1.00000000
```

The asymmetric path is numerically identical but 5.79% slower, so it is not
enabled in the Omni overlay.

The BSA precision selector was also tested. On Ascend 950 BF16 accepts only
`inner_precise=0` or `4`; `inner_precise=4` measured `46.1163 ms`, while `0`
measured `49.4891 ms` and produced `max_abs=0.0019531`, cosine `0.99998033`.
The default `4` is therefore already the faster and more accurate choice.

Finally, the hardware `npu_ffn` fusion was probed for the MLP. The installed
MindIE/torch_npu stack rejected the BF16 SwiGLU call and also rejected the
FP16 fallback at this shape, so no fusion was connected to production.

These direct hardware probes rule out the available public BSA shape/precision
and FFN APIs as a route to 40%. The measured Omni overlay remains below the
requested target; claiming completion would be incorrect without a custom
Ascend-C BSA/MLP kernel or a newer operator implementation.

## Compatibility guard and fused layout follow-up

The implementation now keeps the checkpoint contracts explicit:

| Release path | Tile/block size | Sparsity contract | Route |
|---|---:|---:|---|
| FastH3 V1 | 64 | fixed V1 contract / optional explicit runtime sparsity | tile64 metadata and mask builder |
| FastH3 V2 | 64 | 0.8 | tile64 metadata and mask builder |
| FastH3 Omni Ref2VA | 128 | 0.9, reference keep-rate 0.1 | P2 multi-region tile128 metadata and per-region mask builder |

The new fused Q/K/V layout kernel is gated to BF16 tile128 only and is off by
default until an end-to-end service measurement proves it faster. The fused
gate-untile path is also off by default because its isolated long-sequence
measurement was slower. The previously rejected tile128 pair split is no
longer enabled by the Omni launcher.

The NPU route/mask contract test passed:

```text
tile=64 sparsity=None ref=None nb=33 counts=[3] QKV+mask+untile exact
tile=64 sparsity=0.9 ref=None nb=33 counts=[3] QKV+mask+untile exact
tile=64 sparsity=0.8 ref=None nb=33 counts=[6] QKV+mask+untile exact
tile=128 sparsity=0.9 ref=0.1 nb=32 counts=[2, 2] QKV+mask+untile exact
tile=128 sparsity=0.8 ref=0.25 nb=32 counts=[3, 4] QKV+mask+untile exact
```

This verifies that the optimization changes do not silently turn V1/V2 into
the Omni routing policy or change the requested sparsity budget.

## Omni prefix-row BSA probe

The Omni trace shows large fully dense prefix-query regions. A native tile128
probe computes pairs of identical dense prefix rows with one `[256,128]` BSA
launch, then runs the remaining video rows with the original `[128,128]`
sparse BSA. It preserves the full logical KV domain and final pad block.

The paired variant was numerically exact in both prefix and video rows:

```text
image 124: native 41.104 ms -> paired 41.481 ms (-0.92%)
video 124: native 66.679 ms -> paired 63.170 ms (+5.26%)
image 243: native 81.330 ms -> paired 81.300 ms (+0.04%)
video 243: native 124.788 ms -> paired 120.934 ms (+3.09%)
image 362: native 141.231 ms -> paired 140.184 ms (+0.74%)
video 362: native 191.366 ms -> paired 189.495 ms (+0.98%)
```

It is exposed only through `FASTH3_PREFIX_BSA=1` and remains disabled by
default until a controlled Omni video run confirms that the extra launch does
not hurt the full DiT path. It is restricted to tile128 BF16 and does not
alter steps, sparsity, or the V1/V2 tile64 path.
