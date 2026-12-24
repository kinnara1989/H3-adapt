# Rejected / parked / cleaned optimizations

| 方案 | 状态 | 原因 |
| --- | --- | --- |
| V5 fused layout | 已清理 | pool 归约顺序变化，非 bitwise，影响 top-k/MD5 |
| pool3 / gather3 / gather layout | 已清理 | 慢/未采用；生产固定 `POOL3=0` |
| untile_only | 已清理 | 更慢且不精确 |
| gate untile v2/v3 / pair gate untile | 已清理 | 实验未采用 |
| prefix BSA / paired prefix | 已清理 | 收益不足/未采用 |
| tile128 BSA pair-split | 已清理 | 6 例均变慢 |
| BSA pair parallel | 已清理 | AICore timeout |
| BSA MXFP8 | 已清理 | CANN V3 限制/无效 |
| M-split | 已清理 | NaN/竞态未解决 |
| BF16 grouped matmul | 未采用 | 比 dense 慢 1.49% |
| non-symmetric BSA `[128,64]` | 未采用 | 慢 5.79% |
| TeaCache / NPUSHMEM A2A / DLO resident | 未采用/失败 | 兼容性/显存/收益不足 |
| VQ prefetch | 未采用默认 | 收益小且波动大 |
| `FASTH3_*` / `H3_VAE_*` / `MINIMAX_H3_*` 环境变量 | 已清理/收敛 | 改为自动行为或原生 CLI；仅保留 `H3_LOSSY_OPT` |

## Additional cleaned / rejected items
- `HEAD_SPLIT_PROJ` v1/v2：v2 bitwise 但更慢（~48.14s vs 47.88s），清理。
- `FASTH3_FUSED_MXFP8_FC2_GROUPED`：实验未采用，清理。
- VAE decode batch>1（更慢）、VAE decode overlap（未采用）、video VAE FP16（仅 NVFP4）、audio shard env（当前 overlay 无读取）：清理。
- `FASTH3_AUDIO_SHARD` / `FASTH3_AUDIO_SHARD_CTX`：死代码/仅 patch 残留，已清理。
- P2 tile shape 手工 `8,8,2`：比 auto 慢，固定 auto。
- `FASTH3_TILE_ORDER` / `FASTH3_POOL3`：固定 thw / 0。
