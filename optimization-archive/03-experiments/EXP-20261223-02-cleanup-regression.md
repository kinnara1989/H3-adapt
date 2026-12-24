# EXP-20261223-02: Cleanup regression (4/8 cards)

- 原始数据：`raw-cleanup-4card/`、`raw-cleanup-8card/`、`04-latest/performance/`
- 清理：移除旧 `FASTH3_*` / `MINIMAX_H3_*`/实验分支；统一开关 `H3_LOSSY_OPT`（默认关闭）；原精度 BF16 + official VAE 为默认；MXFP8 + LightVAE + LOSSY_OPT 为极速档；固定 P2 auto/POOL3=0/TILE_ORDER=thw；QTrim/head-chunk/uneven 自动启用。

## 结果
- 4 卡：24/24 HTTP 200；8 卡：24/24 HTTP 200。
- 覆盖：V1 T2VA/FL2VA、Omni Ref2VA（3图、音视频）× 5/10/15s × default/fastest。
- 输出全部 1344x768、24fps、124/243/362 帧、AAC 32kHz stereo；原始性能表见 `04-latest/performance/`。
- 4 卡极速 Omni 3 图 10s MD5 `8181ba4b7485518666e81a94a5e8371b`，与旧稳定参考一致。

## 结论
清理后生产路径回归通过；可交付版本与 patch/operator 归档于 `05-code/`/`06-operators/`。
