# Pre-cleanup source snapshot (2026-12-23)

This directory preserves the full pre-cleanup runtime source and deployment scripts for reproducibility. A cleaned snapshot will be added separately later; this pre-cleanup copy is kept unchanged.

Contents:
- `optimizations/`: all DiT/attention/layout/QTrim source files and patches from `H3-case/profiling_20261216/optimizations/` (including experimental/rejected paths present before cleanup).
- `v4_overlay/`: full V4 `vllm_omni` overlay tree (pipeline, VAE, LightVAE, chunked video, encoder processing, config, etc.).
- `scripts/`: service launch/profile scripts and V1/T2VA/Ref2VA benchmark matrix scripts.
- `qtrim_live/`: prebuilt QTrim `queue.so`/`trim.so`, kernel source `trim.asc`, and `qtrim_queue.cpp`.

Baseline results before cleanup:
- Omni Ref2VA 5/10/15s (4-card MXFP8): see `reports/omni_ref2va_latest_20261222.md` and `videos/latest/omni_ref2va_*.mp4`.
- V1 T2VA 5/10/15s (8-card MXFP8): see `reports/t2va_8card_fastest_20261223.md`; X-Inference 4.022 / 8.018 / 13.412 s; MD5 2cc6ed8b... / 998f3a79... / 92a83e7e....
