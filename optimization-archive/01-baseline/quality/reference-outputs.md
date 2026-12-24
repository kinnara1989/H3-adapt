# Reference outputs and quality baselines

- 旧稳定 Omni 参考：`v1_ref2va_tileauto_cache`，img_base 10s MD5 `8181ba4b7485518666e81a94a5e8371b`。
- 历史 V5 fused layout 改变了 pool 归约顺序（与旧参考 SSIM≈0.71/PSNR≈18.7dB），属于既有 MXFP8 差异量级；V5 未保留在最终清理后生产默认路径。
- V1 8 卡 T2VA 最快 15s（362 帧）输出 MD5：`92a83e7e1522c612cb08ce044df77ccc`（三次逐 bit 一致；5s `2cc6ed8bd951dfc06e6255df82a9d4f9`；10s `998f3a7946b38567cc49f390dd12a1f6`）。
- LightVAE 与官方 VAE 不是 bit-exact；官方文档明确输出像素可变。
- 4 卡清理后复测：fastest Omni 3 图 10s MD5 `8181ba4b7485518666e81a94a5e8371b`，与旧稳定参考一致；完整媒体校验见 `07-benchmarks/media-checks-*.tsv`。
