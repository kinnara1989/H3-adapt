# Known limitations and remaining items

- 40% Omni E2E 目标尚未全部达成（img10/15s、va10/15s 仍有差距；测试目标见 `omni_ref2va_latest_20261222.md`）。
- 旧 `H3-case` benchmark 脚本仍有一些旧 env 引用未迁移（生产运行时已不读取；deliver/source 归档中保留为历史）。
- 部分参考 MD5 对比尚未补齐（4 卡 fastest Omni 3图10s 已与旧参考一致）。
- 8 卡必须保证 memlock unlimited；否则 default 启动可能在 DLO pin_memory 失败（非普通 OOM）。
- QTrim `.so` 与 A5/CANN 架构绑定，跨平台需要重编。
- LightVAE 和 `H3_LOSSY_OPT=1` 不是 bit-exact，严格精度场景需使用默认档。
- 历史实验目录 `bench_20261215` 中大量视频/trace 未复制进本归档（体积大），原始路径和 headers/logs 已保留。
