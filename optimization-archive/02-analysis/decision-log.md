# Decision log

| 日期 | 决策 | 原因 |
| --- | --- | --- |
| 2026-12-15 | 建立 Omni 4 卡 BF16 基线 | 量化初始状态与端到端/阶段分布 |
| 2026-12-16 | 保留 A1/A2/A3/A4 | 4 卡 DiT -2.59%，bitwise |
| 2026-12-17 | 保留 A5/A6（tile64） | DiT 进一步 -8.15% / -9.43% vs baseline；输出规格不变 |
| 2026-12-18 | 拒绝 tile128 pair-split / BF16 grouped matmul / 非对称 BSA | 更慢或仅验证失败 |
| 2026-12-18 | 拒绝 V5 layout | 非 bitwise，影响 top-k 选择 |
| 2026-12-19 | 清理 M-split | NaN/竞态，不可用 |
| 2026-12-21/22 | 保留 QTrim、uneven、defer gate、3D residual | 性能有效，适配 Omni tile128；md5/quality按配置记录 |
| 2026-12-23 | 收敛环境变量与代码 | 删除实验/调试/冗余路径；仅保留 `H3_LOSSY_OPT` |
| 2026-12-23 | 4/8 卡复测通过 | 48/48 HTTP 200；8 卡 memlock 根因确认并记录 |
