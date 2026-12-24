# Benchmarks

- `matrix.md`：4/8 卡矩阵、配置合同、字段定义
- `commands/`：矩阵运行脚本、请求脚本、报告解析脚本
- `performance_*.tsv` / `media_checks*.tsv`：4/8 卡结果
- `raw/`：可放原始压缩包（当前 cleanup 原始 headers/logs 已归档在 `03-experiments/raw-cleanup-*/`）
- 备注：8 卡测试需要容器 memlock unlimited；否则 default 阶段 DLO pin_memory 会失败（见 `EXP-20261223-03`）。
