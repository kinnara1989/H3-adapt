# OpenCode 会话记录

本目录归档 `A5适配fasth3-omni` 会话的完整导出，便于追溯 FastH3 A5 适配、性能优化、4/8 卡回归、交付件与归档建设过程中的决策与证据。

## 文件

- `A5适配fasth3-omni.md`：可读 Markdown 会话记录（用户/助手正文与工具调用，工具输出超长部分已截断）。
- `A5适配fasth3-omni.raw.json.gz`：完整原始消息与 parts JSON（gzip 压缩），包含 reasoning 与完整工具输入/输出。

## 脱敏与口径

- 已对 GitHub token、API key、SSH 登录密码、OpenCode server password、内网 host 地址做占位符替换。
- 导出源：本机 OpenCode V2 SQLite 数据库中的会话 `ses_d8c42fc98ffe7mGzqhaTM1P1D5`（标题 `A5适配fasth3-omni`）。
- 导出时间：2026-12-24；快照包含截至导出时的消息。
- Markdown 正文默认不展示 reasoning；需完整上下文请查看 `.raw.json.gz`。
