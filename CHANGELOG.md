# 更新日志

## 未发布

- macOS 从 PyPI 安装 PyTorch。Windows 和 Linux 继续使用 CUDA 12.6 构建。
- 文献整理脚本改用 `--source` 指定 PDF 目录，分块时可用 `--write-db` 写入 PostgreSQL。
- 修复网页重连后推理内容重复显示的问题。
- 生产部署检查改为读取 `RUIXUE_JWT_SECRET`。若使用旧模板，请将 `docker/.env.prod` 中的 `JWT_SECRET` 更名并重新登录。

## v0.1.0（2026-08-14）

- 支持查询地膜文献、检索标准条文和查看引用出处。
- 支持按地点查询环境数据，预测降解率、水蒸气透过率和拉伸强度。
- 增加跨会话记忆、CSV 实测数据分析、PDF 报告导出和断线恢复。
- 提供 MCP 客户端和可选的 MCP 服务端，支持 Prometheus 指标、配额和并发控制。
