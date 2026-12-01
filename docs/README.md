# 文档索引

公开安装、配置、启动、API、OCR、Reranker 和安全边界以根目录 [README](../README.md) 为准。这里仅保存适合公开的使用与评估方法文档。

## 主要文档

- [脚本清单](SCRIPTS.md)：每个 Python 脚本的用途、模块化命令与写入风险。
- `rag-evaluation.md`：检索评估方法与 Preliminary/Human Validated 边界。
- `API_DESIGN.md`、`FRONTEND_DESIGN.md`：接口和前端设计。

## 文档可信度约定

- “真实验证”必须能关联到本地可复核日志或 JSON；Mock/Fake Engine 结果不能替代真实模型证据。
- 少量代表页和小型评估集只证明对应路径可运行，不代表全量 OCR 准确率或业务指标。
- 自动引用校验验证来源链路与允许证据，不自动证明所有事实在语义上正确。
- 内部阶段报告、原始验证证据和本机路径不属于公开仓库内容。
