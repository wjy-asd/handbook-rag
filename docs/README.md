# Student Handbook RAG

本项目是一个运行在本地 Ollama 上的中文 Student Handbook RAG/Agent 原型，重点是可追溯来源、受控检索重试和隔离的 Chroma V2 索引。

## 架构

```text
PDF / scanned PDF -> page parser + OCR -> page-aware chunks
                  -> document/chunk hash -> Ollama embedding
                  -> isolated Chroma V2 + BM25 -> RRF -> optional reranker
                  -> LangGraph intent/retrieve/evidence/retry -> citation validation
                  -> optional FastAPI
```

## 当前代码入口

- `src/pipeline.py`：显式页码的 V2 ingestion。
- `src/vector_store_v2.py`：隔离 Chroma V2 adapter。
- `src/retriever_router.py`：`vector_only`、`hybrid`、`hybrid_rerank` 路由别名。
- `src/agent_graph.py`：有界检索、query rewrite、证据失败关闭和 citation provenance。
- `src/document_manager.py`：文档 hash 去重、增量 upsert、删除同步，以及持久化的
  全文 PDF 导入任务、批次进度、失败页记录和重启恢复。
- `src/multiformat_ingestion.py`：PDF 之外的 DOCX/TXT/Markdown 结构化解析；DOCX
  按正文顺序保留标题和表格，不虚构页码。
- `src/api.py`：可选 FastAPI HTTP adapter。
- `frontend/`：由 FastAPI 提供的本地多文档 RAG 聊天工作区（`/app/`），支持文档选择、
  上传、会话历史、连续追问和来源证据展示。

## 本地运行

当前核心环境要求 Python 3.12、Ollama、`bge-m3:latest` 和
`qwen2.5:7b-instruct-q4_K_M`。V2 ingestion 必须显式指定页码：

```powershell
python scripts/ingest_v2.py --pdf data/raw/handbook.pdf --pages 1,2,3 --output artifacts/smoke/chunks.json
```

API 依赖在 `requirements.txt` 中，上传支持 PDF、DOCX、TXT 和 Markdown。PDF 不带
`pages` 时会流式落盘、增量计算 SHA-256，并创建持久化全文导入任务；其他格式使用
标题/段落/表格/行号定位。已在独立 `env_api_repro`
环境完成标准 Uvicorn 启动和 localhost HTTP 验证；启动：

```powershell
uvicorn src.api:app --host 0.0.0.0 --port 8000
```

FastAPI 服务只使用 `artifacts/service_v2`，不会复用旧 `artifacts/vector_db`。
聊天和检索请求必须显式传入 `document_ids`；Vector、BM25、RRF 和 LangGraph 只在
所选 Ready 文档范围内工作，不会因未选择文档而静默检索全部知识库。浏览器入口为
`/app/`，后端 Swagger 为 `/docs`。

回答中的“相关原文”卡片只显示通过结构化 `citationChunkIds` 选出的支持来源，候选召回不会冒充答案依据。
PDF 来源通过受控的 `document_id` 加物理页范围按需渲染原始页面：
`GET /api/sources/{document_id}/pages/{page}`；文本类来源使用
`GET /api/sources/{document_id}/text?chunk_id=...` 展示真实段落/行号/标题。页码是 PDF
物理页，不等同于文档印刷页码；跨页 Chunk 可在预览中逐页切换。

全文 PDF 导入接口：`POST /api/documents`（不带 `pages`）返回 `202` 和 `jobId`；
使用 `GET /api/imports/{jobId}` 查询进度，失败任务可用
`POST /api/imports/{jobId}/retry` 幂等重试。`RAG_MAX_UPLOAD_BYTES=0` 表示不设置
固定大小上限，但上传仍以 1 MiB 分块写盘并增量计算 SHA-256，不会整体载入内存。
`RAG_IMPORT_BATCH_PAGES` 控制批次大小，服务重启会从持久化完成页继续。

## 测试和评估

```powershell
python -m unittest discover -s tests -p "test_*.py"
python scripts/evaluate_retriever.py --cases eval/cases.json --results eval/results.json --output eval/report.json
```

评估详情见 `docs/rag-evaluation.md`。没有人工审核 Ground Truth 前，评估结果只能作为 Preliminary。
面试演示建议使用真实 PDF 上传，再上传 DOCX/TXT/Markdown，展示 Hybrid 候选、
LangGraph 结构化 Citation 和逐文档删除。真实 Reranker 当前未通过严格分数验收，
不能在演示中标记为已启用。

## Docker

`Dockerfile` 和 `docker-compose.yml` 提供最小业务容器配置；Ollama 默认通过
`host.docker.internal:11434` 访问，模型不打包进镜像。Docker Desktop 的
`desktop-linux` Context 可用于构建和运行；compose 使用 named volume，容器重启时
由 API 启动恢复持久化导入任务。镜像构建上下文排除了原始 PDF、旧 Chroma、模型、
虚拟环境、Git 和敏感配置。若 Docker Engine 不可用，不能把静态 compose 检查称为
部署通过。

## 安全边界和限制

- 原始 PDF、`data/raw`、旧 Chroma collection 和现有虚拟环境不纳入 Git。
- 生产索引不会被 V2 代码覆盖。
- PDF 全文上传不再强制固定 50 MB 上限，但必须接受持久化 OCR 任务耗时和磁盘预算；
  同步显式页码入口仍受页面数限制。
- 真实 reranker 尚未验证；当前 Identity/Callable 仅用于适配器和测试。
- citation 目前验证来源归属，不等同于事实蕴含证明。
