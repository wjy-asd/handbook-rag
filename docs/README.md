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
- `src/document_manager.py`：文档 hash 去重、增量 upsert、删除同步。
- `src/multiformat_ingestion.py`：PDF 之外的 DOCX/TXT/Markdown 结构化解析；DOCX
  按正文顺序保留标题和表格，不虚构页码。
- `src/api.py`：可选 FastAPI HTTP adapter。

## 本地运行

当前核心环境要求 Python 3.12、Ollama、`bge-m3:latest` 和
`qwen2.5:7b-instruct-q4_K_M`。V2 ingestion 必须显式指定页码：

```powershell
python scripts/ingest_v2.py --pdf data/raw/handbook.pdf --pages 1,2,3 --output artifacts/smoke/chunks.json
```

API 依赖在 `requirements.txt` 中，上传支持 PDF、DOCX、TXT 和 Markdown；PDF 仍需
显式 pages，其他格式使用标题/段落/表格/行号定位。已在独立 `env_api_repro`
环境完成标准 Uvicorn 启动和 localhost HTTP 验证；启动：

```powershell
uvicorn src.api:app --host 0.0.0.0 --port 8000
```

FastAPI 服务只使用 `artifacts/service_v2`，不会复用旧 `artifacts/vector_db`。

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
`desktop-linux` Context 已实际构建并运行验证：health/ready、TXT 上传、Hybrid、
结构化 Citation、Ollama 连接和 Chroma 重启持久化均通过。Docker 多格式矩阵中
DOCX/TXT/Markdown 通过；原始学生手册约 128.3 MB，受到 50 MB 上传限制而被安全拒绝，
因此不能宣称容器内 PDF OCR 已验收。

## 安全边界和限制

- 原始 PDF、`data/raw`、旧 Chroma collection 和现有虚拟环境不纳入 Git。
- 生产索引不会被 V2 代码覆盖。
- 默认上传处理要求显式页码并受页面数限制。
- 真实 reranker 尚未验证；当前 Identity/Callable 仅用于适配器和测试。
- citation 目前验证来源归属，不等同于事实蕴含证明。
