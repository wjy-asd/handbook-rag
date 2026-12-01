# Python 脚本清单

所有命令从项目根目录执行，统一形式为 `uv run --locked python -m scripts.<模块>`。标记为“有写入”的脚本必须把输出、索引和服务根目录指向项目外隔离目录；标记为“历史固定路径”的脚本不适合作为公开的日常入口。

| 脚本 | 功能 | 推荐运行命令 | 安全性 | 保留 |
|---|---|---|---|---|
| `audit_eval_candidates` | 审查候选评估集并生成检查表 | `... -m scripts.audit_eval_candidates --cases <输入> --output <输出> --checklist <输出>` | 只读输入，有显式报告写入 | 是 |
| `build_candidate_eval` | 从指定 Chroma 构造初步评估题 | `... -m scripts.build_candidate_eval --index <副本> --output <输出>` | 读取索引并写报告；使用索引副本 | 是 |
| `embed_existing_chunks` | 将已有 Chunk 写入新 V2 Chroma | `... -m scripts.embed_existing_chunks --chunks <文件> --index <隔离索引> --collection <名称> --summary <输出>` | **会写 Chroma**，必须用新目录 | 是（保护脚本） |
| `evaluate_retriever` | 对已保存结果做离线指标计算 | `... -m scripts.evaluate_retriever --cases <人工集> --results <结果> --output <报告>` | 不调用模型/数据库，有报告写入 | 是 |
| `export_blocks` | 从固定清洗文本导出 blocks | `... -m scripts.export_blocks` | **固定写入 `data/processed`** | 是，旧流水线 |
| `export_clean_txt` | 从固定 PDF 导出清洗文本 | `... -m scripts.export_clean_txt` | **读取原始资料并固定写入 data** | 是，旧流水线 |
| `gen_auto_testset` | 用可选 Ragas 生成小型测试集 | `... -m scripts.gen_auto_testset --blocks <输入> --output <输出> --eval-output <输出>` | 调用模型并写文件；Ragas 非核心依赖 | 是 |
| `import_blocks_to_db` | 旧 blocks 向量化入库 | `... -m scripts.import_blocks_to_db` | **写默认 Chroma，禁止对生产库试跑** | 是，旧流水线 |
| `ingest_v2` | 有界、显式页码 PDF 解析 | `... -m scripts.ingest_v2 --pdf <只读副本> --pages 1,2 --output <项目外文件>` | 写显式输出，不写索引 | 是 |
| `main` | 旧版 PDF→OCR→清洗总入口 | `... -m scripts.main --only-parse` | 固定 data 路径，可能覆盖派生文件 | 是，旧入口 |
| `ocr_task` | 旧 Paddle OCR 命令行包装 | `... -m scripts.ocr_task --file <PDF>` | 默认输出行为依赖旧模块 | 是，兼容用途 |
| `poll_import_job` | 轮询 HTTP 导入任务 | `... -m scripts.poll_import_job <job_id> --base <URL>` | 只读 API 状态 | 是 |
| `probe_qwen_reranker` | 记录 Ollama reranker 原始响应 | `... -m scripts.probe_qwen_reranker --model <模型> --output <项目外JSON>` | 调用本地模型，不伪造分数 | 是 |
| `run_agent` | 交互式 LangGraph 入口 | `... -m scripts.run_agent` | 调用 Ollama 和当前配置索引 | 是 |
| `run_multiformat_e2e` | 多格式文档生命周期 E2E | `... -m scripts.run_multiformat_e2e` | **会创建并删除固定测试目录** | 是，仅隔离环境 |
| `run_multiformat_http_e2e` | 多格式 HTTP 生命周期 E2E | `... -m scripts.run_multiformat_http_e2e` | **会上传和删除服务文档** | 是，仅隔离服务 |
| `run_rag_eval` | 对真实 RAG 输出执行 Ragas | `... -m scripts.run_rag_eval --input <输入> --output <输出> --badcases <输出>` | 调用模型并写文件；Ragas 非核心依赖 | 是 |
| `run_retrieval_experiment` | Vector/Hybrid 有界对比 | `... -m scripts.run_retrieval_experiment --index <索引副本> --output <项目外JSON>` | 只读索引并写报告 | 是 |
| `tesseract_import` | 用 Tesseract 建立独立索引 | `... -m scripts.tesseract_import --pdf <只读副本> --out <项目外> --index <项目外> --collection <名称> --pages 1,2` | **会写 OCR 输出与 Chroma** | 是（保护脚本） |
| `test_ragas` | 两样例 Ragas 冒烟评估 | `... -m scripts.test_ragas --output <项目外CSV>` | 调用模型；Ragas 非核心依赖 | 是 |
| `validate_http_api_isolated` | 对独立 Tesseract 索引验证 API | `... -m scripts.validate_http_api_isolated --index <副本> --collection <名称> --chunks <文件> --out <项目外>` | 写隔离服务目录 | 是（保护脚本） |
| `validate_ocr_quality_batch3` | PaddleOCR 五状态与代表页验收 | `... -m scripts.validate_ocr_quality_batch3 --pdf <只读副本> --models <模型根> --out <项目外>` | 真实 OCR，写显式输出和临时索引 | 是 |
| `validate_tesseract_rag` | 验证 Tesseract 索引检索/回答 | `... -m scripts.validate_tesseract_rag --index <副本> --collection <名称> --out <项目外>` | 只读索引，调用 Ollama，写报告 | 是（保护脚本） |
| `vectorize_chunks` | 旧版分批向量化 | `... -m scripts.vectorize_chunks` | **写默认 Chroma，路径固定** | 是，旧流水线 |

## 使用边界

- 旧流水线脚本保留用于兼容，不是推荐生产入口；运行前应复制索引并阅读源码。
- `Ragas`、`datasets`、`sentence-transformers`、Torch 不属于核心锁定依赖。缺少它们不影响 API、OCR、Vector/Hybrid 和引用安全。
- `embed_existing_chunks.py`、`tesseract_import.py`、`validate_tesseract_rag.py`、`validate_http_api_isolated.py` 是此前审计确认需保护的脚本，均已保留。
- 任何删除文档的 E2E 只可针对新建的隔离服务根；不得指向现有 `data/`、`artifacts/` 或生产 Chroma。
