# Student Handbook RAG

一个面向中文学生手册的本地 RAG/Agent 项目。它把 PDF、扫描页和常见文本文件转换为可追溯的页面级证据，通过 Ollama、Chroma、BM25/RRF 和 LangGraph 完成检索、回答与严格引用校验。项目的重点不是“总能回答”，而是在证据不足、引用伪造或只有目录导航时安全拒答。

## 解决的问题

- 扫描型 PDF 需要 OCR，且空白页、OCR 失败和低质量结果不能静默进入知识库。
- 检索命中不等于答案有证据；回答必须引用本轮实际展示的正文证据。
- 文档、页码和 Chunk 必须能回溯，目录标题不能冒充事实依据。
- 本地模型、向量库、原始 PDF 和密钥必须留在用户机器上，而不是进入仓库。

## 技术栈

Python 3.12、FastAPI、LangGraph、ChromaDB、Ollama、PaddleOCR 3.7、PaddlePaddle 3.3、pdfplumber、pdf2image、BM25/RRF，以及原生 HTML/CSS/JavaScript 前端。

## 系统架构

```text
PDF / DOCX / TXT / Markdown
        |
        v
解析或 PaddleOCR -> 页面质量分类 -> 仅 success 页面准入
        |                                  |
        +-> page-aware chunks -> Ollama Embedding -> Chroma V2
                                             +-> BM25 -> RRF
                                                        |
                                                        v
                                             可选 CrossEncoder
                                                        |
                                                        v
LangGraph: 意图判断 -> 检索 -> 证据审查 -> 有界重检 -> 生成 -> 引用校验
                                                        |
                                                        v
                                      FastAPI + 本地 Web 工作区
```

RAG 流程支持 Vector、BM25/Hybrid（RRF）及显式启用的本地 CrossEncoder。Agent 可以改写问题并最多按配置进行有界重检；不会无限重试。

## 核心安全设计

### OCR 页面状态与准入

| 状态 | 含义 | 进入知识库 |
|---|---|---|
| `success` | 有有效文本且结构、综合质量检查通过 | 是 |
| `blank` | 图像特征确认是真空白页 | 否 |
| `ocr_empty_nonblank` | 页面有内容但 OCR 无有效文本 | 否，保留原因 |
| `low_quality` | 有文本但结构、重复、乱码、碎片等综合指标异常 | 否，保留原因 |
| `failed` | 渲染、推理或结果解析异常 | 否，保留异常 |

空白判定结合灰度方差、前景像素、聚集像素和有效行列等特征，并采用保守策略。该门禁不能证明 OCR 的语义完全正确；没有人工 Ground Truth 时，高置信度也不等于文字正确。

### 引用安全

- 每个展示给模型的正文证据使用服务器分配的 `E#`，模型不能自行猜编号。
- `evidenceRef <-> chunkId` 双向映射，并校验文档、物理页码和 Chunk。
- 目录、标题和页码导航可帮助定位，但不进入事实证据白名单。
- 所有无效引用统一 fail-closed；一次有界重检仍无证据时返回无答案响应。
- `verified_provenance` 表示来源链路通过，不代表自动完成了语义蕴含证明。

## 目录结构

```text
src/          核心解析、OCR、检索、Agent、引用和 API
frontend/     本地 Web 工作区
scripts/      导入、诊断和评估入口（见 docs/SCRIPTS.md）
tests/        单元与集成测试
config/       可公开的默认配置
docs/         设计、评估方法与脚本说明
```

`data/`、`artifacts/`、模型权重、向量索引和原始学生手册不是源码，必须留在仓库外或保持忽略。

## 安装

要求 64 位 Python `>=3.12,<3.13`。推荐使用 [uv](https://docs.astral.sh/uv/)：

```powershell
uv sync --locked
```

`pyproject.toml` 是直接依赖来源，`uv.lock` 是锁定结果。`requirements.txt` 仅由以下命令导出，不手工维护：

```powershell
uv export --locked --format requirements.txt --no-hashes --no-emit-project --output-file requirements.txt
```

复制示例配置并填写本机值；不要提交真实 `.env`：

```powershell
Copy-Item .env.example .env
```

配置优先级是环境变量、`RAG_CONFIG_FILE` 指向的 YAML、`config/config.yaml`、内置安全默认值。

## 外部运行条件

### Ollama

启动 Ollama，并准备：

```powershell
ollama pull bge-m3
ollama pull qwen2.5:7b-instruct-q4_K_M
```

用 `OLLAMA_BASE_URL`、`OLLAMA_CHAT_MODEL`、`OLLAMA_EMBED_MODEL` 覆盖地址和模型名。模型下载量由 Ollama 版本与量化决定，不包含在仓库中。

### PaddleOCR 模型

扫描 PDF 路径使用 PaddleOCR 3.x。把以下推理目录放在项目外：

- `PP-OCRv6_medium_det_infer`
- `PP-OCRv6_medium_rec_infer`
- `PP-LCNet_x1_0_textline_ori_infer`

设置共同父目录 `RAG_PADDLE_MODEL_ROOT`，或同时设置三个 `RAG_PADDLE_*_MODEL_DIR`。CPU 路径由代码限定 `enable_mkldnn=False`；GPU 路径未完成同等级真实验收。模型未配置或不完整时会给出明确错误，普通模块导入不会下载模型。

### Poppler 与 Tesseract

PDF 图像渲染需要 Poppler。把 `pdftoppm` 加入 `PATH`，或设置 `RAG_POPPLER_PATH` 指向其 `bin` 目录。Tesseract 是独立可选导入路径：把可执行文件加入 `PATH`，或设置 `RAG_TESSERACT_CMD`；中文识别通常还需要 `chi_sim` 语言包。

## 启动

所有可写数据都应指向项目外或本机忽略目录：

```powershell
$env:RAG_SERVICE_ROOT = "$env:LOCALAPPDATA\handbook-rag\service"
uv run --locked uvicorn src.api:app --host 127.0.0.1 --port 8000
```

- 健康检查：`GET /health`
- 就绪检查：`GET /ready`
- Swagger：`/docs`
- Web 工作区：`/app/`

聊天与检索必须显式提供至少一个 Ready 文档的 `document_ids`。`POST /api/documents` 上传 PDF、DOCX、TXT、Markdown；全文 PDF 返回异步任务，可通过 `GET /api/imports/{job_id}` 查看进度。详细接口契约以 Swagger 为准。

## 文档导入示例

推荐统一使用模块入口，并把输出放到隔离目录：

```powershell
uv run --locked python -m scripts.ingest_v2 --pdf <只读PDF副本> --pages 1,2,4,10,87 --output <隔离目录>\chunks.json
uv run --locked python -m scripts.embed_existing_chunks --chunks <隔离目录>\chunks.json --index <隔离目录>\vector_db --collection smoke --summary <隔离目录>\summary.json
```

全量导入会消耗大量时间、模型资源和磁盘；先用少量代表页验证配置。脚本的读写风险和完整命令见 [docs/SCRIPTS.md](docs/SCRIPTS.md)。

## Reranker

默认生产模式是 `vector_only` 或 `hybrid`，不会伪装成已启用 Reranker。`hybrid_reranker` 只在显式设置 `RAG_RERANKER_MODEL` 时加载本地 `sentence-transformers` CrossEncoder；该重量级可选依赖不属于核心锁定环境。缺少模型或后端失败会明确报错，不静默给固定分数或回退。

本项目已用已有的本地 BGE CrossEncoder 做过有限、初步的 5 问题真实重排验证，但该小样本不是准确率结论。Ollama 中已测试的 Qwen3-Reranker GGUF 未返回可验证的 0–1 JSON 分数，不能作为通过验收的后端。

## 测试

```powershell
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:RAG_SERVICE_ROOT = "$env:LOCALAPPDATA\handbook-rag\tests"
uv run --locked python -m unittest discover -s tests -p "test_*.py"
```

真实 OCR、Ollama 和 API 验收需要相应服务与模型；测试输出应在项目外。Ragas 属于可选评估工具，不在核心依赖中，也不应为了运行核心服务而安装。

## Docker

仓库提供最小 `Dockerfile` 和 Compose 配置，模型与 Ollama 不打包进镜像。是否可用取决于本机 Docker Engine、目标平台的 PaddlePaddle wheel、外部 OCR 模型挂载及 Ollama 连通性；只有实际构建和启动成功后才能称为已验证部署。

## 已知限制

- OCR 质量门禁检测结构异常，不做语义级纠错；代表页通过不代表 339 页全部正确。
- GPU PaddleOCR 路径、不同操作系统及 Docker 部署没有与 Windows CPU 相同等级的验收。
- CrossEncoder 是可选能力，需要用户自行准备兼容环境和模型；核心安装不包含大型 Torch 依赖。
- 引用校验验证出处与允许证据，不能替代人工事实审核。
- 公开仓库不包含内部 `eval/` 数据、学生手册派生评估文本或阶段验收证据；请使用自有且获授权的数据集重新评估。

## 公开仓库边界

只提交源码、测试、公开配置示例、依赖声明和已人工复核的文档。绝不能提交 `.env`、原始 PDF、真实用户数据、`data/`、`artifacts/`、`eval/`、Chroma/SQLite、日志、OCR 中间文件、模型权重、本地虚拟环境或内部验收报告。
