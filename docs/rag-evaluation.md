# RAG Evaluation

评估工具位于 `src/evaluation.py` 和 `scripts/evaluate_retriever.py`。

## 数据状态

评估样本必须包含 `id`、`question`、`expectedChunkIds` 和
`expectedNoAnswer`，并建议补充 `expectedAnswer`、`expectedSource`、
`expectedPage`、`questionType`、`evidenceText`、`reviewStatus`。

自动生成的问题不得标记为 `Human-Validated`。正式 Ground Truth 仍需人工审核；未审核结果只能标记为 `Preliminary`。

## 指标

工具输出 Hit@1/3/5、Recall@1/3/5、MRR、No-answer Accuracy、逐题检索结果和失败原因。

示例：

```powershell
python scripts/evaluate_retriever.py `
  --cases eval/cases.json `
  --results eval/results.json `
  --output eval/report.json
```

结果应同时记录文档版本、Chunk ID、embedding 模型、Retriever 参数、运行时间和检索策略。
当前仓库尚无正式人工审核数据，因此没有可信的生产 baseline 或优化后指标可报告。

可从真实 V2 collection 生成 35 条候选集：

```powershell
python scripts/build_candidate_eval.py
```

输出的 `eval/cases_preliminary.json` 只标记为 `Preliminary` / `Pending Human Review`，不能作为正式 Ground Truth。

在同一 V2 snapshot 上运行 Vector/Hybrid 探索性对比：

```powershell
python scripts/run_retrieval_experiment.py
```

当前 29-Chunk 结果位于 `eval/retrieval_experiment_5pages_preliminary_v2.json`。
45 条题位于 `eval/cases_5pages_preliminary_v2.json`，审计位于
`eval/cases_5pages_audit.json` 和 `eval/cases_5pages_audit.md`。审计发现没有精确
重复，但 40 条正例都把真实 Chunk 短语直接放进问题，存在锚点泄漏；45 条仍为
`Pending Human Review`，因此不能宣称正式 Benchmark。
