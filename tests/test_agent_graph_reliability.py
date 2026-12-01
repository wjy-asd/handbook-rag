import unittest
from types import SimpleNamespace

import src.agent_graph as agent_graph


class FakeLLM:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.calls = []

    def invoke(self, prompt):
        self.calls.append(prompt)
        response = next(self.responses)
        if isinstance(response, Exception):
            raise response
        return SimpleNamespace(content=response)


class FakeEmbedding:
    def __init__(self):
        self.queries = []

    def embed_query(self, query):
        self.queries.append(query)
        return [0.1, 0.2]


class FakeRetriever:
    def __init__(self, chunks=None, error=None):
        self.chunks = chunks or [{
            "content": "学校规定内容",
            "metadata": {
                "documentId": "doc-test",
                "chunkId": "chunk-test",
                "fileName": "handbook.pdf",
                "source": "handbook.pdf",
                "pageStart": 1,
                "pageEnd": 1,
            },
        }]
        self.error = error
        self.calls = 0

    def query(self, query_embedding, top_k):
        self.calls += 1
        if self.error:
            raise self.error
        return self.chunks


class FakeBackend:
    def __init__(self, chunk_id, content):
        self.chunk_id = chunk_id
        self.content = content
        self.calls = []

    def retrieve(self, query, top_k=4):
        self.calls.append(query)
        return [{
            "content": self.content,
            "metadata": {"documentId": self.chunk_id.split(":")[0], "chunkId": self.chunk_id,
                         "fileName": "synthetic.txt", "source": "synthetic.txt", "pageStart": 1, "pageEnd": 1},
        }]


class AgentGraphReliabilityTests(unittest.TestCase):
    def setUp(self):
        self.old_llm = agent_graph.llm
        self.old_embedding = agent_graph.embedding_client
        self.old_retriever = agent_graph.chroma_client
        self.old_backend = agent_graph.retriever_backend
        self.embedding = FakeEmbedding()
        self.retriever = FakeRetriever()
        agent_graph.embedding_client = self.embedding
        agent_graph.chroma_client = self.retriever
        agent_graph.retriever_backend = None

    def tearDown(self):
        agent_graph.llm = self.old_llm
        agent_graph.embedding_client = self.old_embedding
        agent_graph.chroma_client = self.old_retriever
        agent_graph.retriever_backend = self.old_backend

    def test_evidence_enough_generates_after_one_retrieval(self):
        llm = FakeLLM([
            '{"need_retrieval": true, "rewrite_query": "转专业条件"}',
            '{"enough": true, "new_query": ""}',
            "满足相关规定。[chunkId=chunk-test]",
        ])
        agent_graph.llm = llm

        answer, _ = agent_graph.run_agent("怎么转专业？")

        self.assertEqual(answer, "满足相关规定。[chunkId=chunk-test]")
        self.assertEqual(self.retriever.calls, 1)
        self.assertEqual(len(llm.calls), 3)

    def test_insufficient_evidence_retries_with_rewritten_query(self):
        llm = FakeLLM([
            '{"need_retrieval": true, "rewrite_query": "转专业"}',
            '{"enough": false, "new_query": "转专业申请条件和流程"}',
            '{"enough": true, "new_query": ""}',
            "找到答案。[chunkId=chunk-test]",
        ])
        agent_graph.llm = llm

        answer, _ = agent_graph.run_agent("可以换专业吗？", max_retrieval_attempts=2)

        self.assertEqual(answer, "找到答案。[chunkId=chunk-test]")
        self.assertEqual(self.retriever.calls, 2)
        self.assertEqual(len(self.embedding.queries), 2)
        self.assertIn("转专业", self.embedding.queries[0])
        self.assertIn("可以换专业吗", self.embedding.queries[0])
        self.assertIn("转专业申请条件和流程", self.embedding.queries[1])
        self.assertIn("可以换专业吗", self.embedding.queries[1])

    def test_empty_rewrite_falls_back_to_original_query(self):
        llm = FakeLLM([
            '{"need_retrieval": true, "rewrite_query": ""}',
            '{"enough": false, "new_query": "合同签订日期"}',
        ])
        agent_graph.llm = llm

        state = agent_graph.run_agent_state("合同签订日期是什么？", max_retrieval_attempts=1)

        self.assertEqual(state["failure_reason"], "evidence_insufficient")
        self.assertEqual(self.embedding.queries, ["合同签订日期是什么？"])

    def test_json_parser_repairs_literal_control_chars_inside_answer_string(self):
        value = agent_graph.extract_json(
            '{"answer":"第一行\n第二行", "citationChunkIds":["chunk-test"]}'
        )

        self.assertEqual(value["answer"], "第一行\n第二行")
        self.assertEqual(value["citationChunkIds"], ["chunk-test"])

    def test_structured_answer_parser_tolerates_unescaped_quote_in_answer(self):
        value = agent_graph._extract_structured_answer(
            '{"answer":"课程“计算机应用基础"的成绩", "citationChunkIds":["chunk-test"]}'
        )

        self.assertEqual(value["answer"], "课程“计算机应用基础\"的成绩")
        self.assertEqual(value["citationChunkIds"], ["chunk-test"])

    def test_evidence_decision_parser_extracts_bounded_fields_from_wrapped_json(self):
        value = agent_graph._extract_evidence_decision(
            '说明文字\n{"enough":true,"new_query":"竞赛类别"}\n结束'
        )

        self.assertEqual(value, {"enough": True, "new_query": "竞赛类别"})

    def test_evidence_rewrite_rejects_model_explanation_as_query(self):
        self.assertEqual(
            agent_graph._safe_evidence_rewrite(
                "请确认以下补充通知是否完整：这是一段模型解释，不是检索词。",
                "蓝桥杯竞赛类别",
            ),
            "蓝桥杯竞赛类别",
        )

    def test_structured_answer_parser_accepts_prose_plus_explicit_citation_list(self):
        value = agent_graph._extract_structured_answer(
            '根据文档，具体类别仍需以目录认定为准。\n'
            '```json\n{"citationChunkIds":["chunk-test"]}\n```'
        )

        self.assertEqual(value["answer"], "根据文档，具体类别仍需以目录认定为准。")
        self.assertEqual(value["citationChunkIds"], ["chunk-test"])

    def test_wrapped_evidence_judge_repair_keeps_graph_safe(self):
        agent_graph.llm = FakeLLM([
            '{"need_retrieval":true,"rewrite_query":"竞赛规则"}',
            '候选内容相关，但请看下方决定：{"enough":true,"new_query":""}',
            '{"answer":"文档写明相关规则。","citationChunkIds":["chunk-test"]}',
        ])

        state = agent_graph.run_agent_state("竞赛规则是什么？", max_retrieval_attempts=1)

        self.assertTrue(state["info_enough"])
        self.assertEqual(state["answer_citation_status"], "verified_provenance_only")

    def test_judge_can_return_bounded_clarification(self):
        agent_graph.llm = FakeLLM([
            '{"need_retrieval":true,"rewrite_query":"竞赛二等奖分值"}',
            '{"enough":false,"new_query":"","clarification_question":"请确认是省赛还是全国总决赛？"}',
        ])

        state = agent_graph.run_agent_state("我拿二等奖有多少分？", max_retrieval_attempts=2)

        self.assertEqual(state["answer_status"], "needs_clarification")
        self.assertEqual(state["failure_reason"], "needs_clarification")
        self.assertEqual(state["final_answer"], "请确认是省赛还是全国总决赛？")

    def test_clarification_cannot_ask_user_for_the_document_rule(self):
        self.assertFalse(agent_graph._usable_clarification("请问五育分的具体加分标准是什么？"))
        self.assertTrue(agent_graph._usable_clarification("请确认是省赛还是全国总决赛？"))

    def test_category_question_does_not_require_unasked_award_conditions(self):
        agent_graph.llm = FakeLLM([
            '{"need_retrieval":true,"rewrite_query":"竞赛类别"}',
            '{"enough":true,"new_query":""}',
            '{"answer":"该项目属于学科竞赛类别。","citationChunkIds":["chunk-test"]}',
        ])

        state = agent_graph.run_agent_state("这个项目属于什么类型的竞赛？", max_retrieval_attempts=1)

        self.assertEqual(state["answer_status"], "structured")
        self.assertEqual(state["answer_citation_status"], "verified_provenance_only")

    def test_short_evidence_ref_maps_to_full_chunk_id(self):
        agent_graph.llm = FakeLLM([
            '{"need_retrieval":true,"rewrite_query":"竞赛类别"}',
            '{"enough":true,"new_query":""}',
            '{"answer":"该项目属于学科竞赛类别。","citationRefs":["E1"]}',
        ])

        state = agent_graph.run_agent_state("这个项目属于什么类型的竞赛？", max_retrieval_attempts=1)

        self.assertEqual(state["evidence_ref_map"]["E1"], "chunk-test")
        self.assertEqual(state["answer_citation_refs"], ["E1"])
        self.assertEqual(state["answer_citation_ids"], ["chunk-test"])
        self.assertEqual(state["answer_citation_status"], "verified_provenance_only")

    def test_generation_prompt_uses_reverse_map_and_excludes_navigation(self):
        navigation = {
            "content": "第一章 学籍管理",
            "metadata": {
                "documentId": "doc-test", "chunkId": "nav-1",
                "fileName": "handbook.pdf", "source": "handbook.pdf",
                "pageStart": 5, "pageEnd": 5, "heading": "第一章 学籍管理",
            },
        }
        body = {
            "content": "学生申请转专业须完成规定的必修课程。",
            "metadata": {
                "documentId": "doc-test", "chunkId": "body-1",
                "fileName": "handbook.pdf", "source": "handbook.pdf",
                "pageStart": 6, "pageEnd": 6, "heading": "转专业条件",
            },
        }
        self.retriever = FakeRetriever(chunks=[navigation, body])
        agent_graph.chroma_client = self.retriever
        agent_graph.llm = FakeLLM([
            '{"need_retrieval":true,"rewrite_query":"转专业条件"}',
            '{"enough":true,"new_query":""}',
            '{"answer":"申请转专业须完成规定的必修课程。","citationRefs":["E1"]}',
        ])

        state = agent_graph.run_agent_state("转专业需要什么条件？", max_retrieval_attempts=1)

        self.assertEqual(state["evidence_ref_map"], {"E1": "body-1"})
        self.assertEqual(state["chunk_id_to_ref"], {"body-1": "E1"})
        self.assertIn("evidenceRef=E1; evidenceRole=content", agent_graph.llm.calls[2])
        self.assertNotIn("第一章 学籍管理", agent_graph.llm.calls[2])
        self.assertEqual(state["answer_citation_ids"], ["body-1"])
        self.assertEqual(state["answer_citation_status"], "verified_provenance_only")

    def test_navigation_only_results_retry_once_then_refuse(self):
        navigation = {
            "content": "第一章 学籍管理",
            "metadata": {
                "documentId": "doc-test", "chunkId": "nav-1",
                "fileName": "handbook.pdf", "source": "handbook.pdf",
                "pageStart": 5, "pageEnd": 5, "heading": "第一章 学籍管理",
            },
        }
        self.retriever = FakeRetriever(chunks=[navigation])
        agent_graph.chroma_client = self.retriever
        agent_graph.llm = FakeLLM([
            '{"need_retrieval":true,"rewrite_query":"转专业条件"}',
        ])

        state = agent_graph.run_agent_state("转专业需要什么条件？", max_retrieval_attempts=2)

        self.assertEqual(state["final_answer"], agent_graph.NO_ANSWER_MESSAGE)
        self.assertEqual(state["failure_reason"], "evidence_insufficient")
        self.assertEqual(state["retrieval_attempts"], 2)
        self.assertEqual(self.retriever.calls, 2)
        self.assertEqual(len(agent_graph.llm.calls), 1)

    def test_navigation_citation_triggers_one_retrieval_and_rebuilds_maps(self):
        navigation = {
            "content": "第一章 学籍管理",
            "metadata": {
                "documentId": "doc-test", "chunkId": "nav-1",
                "fileName": "handbook.pdf", "source": "handbook.pdf",
                "pageStart": 5, "pageEnd": 5, "heading": "第一章 学籍管理",
            },
        }
        first_body = {
            "content": "本章包含学籍管理规定。",
            "metadata": {
                "documentId": "doc-test", "chunkId": "body-1",
                "fileName": "handbook.pdf", "source": "handbook.pdf",
                "pageStart": 6, "pageEnd": 6,
            },
        }
        second_body = {
            "content": "学生申请转专业须完成规定的必修课程。",
            "metadata": {
                "documentId": "doc-test", "chunkId": "body-2",
                "fileName": "handbook.pdf", "source": "handbook.pdf",
                "pageStart": 7, "pageEnd": 7,
            },
        }

        class SequenceRetriever:
            def __init__(self):
                self.calls = 0

            def query(self, query_embedding, top_k):
                self.calls += 1
                return [navigation, first_body] if self.calls == 1 else [second_body]

        sequence = SequenceRetriever()
        agent_graph.chroma_client = sequence
        agent_graph.llm = FakeLLM([
            '{"need_retrieval":true,"rewrite_query":"转专业条件"}',
            '{"enough":true,"new_query":""}',
            '{"answer":"学籍管理见第一章。","citationChunkIds":["nav-1"]}',
            '{"enough":true,"new_query":""}',
            '{"answer":"申请转专业须完成规定的必修课程。","citationRefs":["E1"]}',
        ])

        state = agent_graph.run_agent_state("转专业需要什么条件？", max_retrieval_attempts=2)

        self.assertEqual(sequence.calls, 2)
        self.assertEqual(state["citation_retry_count"], 1)
        self.assertEqual(state["retrieval_attempts"], 2)
        self.assertEqual(state["evidence_ref_map"], {"E1": "body-2"})
        self.assertEqual(state["chunk_id_to_ref"], {"body-2": "E1"})
        self.assertEqual(state["answer_citation_ids"], ["body-2"])
        self.assertEqual(state["answer_citation_status"], "verified_provenance_only")
        self.assertEqual(state["final_answer"], "申请转专业须完成规定的必修课程。")

    def test_navigation_citation_at_limit_fails_closed(self):
        navigation = {
            "content": "第一章 学籍管理",
            "metadata": {
                "documentId": "doc-test", "chunkId": "nav-1",
                "fileName": "handbook.pdf", "source": "handbook.pdf",
                "pageStart": 5, "pageEnd": 5, "heading": "第一章 学籍管理",
            },
        }
        body = {
            "content": "本章包含学籍管理规定。",
            "metadata": {
                "documentId": "doc-test", "chunkId": "body-1",
                "fileName": "handbook.pdf", "source": "handbook.pdf",
                "pageStart": 6, "pageEnd": 6,
            },
        }
        self.retriever = FakeRetriever(chunks=[navigation, body])
        agent_graph.chroma_client = self.retriever
        agent_graph.llm = FakeLLM([
            '{"need_retrieval":true,"rewrite_query":"转专业条件"}',
            '{"enough":true,"new_query":""}',
            '{"answer":"学籍管理见第一章。","citationChunkIds":["nav-1"]}',
        ])

        state = agent_graph.run_agent_state("转专业需要什么条件？", max_retrieval_attempts=1)

        self.assertEqual(state["answer_citation_status"], "navigation_only_citation")
        self.assertEqual(state["failure_reason"], "answer_citation_navigation_only")
        self.assertEqual(state["final_answer"], agent_graph.NO_ANSWER_MESSAGE)
        self.assertEqual(state["citation_retry_count"], 0)

    def test_missing_rule_condition_is_detected_without_selecting_a_branch(self):
        chunks = [{"content": "国家级银奖：701元；省级银奖：103元；校级银奖：29元。", "metadata": {}}]
        result = agent_graph._missing_rule_condition("我获得银奖有多少钱？", [], chunks)
        self.assertIsNotNone(result)
        self.assertIn("国家级", result["clarification"])

    def test_rule_condition_is_not_flagged_when_level_is_given(self):
        chunks = [{"content": "国家级银奖：701元；省级银奖：103元；校级银奖：29元。", "metadata": {}}]
        self.assertIsNone(agent_graph._missing_rule_condition("我获得国家级银奖有多少钱？", [], chunks))

    def test_competition_stage_alias_satisfies_rule_level_condition(self):
        chunks = [{"content": "国家级银奖：701元；省级银奖：103元；校级银奖：29元。", "metadata": {}}]
        self.assertIsNone(agent_graph._missing_rule_condition("我参加了省赛，奖金有多少钱？", [], chunks))

    def test_invalid_judge_can_use_only_strong_direct_evidence_recovery(self):
        self.retriever = FakeRetriever(chunks=[{
            "content": "示例规则：代表学校参加区域级模拟活动者，每次加2个测试积分。",
            "metadata": {"documentId": "doc-test", "chunkId": "chunk-test", "fileName": "rules.txt",
                          "source": "rules.txt", "pageStart": 187, "pageEnd": 189},
        }])
        agent_graph.chroma_client = self.retriever
        agent_graph.llm = FakeLLM([
            '{"need_retrieval":true,"rewrite_query":"区域级示例活动积分"}',
            "不是JSON",
            "仍然不是JSON",
            '{"answer":"代表学校参加区域级模拟活动者，每次加2个测试积分。","citationRefs":["E1"]}',
        ])

        state = agent_graph.run_agent_state(
            "我代表学校参加区域级模拟活动，但是没有获奖，可以加多少测试积分？", max_retrieval_attempts=1)

        self.assertEqual(state["evidence_guard"], "direct_phrase_recovery")
        self.assertEqual(state["answer_citation_status"], "verified_provenance_only")

    def test_team_reward_does_not_become_personal_amount(self):
        chunks = [{"content": "示例活动团队奖励701元。", "metadata": {}}]
        result = agent_graph._team_person_scope_ambiguity("是不是我一个人能拿701元？", chunks)
        self.assertIsNotNone(result)

    def test_generation_cannot_select_one_unresolved_rule_branch(self):
        self.retriever = FakeRetriever(chunks=[{
            "content": "国家级银奖：701元；省级银奖：103元；校级银奖：29元。",
            "metadata": {"documentId": "doc-test", "chunkId": "chunk-test", "fileName": "rules.txt",
                          "source": "rules.txt", "pageStart": 313, "pageEnd": 313},
        }])
        agent_graph.chroma_client = self.retriever
        agent_graph.llm = FakeLLM([
            '{"need_retrieval":true,"rewrite_query":"银奖奖金"}',
            '{"enough":true,"new_query":""}',
            '{"answer":"根据示例规则可以获得701元。","citationRefs":["E1"]}',
        ])

        state = agent_graph.run_agent_state("我获得银奖有多少钱？", max_retrieval_attempts=1)

        self.assertNotIn("701元", state["final_answer"])
        self.assertIn("多个适用条件", state["final_answer"])
        self.assertEqual(state["answer_citation_status"], "verified_provenance_only")

    def test_short_clarification_reply_is_attached_to_previous_question(self):
        agent_graph.llm = FakeLLM([
            '{"enough":true,"new_query":""}',
            '{"answer":"省级银奖对应文档规定的金额。","citationRefs":["E1"]}',
        ])

        state = agent_graph.run_agent_state(
            "省级",
            [{"role": "user", "content": "我拿银奖有多少钱？"},
             {"role": "assistant", "content": "请确认适用的条件或档次？"}],
            max_retrieval_attempts=1,
        )

        self.assertIn("我拿银奖有多少钱", state["query"])

    def test_clarification_nonanswer_preserves_previous_information_need(self):
        agent_graph.llm = FakeLLM([
            '{"enough":true,"new_query":""}',
            '{"answer":"现有文档只能确认存在多种竞赛等级，具体分值仍需赛事级别。","citationChunkIds":["chunk-test"]}',
        ])

        state = agent_graph.run_agent_state(
            "不知道",
            [{"role": "user", "content": "我拿了二等奖，可以加多少分？"},
             {"role": "assistant", "content": "请确认是省赛还是全国总决赛？"}],
            max_retrieval_attempts=1,
        )

        self.assertIn("我拿了二等奖", state["query"])
        self.assertEqual(state["retrieve_query"], "我拿了二等奖，可以加多少分？")

    def test_request_local_backend_does_not_use_shared_retriever(self):
        backend_a = FakeBackend("doc-a:chunk", "Alpha 规定为蓝色窗口。")
        backend_b = FakeBackend("doc-b:chunk", "Beta 规定为绿色窗口。")
        agent_graph.configure_retriever(backend_b)
        agent_graph.llm = FakeLLM([
            '{"need_retrieval": true, "rewrite_query": "窗口颜色"}',
            '{"enough": true, "new_query": ""}',
            '{"answer":"Alpha 为蓝色窗口。", "citationChunkIds":["doc-a:chunk"]}',
            '{"need_retrieval": true, "rewrite_query": "窗口颜色"}',
            '{"enough": true, "new_query": ""}',
            '{"answer":"Beta 为绿色窗口。", "citationChunkIds":["doc-b:chunk"]}',
        ])

        first = agent_graph.run_agent_state("窗口颜色是什么？", retriever_backend_override=backend_a)
        second = agent_graph.run_agent_state("窗口颜色是什么？", retriever_backend_override=backend_b)

        self.assertEqual(first["citations"][0]["documentId"], "doc-a")
        self.assertEqual(second["citations"][0]["documentId"], "doc-b")

    def test_max_attempts_returns_refusal_without_third_retrieval(self):
        llm = FakeLLM([
            '{"need_retrieval": true, "rewrite_query": "奖学金"}',
            '{"enough": false, "new_query": "奖学金申请条件"}',
            '{"enough": false, "new_query": "奖学金评定条件"}',
        ])
        agent_graph.llm = llm

        answer, _ = agent_graph.run_agent("奖学金怎么申请？", max_retrieval_attempts=2)

        self.assertEqual(answer, agent_graph.NO_ANSWER_MESSAGE)
        self.assertEqual(self.retriever.calls, 2)
        self.assertEqual(len(llm.calls), 3)

    def test_invalid_evidence_json_does_not_allow_generation(self):
        llm = FakeLLM([
            '{"need_retrieval": true, "rewrite_query": "处分规定"}',
            "这不是合法 JSON",
        ])
        agent_graph.llm = llm

        answer, _ = agent_graph.run_agent("处分有哪些规定？")

        self.assertEqual(answer, agent_graph.EVIDENCE_DECISION_FAILURE_MESSAGE)
        self.assertEqual(self.retriever.calls, 1)
        self.assertEqual(len(llm.calls), 3)

    def test_retriever_error_is_not_reported_as_knowledge_gap(self):
        retriever = FakeRetriever(error=RuntimeError("isolated retriever failure"))
        llm = FakeLLM(['{"need_retrieval": true, "rewrite_query": "考勤"}'])
        agent_graph.chroma_client = retriever
        agent_graph.llm = llm

        answer, _ = agent_graph.run_agent("考勤规定是什么？")

        self.assertEqual(answer, agent_graph.RETRIEVAL_FAILURE_MESSAGE)
        self.assertEqual(retriever.calls, 1)

    def test_evidence_model_error_is_not_reported_as_knowledge_gap(self):
        llm = FakeLLM([
            '{"need_retrieval": true, "rewrite_query": "学籍"}',
            RuntimeError("isolated model failure"),
        ])
        agent_graph.llm = llm

        answer, _ = agent_graph.run_agent("学籍规定是什么？")

        self.assertEqual(answer, agent_graph.EVIDENCE_DECISION_FAILURE_MESSAGE)
        self.assertEqual(self.retriever.calls, 1)

    def test_invalid_intent_json_uses_explicit_failure_branch(self):
        llm = FakeLLM(["not json"])
        agent_graph.llm = llm

        answer, _ = agent_graph.run_agent("这是一个问题")

        self.assertEqual(answer, agent_graph.DECISION_FAILURE_MESSAGE)
        self.assertEqual(self.retriever.calls, 0)

    def test_valid_no_retrieval_question_keeps_existing_strategy(self):
        llm = FakeLLM([
            '{"need_retrieval": false, "rewrite_query": ""}',
            "这是闲聊回答。",
        ])
        agent_graph.llm = llm

        answer, _ = agent_graph.run_agent("你好")

        self.assertEqual(answer, "这是闲聊回答。")
        self.assertEqual(self.retriever.calls, 0)

    def test_factual_question_cannot_bypass_retrieval_when_intent_says_false(self):
        llm = FakeLLM([
            '{"need_retrieval": false, "rewrite_query": ""}',
            '{"enough": false, "new_query": "未知事实"}',
        ])
        agent_graph.llm = llm

        answer, _ = agent_graph.run_agent("量子力学的最新奖项是什么？", max_retrieval_attempts=1)

        self.assertEqual(answer, agent_graph.NO_ANSWER_MESSAGE)
        self.assertEqual(self.retriever.calls, 1)

    def test_structured_generation_uses_verified_context_ids(self):
        llm = FakeLLM([
            '{"need_retrieval": true, "rewrite_query": "制度"}',
            '{"enough": true, "new_query": ""}',
            '{"answer":"依据制度回答", "citationChunkIds":["chunk-test"]}',
        ])
        agent_graph.llm = llm

        state = agent_graph.run_agent_state("制度是什么？")

        self.assertEqual(state["final_answer"], "依据制度回答")
        self.assertEqual(state["answer_status"], "structured")
        self.assertEqual(state["answer_citation_status"], "verified_provenance_only")

    def test_generation_contract_failure_is_distinct_from_citation_failure(self):
        llm = FakeLLM([
            '{"need_retrieval": true, "rewrite_query": "制度"}',
            '{"enough": true, "new_query": ""}',
            '不是 JSON',
            '仍然不是 JSON',
        ])
        agent_graph.llm = llm

        state = agent_graph.run_agent_state("制度是什么？")

        self.assertEqual(state["failure_reason"], "generation_json_invalid")
        self.assertEqual(state["answer_citation_status"], "not_run_generation_failure")
        self.assertEqual(state["final_answer"], agent_graph.GENERATION_JSON_FAILURE_MESSAGE)

    def test_generation_schema_requires_answer_and_citation_fields(self):
        self.assertEqual(
            agent_graph.GENERATION_SCHEMA["required"],
            ["answer", "citationRefs"],
        )
        self.assertFalse(agent_graph.GENERATION_SCHEMA["additionalProperties"])

    def test_direct_retrieved_phrase_recovers_judge_false_negative(self):
        self.retriever = FakeRetriever(chunks=[{
            "content": "学校校庆日为12月26日。",
            "metadata": {
                "documentId": "doc-test", "chunkId": "chunk-test",
                "fileName": "handbook.pdf", "source": "handbook.pdf",
                "pageStart": 56, "pageEnd": 56,
            },
        }])
        agent_graph.chroma_client = self.retriever
        agent_graph.llm = FakeLLM([
            '{"need_retrieval": true, "rewrite_query": "校庆日"}',
            '{"enough": false, "new_query": "校庆日期"}',
            '{"answer":"学校校庆日是12月26日", "citationChunkIds":["chunk-test"]}',
        ])

        state = agent_graph.run_agent_state("学校校庆日是哪一天？")

        self.assertEqual(state["final_answer"], "学校校庆日是12月26日")
        self.assertEqual(state["evidence_guard"], "direct_phrase_recovery")
        self.assertEqual(self.retriever.calls, 1)

    def test_direct_phrase_guard_does_not_promote_generic_rule_to_personal_fact(self):
        self.retriever = FakeRetriever(chunks=[{
            "content": "课程成绩由平时成绩和期末考核成绩组成。",
            "metadata": {
                "documentId": "doc-test", "chunkId": "chunk-test",
                "fileName": "handbook.pdf", "source": "handbook.pdf",
                "pageStart": 10, "pageEnd": 10,
            },
        }])
        agent_graph.chroma_client = self.retriever
        agent_graph.llm = FakeLLM([
            '{"need_retrieval": true, "rewrite_query": "个人成绩"}',
            '{"enough": false, "new_query": "个人成绩查询"}',
        ])

        state = agent_graph.run_agent_state("我这学期的各科成绩分别是多少？", max_retrieval_attempts=1)

        self.assertEqual(state["final_answer"], agent_graph.NO_ANSWER_MESSAGE)
        self.assertIsNone(state["evidence_guard"])
        self.assertEqual(state["failure_reason"], "evidence_insufficient")

    def test_current_scope_without_current_evidence_cannot_generate(self):
        self.retriever = FakeRetriever(chunks=[{
            "content": "宿舍大门06:30开门，23:30关门。",
            "metadata": {
                "documentId": "doc-test", "chunkId": "chunk-test",
                "fileName": "handbook.pdf", "source": "handbook.pdf",
                "pageStart": 282, "pageEnd": 282,
            },
        }])
        agent_graph.chroma_client = self.retriever
        agent_graph.llm = FakeLLM([
            '{"need_retrieval": true, "rewrite_query": "明天宿舍安排"}',
            '{"enough": true, "new_query": "明天宿舍安排"}',
        ])

        state = agent_graph.run_agent_state("明天宿舍是否会提前关闭？", max_retrieval_attempts=1)

        self.assertEqual(state["final_answer"], agent_graph.NO_ANSWER_MESSAGE)
        self.assertEqual(state["failure_reason"], "evidence_insufficient")
        self.assertEqual(len(agent_graph.llm.calls), 2)

    def test_missing_citation_metadata_does_not_generate_traceability_claim(self):
        self.retriever = FakeRetriever(chunks=[{"content": "旧索引内容", "metadata": {"page": 1}}])
        agent_graph.chroma_client = self.retriever
        llm = FakeLLM([
            '{"need_retrieval": true, "rewrite_query": "制度"}',
            '{"enough": true, "new_query": ""}',
        ])
        agent_graph.llm = llm

        answer, _ = agent_graph.run_agent("制度是什么？")

        self.assertEqual(answer, agent_graph.CITATION_FAILURE_MESSAGE)
        self.assertEqual(len(llm.calls), 2)

    def test_multi_question_answers_supported_part_and_marks_unknown_part(self):
        llm = FakeLLM([
            '{"need_retrieval": true, "rewrite_query": "宿舍关门时间 特殊安排"}',
            '{"enough": true, "new_query": ""}',
            '[{"question":"宿舍几点关门","supported":true,"citationChunkIds":["chunk-test"],"reason":"原文写明23:30"},{"question":"明天是否提前关闭","supported":false,"citationChunkIds":[],"reason":"没有明日安排"}]',
            '{"answer":"宿舍通常23:30关门。现有文档没有足够资料回答明天是否提前关闭。","citationChunkIds":["chunk-test"]}',
        ])
        agent_graph.llm = llm

        state = agent_graph.run_agent_state("宿舍几点关门？明天是否提前关闭？", max_retrieval_attempts=1)

        self.assertEqual(state["answer_status"], "partially_answered")
        self.assertEqual(state["answer_citation_status"], "verified_provenance_only")
        self.assertEqual(len(state["subquestion_judgments"]), 2)
        self.assertEqual(state["subquestion_judgments"][1]["supported"], False)

    def test_multi_question_invalid_coverage_fails_closed(self):
        agent_graph.llm = FakeLLM([
            '{"need_retrieval": true, "rewrite_query": "宿舍"}',
            '{"enough": true, "new_query": ""}',
            'not a JSON list',
        ])

        state = agent_graph.run_agent_state("宿舍几点关门？明天是否提前关闭？", max_retrieval_attempts=1)

        self.assertEqual(state["failure_reason"], "evidence_decision_invalid")
        self.assertEqual(state["final_answer"], agent_graph.EVIDENCE_DECISION_FAILURE_MESSAGE)

    def test_multi_question_invalid_subquestion_id_is_downgraded(self):
        agent_graph.llm = FakeLLM([
            '{"need_retrieval": true, "rewrite_query": "宿舍"}',
            '{"enough": true, "new_query": ""}',
            '[{"question":"宿舍几点关门","supported":true,"citationChunkIds":["not-in-context"],"reason":"错误引用"},{"question":"明天是否提前关闭","supported":false,"citationChunkIds":[],"reason":"无证据"}]',
        ])

        state = agent_graph.run_agent_state("宿舍几点关门？明天是否提前关闭？", max_retrieval_attempts=1)

        self.assertEqual(state["failure_reason"], "evidence_insufficient")
        self.assertTrue(all(not item["supported"] for item in state["subquestion_judgments"]))

    def test_metric_mismatch_is_detected_without_inferring_a_value(self):
        self.assertTrue(agent_graph._metric_mismatch(
            "示例活动奖金是多少？", "可以获得8个测试积分。"))
        self.assertFalse(agent_graph._metric_mismatch(
            "示例活动奖金是多少？", "示例活动奖金为8元。"))


if __name__ == "__main__":
    unittest.main()
