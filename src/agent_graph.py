# -*- coding: utf-8 -*-
"""
LangGraph Agent 智能体
✅ vector_store.py、embedding.py 完全不改动
✅ 使用本机已存在模型：qwen2.5:7b-instruct-q4_K_M + bge-m3:latest
✅ 修复：上下文记忆生效 + 实时星期准确获取 + JSON容错
"""
from typing import Any, Dict, TypedDict, List, Optional
from langgraph.graph import StateGraph, END
from langchain_ollama import ChatOllama
import json
import re
import os
from datetime import datetime

from src.vector_store import ChromaStore
from src.embedding import OllamaEmbedding
from src.citation import (
    assign_evidence_refs,
    build_evidence_ref_maps,
    build_citations,
    classify_evidence_role,
    resolve_evidence_refs,
    validate_citations,
    validate_answer_citations,
    resolve_citation_ids,
)
from src.llm_provider import make_deepseek, provider_for_role

# ========== 模型配置（和你本地ollama list保持一致） ==========
MODEL_NAME = "qwen2.5:7b-instruct-q4_K_M"
EMBED_MODEL = "bge-m3:latest"
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
DEFAULT_MAX_RETRIEVAL_ATTEMPTS = 2

NO_ANSWER_MESSAGE = "当前选定文档中暂无足够资料回答该问题。"
DECISION_FAILURE_MESSAGE = "暂时无法可靠判断该问题的检索范围，请稍后重试。"
RETRIEVAL_FAILURE_MESSAGE = "知识库检索服务暂时不可用，请稍后重试。"
EVIDENCE_DECISION_FAILURE_MESSAGE = "暂时无法可靠判断检索证据是否足够，请稍后重试。"
CITATION_FAILURE_MESSAGE = "检索到的内容来源信息不完整，暂不能安全生成可追溯答案。"
ANSWER_CITATION_REQUIRED_MESSAGE = "回答缺少可验证的证据引用，暂不能安全生成答案。"
CLARIFICATION_MESSAGE = "请补充必要条件后，我再根据当前文档继续判断。"
GENERATION_JSON_FAILURE_MESSAGE = "模型未返回可验证的结构化答案，本次未生成答案。"
GENERATION_ANSWER_MISSING_MESSAGE = "模型返回的答案字段不完整，本次未生成答案。"
GENERATION_CITATION_MISSING_MESSAGE = "模型未返回可验证的引用列表，本次未生成答案。"

GENERATION_SCHEMA = {
    "type": "object",
    "properties": {
        "answer": {"type": "string"},
        "citationRefs": {"type": "array", "items": {"type": "string", "pattern": "^E[1-9][0-9]*$"}},
    },
    "required": ["answer", "citationRefs"],
    "additionalProperties": False,
}
# ==========================================================

llm = ChatOllama(
    model=MODEL_NAME,
    base_url=OLLAMA_BASE_URL,
    temperature=0.1
)
# The normal ``llm`` remains the shared intent/judge client.  Generation uses
# a separate schema-constrained client only when the module client is still
# the default one.  Tests and callers that replace ``llm`` therefore keep
# their existing injection contract.
_default_llm = llm
_schema_generation_llm = None
_deepseek_models = {}


def _provider_model(role: str, use_schema: bool = False):
    """Select a node-level provider while preserving test/client injection."""
    provider = provider_for_role(role)
    if provider == "local":
        return _generation_model(use_schema) if role == "generation" else llm
    key = (role, bool(use_schema))
    if key not in _deepseek_models:
        _deepseek_models[key] = make_deepseek(role, json_output=use_schema)
    return _deepseek_models[key]


def _generation_model(use_schema: bool = True):
    global _schema_generation_llm
    if llm is not _default_llm or not use_schema:
        return llm
    if _schema_generation_llm is None:
        _schema_generation_llm = ChatOllama(
            model=MODEL_NAME,
            base_url=OLLAMA_BASE_URL,
            temperature=0.0,
            format=GENERATION_SCHEMA,
        )
    return _schema_generation_llm


def _response_text(response: Any) -> str:
    """Normalize ChatOllama AIMessage and test/fallback responses."""
    if isinstance(response, dict):
        return json.dumps(response, ensure_ascii=False)
    content = getattr(response, "content", response)
    if isinstance(content, list):
        return "".join(str(item.get("text", item)) if isinstance(item, dict) else str(item)
                       for item in content)
    return str(content or "")
# Delay opening Chroma until a retrieval is actually requested.  This keeps
# importing the graph side-effect free and makes isolated graph tests possible.
chroma_client = None
embedding_client = None
retriever_backend = None

# 状态定义
class AgentState(TypedDict):
    query: str
    chat_history: List[dict]
    need_retrieval: Optional[bool]
    retrieve_query: Optional[str]
    context_chunks: Optional[List[dict]]
    info_enough: Optional[bool]
    final_answer: Optional[str]
    retrieval_attempts: int
    retrieval_retries: int
    max_retrieval_attempts: int
    failure_reason: Optional[str]
    citations: Optional[List[dict]]
    citation_status: Optional[str]
    answer_citation_status: Optional[str]
    answer_citation_ids: Optional[List[str]]
    answer_citation_refs: Optional[List[str]]
    evidence_ref_map: Optional[Dict[str, str]]
    chunk_id_to_ref: Optional[Dict[str, str]]
    citation_retry_pending: bool
    citation_retry_count: int
    answer_status: Optional[str]
    clarification_question: Optional[str]
    evidence_guard: Optional[str]
    subquestion_judgments: Optional[List[dict]]
    retriever_backend: Optional[Any]


def get_weekday() -> str:
    """获取真实本地今天星期几"""
    week_map = {0: "星期一", 1: "星期二", 2: "星期三", 3: "星期四", 4: "星期五", 5: "星期六", 6: "星期日"}
    return week_map[datetime.now().weekday()]


def extract_json(text: str):
    """提取JSON，清洗全角符号，解析失败返回默认值"""
    # 全角符号替换为半角
    text = text.replace("：", ":").replace("，", ",").replace("“", '"').replace("”", '"')
    match = re.search(r'\{.*?\}', text, re.S)
    if match:
        json_str = match.group()
        try:
            return json.loads(json_str)
        except Exception:
            # Small local chat models sometimes emit literal newlines/tabs
            # inside a JSON string. Escape only those control characters while
            # respecting quoted strings; do not alter IDs or other content.
            repaired = []
            in_string = False
            escaped = False
            for char in json_str:
                if char == '"' and not escaped:
                    in_string = not in_string
                if in_string and char == "\n":
                    repaired.append("\\n")
                elif in_string and char == "\r":
                    repaired.append("\\r")
                elif in_string and char == "\t":
                    repaired.append("\\t")
                else:
                    repaired.append(char)
                if char == "\\" and not escaped:
                    escaped = True
                else:
                    escaped = False
            try:
                return json.loads("".join(repaired))
            except Exception:
                pass
    return None


def _extract_structured_answer(text: str):
    """Tolerate local-model quote/control drift without widening citations."""
    parsed = extract_json(text)
    if isinstance(parsed, dict) and isinstance(parsed.get("answer"), str):
        if isinstance(parsed.get("citationRefs"), list) and all(isinstance(item, str) for item in parsed["citationRefs"]):
            return parsed
        if isinstance(parsed.get("citationChunkIds"), list) and all(isinstance(item, str) for item in parsed["citationChunkIds"]):
            return parsed
    match = re.search(
        r'"answer"\s*:\s*"(?P<answer>.*?)"\s*,\s*"(?:citationRefs|citationChunkIds)"\s*:\s*\[(?P<ids>.*?)\]',
        text or "", re.S)
    if match:
        answer = match.group("answer").replace("\\n", "\n").replace("\\\"", '"')
        ids = re.findall(r'"([^"\r\n]*)"', match.group("ids"))
        key = "citationRefs" if "citationRefs" in match.group(0) else "citationChunkIds"
        return {"answer": answer, key: ids}

    # Some local models put the answer in prose and emit a second JSON object
    # containing only citationChunkIds.  Keep the prose as-is, but accept IDs
    # only from that explicit list; the normal provenance validator still
    # checks every ID against the current context.
    ids_match = re.search(
        r'"(?:citationRefs|citationChunkIds)"\s*:\s*\[(?P<ids>.*?)\]', text or "", re.S)
    if ids_match:
        ids = re.findall(r'"([^"\r\n]*)"', ids_match.group("ids"))
        prose = re.sub(r'```(?:json)?|```', "", (text or "")[:ids_match.start()])
        prose = re.sub(r"[\r\n]\s*\{\s*$", "", prose)
        prose = prose.lstrip("{ \t\r\n").strip()
        if prose and ids:
            key = "citationRefs" if "citationRefs" in ids_match.group(0) else "citationChunkIds"
            return {"answer": prose, key: ids}

    # Backward-compatible parsing for the legacy explicit citation tag.  The
    # tag is still treated as a model-selected ID and is later checked against
    # the current context allow-list; it is not inferred from candidate data.
    legacy_ids = re.findall(r"\[chunkId=([^\]]+)\]", text or "")
    if legacy_ids:
        answer = (text or "").strip()
        if answer:
            return {"answer": answer, "citationChunkIds": legacy_ids}
    return None


def _extract_evidence_decision(text: str):
    """Extract only the bounded Judge decision fields from model drift.

    A Judge response may contain an explanation around its JSON.  We accept
    only an explicit boolean ``enough`` and a string ``new_query``; this does
    not decide evidence sufficiency itself and never changes the candidate
    context or citation allow-list.
    """
    parsed = extract_json(text)
    if isinstance(parsed, dict) and isinstance(parsed.get("enough"), bool):
        new_query = parsed.get("new_query", "")
        if not isinstance(new_query, str):
            return None
        clarification = parsed.get("clarification_question", "")
        if clarification and not isinstance(clarification, str):
            return None
        return parsed
    match = re.search(r'"enough"\s*:\s*(true|false)', text or "", re.I)
    if not match:
        return None
    query_match = re.search(
        r'"new_query"\s*:\s*"(?P<query>(?:\\.|[^"\\])*)"',
        text or "", re.S)
    new_query = ""
    if query_match:
        try:
            new_query = json.loads('"' + query_match.group("query") + '"')
        except Exception:
            new_query = query_match.group("query")
    return {"enough": match.group(1).lower() == "true", "new_query": new_query}


def _structured_citation_values(value: Any):
    if not isinstance(value, dict) or not isinstance(value.get("answer"), str):
        return None, None
    if isinstance(value.get("citationRefs"), list) and all(isinstance(item, str) for item in value["citationRefs"]):
        return "refs", value["citationRefs"]
    if isinstance(value.get("citationChunkIds"), list) and all(isinstance(item, str) for item in value["citationChunkIds"]):
        return "ids", value["citationChunkIds"]
    return None, None


def _max_attempts(state: AgentState) -> int:
    """Return a safe total-attempt limit, with one attempt as the floor."""
    try:
        return max(1, int(state.get("max_retrieval_attempts", DEFAULT_MAX_RETRIEVAL_ATTEMPTS)))
    except (TypeError, ValueError):
        return DEFAULT_MAX_RETRIEVAL_ATTEMPTS


def _set_failure(state: AgentState, reason: str, message: str) -> AgentState:
    state["failure_reason"] = reason
    state["final_answer"] = message
    return state


def _factual_chunks(chunks: List[dict]) -> List[dict]:
    """Return only chunks that can support factual answer generation."""
    return [
        chunk for chunk in chunks or []
        if classify_evidence_role(chunk) == "content"
    ]


def _safe_non_retrieval_query(query: str) -> bool:
    """Allow only bounded conversational/time intents to bypass evidence."""
    text = (query or "").strip().lower()
    if any(token in text for token in ["星期几", "几号", "今天日期", "现在几点"]):
        return True
    return text in {"你好", "您好", "嗨", "hello", "hi", "谢谢", "谢谢你", "再见"}


def _is_clarification_nonanswer(query: str) -> bool:
    """Recognize a user's inability to supply a requested discriminator."""
    text = re.sub(r"[，。！？!?、\s]", "", (query or "").strip().lower())
    return text in {"不知道", "不清楚", "不确定", "不知道具体级别", "不清楚具体级别"}


def _usable_clarification(question: str) -> bool:
    """Accept only questions asking for user-provided discriminators."""
    text = re.sub(r"\s+", "", (question or "").strip())
    if not text or len(text) > 120:
        return False
    forbidden = ("标准是什么", "规定是什么", "答案是什么", "分值是多少", "加分标准", "具体规则",
                 "转换为JSON", "转换成JSON", "JSON格式", "附加信息", "重新描述问题",
                 "是否需要了解", "需要了解", "请确认需要", "需要哪些", "哪些具体信息", "相关信息")
    if any(marker in text for marker in forbidden):
        return False
    discriminators = ("请确认", "哪个", "哪一", "哪种", "是…还是", "是还是",
                      "提供证书", "提供日期", "说明版本", "具体阶段", "具体岗位")
    return any(marker in text for marker in discriminators)


def _strong_direct_evidence_match(query: str, chunks: List[dict]) -> bool:
    """Bounded false-negative guard for an evidence judge.

    This is not a free-form answer bypass: it only repairs a judge decision
    when the current query has a meaningful 2-4 character Chinese phrase that
    appears verbatim in the retrieved evidence.  Generation and citation
    validation still run afterwards.
    """
    text = re.sub(r"[^\u4e00-\u9fffA-Za-z0-9]", "", query or "")
    if len(text) < 2:
        return False
    phrases = {text[i:i + size] for size in (2, 3, 4)
               for i in range(max(0, len(text) - size + 1))}
    stop_phrases = {"怎么", "如何", "哪一", "哪些", "多少", "是否", "可以", "应该", "时间", "问题"}
    phrases -= stop_phrases
    evidence = "\n".join(str(item.get("content") or "") for item in chunks)
    # Topic overlap is not enough for questions containing a personal,
    # current-time, roster, or quota qualifier.  Those qualifiers must also be
    # present in the retrieved evidence before a Judge false negative can be
    # recovered; otherwise generic rules such as grading policy could be
    # mistaken for an individual's grades.
    scope_qualifiers = ("我的成绩", "我的申请", "我的名单", "我这学期", "我今天",
                        "我明天", "今天", "明天", "本周", "下周", "今年", "名额", "名单")
    if any(qualifier in text and qualifier not in evidence for qualifier in scope_qualifiers):
        return False
    hits = [phrase for phrase in phrases if phrase and phrase in evidence]
    # At least one non-generic 3+ character anchor must be present.  Generic
    # phrases such as “代表学校/参加竞赛/省级以上” cannot recover a query
    # about a named event from a different rule category.
    generic = {"代表学校", "参加竞赛", "参加比赛", "省级以上", "国家级以上", "可以得到", "可以加分"}
    distinctive = [phrase for phrase in hits if len(phrase) >= 3 and phrase not in generic]
    return bool(distinctive) and len(hits) >= 1


def _missing_scope_qualifier(query: str, chunks: List[dict]) -> bool:
    """Detect current/personal/quota qualifiers absent from retrieved evidence."""
    text = re.sub(r"[^\u4e00-\u9fffA-Za-z0-9]", "", query or "")
    evidence = "\n".join(str(item.get("content") or "") for item in chunks)
    qualifiers = ("我的成绩", "我的申请", "我的名单", "我这学期", "我今天",
                  "我明天", "今天", "明天", "本周", "下周", "今年", "名额", "名单")
    return any(qualifier in text and qualifier not in evidence for qualifier in qualifiers)


def _missing_rule_condition(query: str, history: List[dict], chunks: List[dict]):
    """Find generic multi-branch rules whose deciding condition is absent.

    This is deliberately domain-neutral: it only uses branch labels present in
    the retrieved evidence and never selects a value or maps a business term
    to a known answer.
    """
    evidence = "\n".join(str(item.get("content") or "") for item in chunks)
    asked = "\n".join(str(item.get("content") or "") for item in history or []) + "\n" + str(query or "")
    result_words = ("多少", "多少钱", "金额", "奖金", "分数", "积分", "要求", "参数", "期限", "标准", "可以获得")
    if not any(word in asked for word in result_words):
        return None
    branch_patterns = [
        r"国家级", r"省级", r"校级", r"全国级", r"市级", r"县级",
        r"本科", r"硕士", r"博士", r"初级", r"中级", r"高级",
        r"版本\s*[0-9一二三四五六七八九.]+", r"第[一二三四五六七八九十]+种",
        r"情形[一二三四五六七八九十]?", r"阶段[一二三四五六七八九十]?",
    ]
    labels = []
    for pattern in branch_patterns:
        labels.extend(re.findall(pattern, evidence))
    labels = list(dict.fromkeys(labels))
    if len(labels) < 2:
        return None
    # Do not confuse a competition stage phrase with an absent level.  These
    # are generic Chinese document aliases, not business-specific answers:
    # 省赛/国赛/校赛 state the stage corresponding to 省级/国家级/校级.
    aliases = {
        "国家级": ("国家级", "国赛", "全国赛", "国家赛"),
        "省级": ("省级", "省赛", "省部级"),
        "校级": ("校级", "校赛"),
        "全国级": ("全国级", "全国赛", "国赛"),
        "市级": ("市级", "市赛"),
        "县级": ("县级", "县赛"),
    }
    present = [
        label for label in labels
        if any(alias in asked for alias in aliases.get(label, (label,)))
    ]
    if present:
        return None
    # The evidence may be OCR/table text where a row's label and value are
    # separated or reordered.  Once a result-seeking query meets two or more
    # mutually exclusive branch labels, prefer a safe clarification over
    # selecting a value from a partially linearized table.
    shown = "、".join(labels[:4])
    return {
        "clarification": f"请确认适用的条件或档次（例如{shown}）？",
        "labels": labels,
    }


def _team_person_scope_ambiguity(query: str, chunks: List[dict]):
    """Detect team-vs-person scope without deciding an individual allocation."""
    evidence = "\n".join(str(item.get("content") or "") for item in chunks)
    if "团队" in evidence and any(token in query for token in ("我一个人", "个人", "我能拿", "我能得")):
        if any(token in evidence for token in ("奖励", "奖金", "金额")):
            return "文档规定的是参赛团队的奖励标准，未提供团队内部个人分配依据；请确认需要查询团队标准，还是已有个人分配规则。"
    return None


def _safe_evidence_rewrite(candidate: Any, fallback: str) -> str:
    """Keep Judge rewrites short, query-like, and independent of model prose."""
    if not isinstance(candidate, str):
        return fallback
    value = re.sub(r"\s+", " ", candidate).strip()
    if not value or len(value) > 120:
        return fallback
    prose_markers = ("请提供", "请确认", "转换为JSON", "只输出", "上一轮输出")
    if any(marker in value for marker in prose_markers):
        return fallback
    return value


def _split_subquestions(query: str) -> List[str]:
    """Split explicit multi-question input without trying to infer answers."""
    parts = [part.strip(" ，,\t\r\n") for part in re.split(r"[？?!！;；]", query or "")]
    return [part for part in parts if part]


_GENERIC_METRIC_LABELS = (
    "五育分", "成绩折算", "成绩换算", "学分", "奖金", "金额", "违约金",
    "年薪", "月薪", "学费", "名额", "比例", "分数", "积分",
)


def _metric_mismatch(query: str, answer: str) -> bool:
    """Detect a generated answer silently changing the requested metric."""
    requested = [label for label in _GENERIC_METRIC_LABELS if label in (query or "")]
    returned = [label for label in _GENERIC_METRIC_LABELS if label in (answer or "")]
    if not requested or not returned:
        return False
    return any(label not in requested for label in returned)


def _safe_metric_label_repair(query: str, answer: str, context: str) -> str:
    """Repair one unambiguous metric-label slip, never the numeric value."""
    requested = [label for label in _GENERIC_METRIC_LABELS if label in (query or "")]
    returned = [label for label in _GENERIC_METRIC_LABELS if label in (answer or "")]
    if len(requested) == 1 and requested[0] in (context or ""):
        if requested[0] not in returned and len(returned) == 1:
            return answer.replace(returned[0], requested[0])
        for label in returned:
            if label != requested[0]:
                answer = answer.replace(label, "")
        return answer
    return answer


def _extract_json_list(text: str):
    """Parse a JSON list from a bounded model response."""
    match = re.search(r"\[.*\]", text or "", re.S)
    if not match:
        return None
    try:
        return json.loads(match.group())
    except Exception:
        return None


def judge_intent(state: AgentState) -> AgentState:
    """节点1：意图判断，携带完整历史上下文，识别指代问题（承接上文奖学金）"""
    history_text = "\n".join([f"{item['role']}:{item['content']}" for item in state["chat_history"]])
    if _is_clarification_nonanswer(state["query"]) and state["chat_history"]:
        previous_user = next(
            (item.get("content", "") for item in reversed(state["chat_history"])
             if item.get("role") == "user" and item.get("content")),
            "",
        )
        if previous_user:
            state["query"] = (
                f"{previous_user}\n\n"
                "用户无法补充澄清条件；请仅回答当前文档能够确定的部分，"
                "并明确说明仍缺少的条件，不要猜测。"
            )
            state["need_retrieval"] = True
            state["retrieve_query"] = previous_user
            return state
    # A clarification answer such as "省级" is not a new standalone query.
    # Reattach it to the last user question only when the prior assistant turn
    # visibly asked for a missing condition; this avoids guessing from generic
    # short messages while preserving the existing bounded graph.
    if state.get("chat_history") and len((state.get("query") or "").strip()) <= 20:
        previous_assistant = next(
            (item.get("content", "") for item in reversed(state["chat_history"])
             if item.get("role") == "assistant" and item.get("content")),
            "",
        )
        previous_user = next(
            (item.get("content", "") for item in reversed(state["chat_history"])
             if item.get("role") == "user" and item.get("content")),
            "",
        )
        clarification_markers = ("请确认", "请问", "条件", "档次", "级别", "哪一种")
        if previous_user and any(marker in previous_assistant for marker in clarification_markers):
            state["query"] = f"{previous_user}\n用户补充条件：{state['query'].strip()}"
            state["retrieve_query"] = state["query"]
            state["need_retrieval"] = True
            return state
    # A contextual correction inherits the prior information need, so a
    # short correction cannot drop the prior metric or rule family.
    correction_markers = ("记错了", "更正", "其实是", "不是", "我的是", "我拿的是")
    if state.get("chat_history") and any(marker in (state.get("query") or "") for marker in correction_markers):
        previous_user = next(
            (item.get("content", "") for item in reversed(state["chat_history"])
             if item.get("role") == "user" and item.get("content")),
            "",
        )
        if previous_user:
            # Keep the current utterance intact for Judge/Generation while
            # carrying the prior information need only into retrieval.
            state["retrieve_query"] = f"{previous_user}\n用户更正条件：{state['query'].strip()}"
            state["need_retrieval"] = True
            return state
    # 优先拦截时间类问题，直接返回结果，不走检索
    if any(k in state["query"] for k in ["星期几", "几号", "今天日期", "现在几点"]):
        state["need_retrieval"] = False
        state["retrieve_query"] = ""
        state["final_answer"] = f"今天是{get_weekday()}"
        return state

    prompt = """
你是意图判断专家。当前知识库由用户选择的文档组成，不能假设文档属于任何特定学校、行业或主题。
严格硬性要求：
1. 只输出标准半角JSON，**绝对不能加任何解释、前言、换行**
2. 冒号、引号全部使用英文半角
固定格式：{"need_retrieval": true/false, "rewrite_query": "优化后的检索词"}
规则：
1. 结合历史对话理解用户指代；如果上文正在讨论某个申请流程，用户只问“还需要哪些材料”，应识别为对该流程材料要求的追问
2. 问题属于华商制度相关 → need_retrieval=true，提炼精准检索词
3. 无关问题（闲聊、时间、天气、编程等）→ need_retrieval=false，rewrite_query填空字符串
"""
    msg = prompt + f"\n【历史对话】：{history_text}\n【用户当前问题】：{state['query']}"
    try:
        resp = _provider_model("intent").invoke(msg)
        res = extract_json(resp.content.strip())
    except Exception:
        return _set_failure(state, "intent_model_error", DECISION_FAILURE_MESSAGE)
    if not isinstance(res, dict) or not isinstance(res.get("need_retrieval"), bool):
        return _set_failure(state, "intent_decision_invalid", DECISION_FAILURE_MESSAGE)
    rewrite_query = res.get("rewrite_query", "")
    if not isinstance(rewrite_query, str):
        return _set_failure(state, "intent_decision_invalid", DECISION_FAILURE_MESSAGE)
    state["need_retrieval"] = res["need_retrieval"]
    # Rewrite is an optimization, not a prerequisite. Empty output preserves
    # the user's original query instead of causing an empty retrieval.
    state["retrieve_query"] = rewrite_query.strip() or state["query"]
    if not state["need_retrieval"] and not _safe_non_retrieval_query(state["query"]):
        # A model's false negative must not turn an arbitrary factual question
        # into an unsupported free-form answer.
        state["need_retrieval"] = True
        state["retrieve_query"] = state["query"]
    return state


def retrieve_docs(state: AgentState) -> AgentState:
    """节点2：向量检索，首次调用才初始化embedding"""
    global embedding_client, chroma_client, retriever_backend
    attempts = int(state.get("retrieval_attempts", 0))
    max_attempts = _max_attempts(state)
    if attempts >= max_attempts:
        return _set_failure(state, "retrieval_limit", NO_ANSWER_MESSAGE)

    state["retrieval_attempts"] = attempts + 1
    state["retrieval_retries"] = max(0, state["retrieval_attempts"] - 1)
    try:
        rewritten = str(state.get("retrieve_query") or "").strip()
        original = str(state.get("query") or "").strip()
        # Rewriting is an optimization, never a replacement for user
        # constraints.  Retain both when they differ so qualifiers such as
        # participant/award status, scope, or named objects cannot disappear.
        text = rewritten if rewritten == original else f"{rewritten} {original}".strip()
        backend = state.get("retriever_backend") or retriever_backend
        if backend is not None:
            # Keep enough neighboring evidence for a named item plus its
            # governing table/rule.  This is still bounded and request-local;
            # it avoids letting a generic score table displace the document's
            # category directory or participation clause.
            chunks = backend.retrieve(text, top_k=10)
        else:
            if embedding_client is None:
                embedding_client = OllamaEmbedding(model_name=EMBED_MODEL)
            if chroma_client is None:
                chroma_client = ChromaStore()
            vec = embedding_client.embed_query(text)
            chunks = chroma_client.query(query_embedding=vec, top_k=4)
    except Exception:
        return _set_failure(state, "retrieval_error", RETRIEVAL_FAILURE_MESSAGE)
    state["citation_retry_pending"] = False
    state["context_chunks"] = chunks
    ref_to_chunk_id, chunk_id_to_ref = build_evidence_ref_maps(chunks)
    state["evidence_ref_map"] = ref_to_chunk_id
    state["chunk_id_to_ref"] = chunk_id_to_ref
    state["citations"] = build_citations(chunks)
    return state


def configure_retriever(backend) -> None:
    """Inject a vector/hybrid/reranked backend without changing run_agent()."""
    global retriever_backend
    retriever_backend = backend


def judge_enough(state: AgentState) -> AgentState:
    """节点3：判断检索内容是否充足，携带历史上下文"""
    # A new retrieval result starts a fresh evidence decision.  Do not carry a
    # terminal reason from a previous Judge pass into this pass; otherwise a
    # later valid decision can be routed to no_answer as evidence_insufficient.
    state["failure_reason"] = None
    history_text = "\n".join([f"{item['role']}:{item['content']}" for item in state["chat_history"]])
    factual_chunks = _factual_chunks(state.get("context_chunks") or [])
    chunk_text = "\n".join([
        f"证据角色:{classify_evidence_role(c)} 元数据:{c.get('metadata', {})} 内容:{c.get('content', '')}"
        for c in state.get("context_chunks") or []
    ])
    if not factual_chunks:
        state["info_enough"] = False
        state["retrieve_query"] = (
            f"{state.get('query', '')} 正文 具体规定".strip()
        )
        if state.get("retrieval_attempts", 0) >= _max_attempts(state):
            state["failure_reason"] = "evidence_insufficient"
        return state
    prompt = """
严格硬性要求：
1. 只输出标准半角JSON，禁止任何额外文字
2. 符号全部英文半角
格式：{"enough":true/false,"new_query":"新检索词","clarification_question":"可选澄清问题"}
结合历史对话，判断下面文档内容是否足够回答用户当前问题，如果信息不足，优化检索关键词。
判定标准：
3. 只要任一候选文档直接包含问题所问的事实、规则、目的、条件、流程或数字，
   即使问题表述较宽泛、候选中还有无关文档，也必须 enough=true。
4. 同义表达和概括性提问应结合文档语义判断，不能因为问题没有逐字复述原文而拒答。
5. 只有当前候选完全没有回答问题所需的事实，或必须依赖候选之外的信息时，才返回
   enough=false；此时 new_query 必须是具体、可检索的新查询词。
6. 例如用户问“考试主要想检查学生哪些方面？”，候选若写明“检查与评价学生对
   教学内容的掌握程度以及应用与创新能力”，这属于直接语义支持，必须 enough=true。
7. 只有标题、目录或章节名称是导航信息，不能单独支持具体事实、数字、日期、条件或流程；
   需要继续使用同一父子结构中的正文证据，否则返回 enough=false。
8. 只核对当前问题实际询问的条件。若用户只问对象的类别，不要额外要求证明
   用户是否参赛、是否获奖或最终积分；这些条件只有在问题明确询问时才是必要条件。
9. “证据相关”不等于“证据适用”。回答前必须核对问题中的对象、竞赛/业务类别、
   参赛还是获奖、等级、时间、身份和其他限定条件，是否都被同一条款或明确关联条款支持。
   仅有相同的“省级/国家级/比赛”等词，或另一类别的规则，不足以判定 enough=true。
   若文档只给出一般分类、但没有证明某个具体项目属于该分类，应返回 enough=false，
   或在存在可回答部分时仅接受该部分，不得替用户完成类别归属。
10. 如果候选文档显示存在多个适用分支，而用户缺少决定分支所需的关键条件，
    返回 enough=false，并增加 clarification_question 字段提出一个简短澄清问题；
    不要把这种情况伪装成系统错误，也不要猜测具体结果。
"""
    msg = prompt + f"\n【历史对话】：{history_text}\n【用户当前问题】：{state['query']}\n【已有文档】：{chunk_text}"
    try:
        resp = _provider_model("judge").invoke(msg)
        res = _extract_evidence_decision(resp.content.strip())
    except Exception:
        return _set_failure(state, "evidence_model_error", EVIDENCE_DECISION_FAILURE_MESSAGE)
    if not isinstance(res, dict) or not isinstance(res.get("enough"), bool):
        # One bounded format-repair call addresses local-model JSON drift;
        # it does not change the evidence or retrieval decision itself.
        try:
            repaired = _provider_model("judge").invoke(msg + "\n上一轮输出不是有效 JSON。请只返回格式为 {\"enough\":true/false,\"new_query\":\"...\",\"clarification_question\":\"...\"} 的 JSON，不要添加任何文字。")
            res = _extract_evidence_decision(repaired.content.strip())
        except Exception:
            return _set_failure(state, "evidence_model_error", EVIDENCE_DECISION_FAILURE_MESSAGE)
    if not isinstance(res, dict) or not isinstance(res.get("enough"), bool):
        # A malformed Judge response is a model-format failure, but a direct
        # evidence match can still be recovered safely by the existing bounded
        # route.  This never selects a value or creates a citation; generation
        # must still cite the current context and the normal validator applies.
        if _strong_direct_evidence_match(
                state.get("query", ""), state.get("context_chunks") or []):
            state["info_enough"] = True
            state["evidence_guard"] = "direct_phrase_recovery"
            return state
        return _set_failure(state, "evidence_decision_invalid", EVIDENCE_DECISION_FAILURE_MESSAGE)
    state["info_enough"] = res["enough"]
    clarification = res.get("clarification_question", "")
    if (not state["info_enough"] and isinstance(clarification, str)
            and _usable_clarification(clarification)):
        state["clarification_question"] = clarification.strip()
        state["answer_status"] = "needs_clarification"
        return _set_failure(state, "needs_clarification", clarification.strip())

    # A multi-part question must not be treated as all-or-nothing.  Ask for a
    # bounded, structured coverage decision against the same retrieved context.
    # This keeps the existing retrieval loop and citation validator intact,
    # while allowing generation to state which parts remain unknown.
    subquestions = _split_subquestions(state.get("query", ""))
    if len(subquestions) > 1:
        coverage_prompt = f"""
你是证据覆盖审查器。只根据下方候选文档，逐一判断每个子问题是否有直接、充分的证据。
只输出标准 JSON 数组，不要输出解释：
[{{"question":"原子问题","supported":true,"citationChunkIds":["上下文中的chunkId"],"reason":"简短依据"}}]
规则：supported=true 只能表示候选原文明确支持该子问题；没有当前日期、个人记录、名额、名单等信息时必须为 false。
不能因为主题相似、关键词重合或另一个子问题有答案而放行。citationChunkIds 必须属于候选上下文。
子问题：{json.dumps(subquestions, ensure_ascii=False)}
候选文档：{chunk_text}
"""
        try:
            coverage_resp = _provider_model("judge").invoke(coverage_prompt)
            coverage = _extract_json_list(coverage_resp.content.strip())
        except Exception:
            return _set_failure(state, "evidence_model_error", EVIDENCE_DECISION_FAILURE_MESSAGE)
        if not isinstance(coverage, list) or not coverage or len(coverage) > len(subquestions):
            return _set_failure(state, "evidence_decision_invalid", EVIDENCE_DECISION_FAILURE_MESSAGE)
        normalized = []
        valid_ids = {str(c.get("metadata", {}).get("chunkId", c.get("chunkId", "")))
                     for c in factual_chunks}
        for index, item in enumerate(coverage):
            if not isinstance(item, dict) or not isinstance(item.get("supported"), bool):
                return _set_failure(state, "evidence_decision_invalid", EVIDENCE_DECISION_FAILURE_MESSAGE)
            ids = item.get("citationChunkIds", [])
            if not isinstance(ids, list) or not all(isinstance(cid, str) and cid in valid_ids for cid in ids):
                # Never accept a citation outside the current context.  Keep
                # the rest of a partial request usable, but downgrade this
                # subquestion to unknown instead of leaking an invalid source.
                item = dict(item)
                item["supported"] = False
                ids = []
                item["reason"] = "子问题引用不属于当前上下文，未接受为有依据答案"
            normalized.append({
                "question": subquestions[index],
                "supported": item["supported"],
                "citationChunkIds": ids,
                "reason": str(item.get("reason", "")),
            })
        # A truncated model response must never turn an omitted subquestion
        # into a supported claim.  Preserve safe supported entries and mark
        # every missing tail item unknown so generation can answer partially.
        for index in range(len(normalized), len(subquestions)):
            normalized.append({
                "question": subquestions[index],
                "supported": False,
                "citationChunkIds": [],
                "reason": "证据覆盖判断输出不完整，未接受为有依据答案",
            })
        state["subquestion_judgments"] = normalized
        state["info_enough"] = any(item["supported"] for item in normalized)

    # A model may call evidence "enough" because the relevant table was
    # retrieved, while omitting that the user has not supplied the condition
    # selecting one row. Keep the table answerable, but force generation to
    # list the supported branches and ask for the missing user fact.
    branch_gap = _missing_rule_condition(
        state.get("query", ""), state.get("chat_history") or [], factual_chunks)
    team_gap = _team_person_scope_ambiguity(
        state.get("query", ""), factual_chunks)
    if not state.get("subquestion_judgments") and (branch_gap or team_gap):
        state["info_enough"] = True
        state["evidence_guard"] = "missing_rule_condition" if branch_gap else "team_person_scope"
        if branch_gap:
            state["rule_branch_labels"] = branch_gap.get("labels", [])
        state["clarification_question"] = (branch_gap or {}).get("clarification") if branch_gap else team_gap
        state["answer_status"] = "needs_clarification"
    # For a multi-part request, qualifier checks belong to each subquestion;
    # applying them to the whole request would incorrectly discard a valid
    # answer for the supported part.
    scope_guard = (not state.get("subquestion_judgments")) and state["info_enough"] and _missing_scope_qualifier(
            state.get("query", ""), factual_chunks)
    if scope_guard:
        # General policy text cannot establish a current schedule, personal
        # record, roster, or quota fact when the corresponding qualifier is
        # absent from evidence.
        state["info_enough"] = False
    if not state["info_enough"] and _strong_direct_evidence_match(
            state.get("query", ""), factual_chunks):
        # Keep the judge in the graph, but recover a clear false negative only
        # when retrieved evidence contains a direct query phrase.
        state["info_enough"] = True
        state["evidence_guard"] = "direct_phrase_recovery"
    if not state["info_enough"]:
        new_query = _safe_evidence_rewrite(
            res.get("new_query"), state.get("retrieve_query") or state.get("query", ""))
        if state.get("subquestion_judgments") and not any(
                item.get("supported") for item in state["subquestion_judgments"]):
            # No subquestion has accepted evidence.  An empty rewrite is not
            # a malformed decision here; keep the original query for the
            # bounded retry, then fail as evidence_insufficient at the limit.
            new_query = state.get("query", "")
        if scope_guard and (not isinstance(new_query, str) or not new_query.strip()):
            new_query = state.get("query", "")
        if not isinstance(new_query, str) or not new_query.strip():
            return _set_failure(state, "evidence_decision_invalid", EVIDENCE_DECISION_FAILURE_MESSAGE)
        state["retrieve_query"] = new_query
        if state.get("retrieval_attempts", 0) >= _max_attempts(state):
            # Persist the terminal reason on the node state.  Mutating state
            # only inside a conditional router is not reliable with all
            # LangGraph state implementations.
            state["failure_reason"] = "evidence_insufficient"
    return state


def generate_reply(state: AgentState) -> AgentState:
    """节点4：生成最终回答"""
    # 如果已经提前生成时间答案，直接复用
    if "final_answer" in state and state["final_answer"]:
        return state
    history_text = "\n".join([f"{item['role']}:{item['content']}" for item in state["chat_history"]])
    generation_rule_gap = None
    if state["need_retrieval"]:
        factual_context = _factual_chunks(state.get("context_chunks") or [])
        generation_rule_gap = _missing_rule_condition(
            state.get("query", ""), state.get("chat_history") or [], factual_context)
        if not state.get("evidence_ref_map"):
            ref_to_chunk_id, chunk_id_to_ref = build_evidence_ref_maps(factual_context)
            state["evidence_ref_map"] = ref_to_chunk_id
            state["chunk_id_to_ref"] = chunk_id_to_ref
        # Re-evaluate the generic rule-scope guard immediately before
        # generation.  This is intentionally request-local and makes the
        # safety decision independent of an earlier router/state merge.
        if not state.get("evidence_guard"):
            branch_gap = generation_rule_gap
            team_gap = _team_person_scope_ambiguity(
                state.get("query", ""), factual_context)
            if branch_gap or team_gap:
                state["evidence_guard"] = "missing_rule_condition" if branch_gap else "team_person_scope"
                if branch_gap:
                    state["rule_branch_labels"] = branch_gap.get("labels", [])
                state["clarification_question"] = (branch_gap or {}).get("clarification") if branch_gap else team_gap
        chunk_list = []
        # Retrieval may keep a wider bounded candidate set for recall, while
        # generation receives only the highest-ranked evidence.  An explicit
        # non-award/participant qualifier gets a smaller window so nearby
        # award-only clauses cannot displace the participation rule.
        non_award_query = any(marker in str(state.get("query") or "")
                              for marker in ("没有获奖", "未获奖", "未中奖", "没有得奖"))
        generation_limit = 3 if non_award_query else 6
        ranked_chunks = factual_context
        if not ranked_chunks:
            return _set_failure(state, "evidence_insufficient", NO_ANSWER_MESSAGE)
        if non_award_query:
            participation_chunks = [
                item for item in ranked_chunks
                if "代表学校参加" in str(item.get("content") or "")
                and "每次加" in str(item.get("content") or "")
            ]
            generation_chunks = participation_chunks[:generation_limit]
            if not generation_chunks:
                generation_chunks = ranked_chunks[:generation_limit]
        else:
            generation_chunks = ranked_chunks[:generation_limit]
        # Add a small number of lower-ranked chunks containing a distinctive
        # query anchor (for example a named item) so the governing directory
        # is not displaced by a numerically similar rule from another section.
        query_text = re.sub(r"[^\u4e00-\u9fffA-Za-z0-9]", "", str(state.get("query") or ""))
        generic_anchors = {"代表学校", "参加竞赛", "参加比赛", "没有获奖", "未获奖", "可以得到", "可以加分", "五育分"}
        anchors = [query_text[i:i + 3] for i in range(max(0, len(query_text) - 2))]
        anchors = [anchor for anchor in dict.fromkeys(anchors) if anchor not in generic_anchors]
        supplemental = []
        for position, item in enumerate(ranked_chunks[generation_limit:], generation_limit):
            content = str(item.get("content") or "")
            score = sum(1 for anchor in anchors if anchor in content)
            if score:
                supplemental.append((score, -position, item))
        for _score, _position, item in sorted(supplemental, reverse=True):
            generation_chunks.append(item)
            if len(generation_chunks) >= 6:
                break
        # The short-reference map must match exactly what the model can see;
        # hidden candidates must never be selectable through the whitelist.
        ref_to_chunk_id, chunk_id_to_ref = build_evidence_ref_maps(generation_chunks)
        state["evidence_ref_map"] = ref_to_chunk_id
        state["chunk_id_to_ref"] = chunk_id_to_ref
        generation_chunks = [
            item for item in generation_chunks
            if str((item.get("metadata") or {}).get("chunkId") or item.get("chunkId") or "")
            in chunk_id_to_ref
        ]
        if not generation_chunks:
            return _set_failure(state, "citation_metadata_missing", CITATION_FAILURE_MESSAGE)
        for item in generation_chunks:
            metadata = item.get("metadata", {})
            page_start = metadata.get("pageStart", metadata.get("page", "未知"))
            page_end = metadata.get("pageEnd", page_start)
            pages = metadata.get("pages")
            location = f"来源页集合={pages}" if pages else f"第{page_start}-{page_end}页"
            chunk_id = metadata.get("chunkId", item.get("chunkId", "未知"))
            ref = (state.get("chunk_id_to_ref") or {}).get(str(chunk_id), "")
            # The model sees only a request-local short ref. The full ID stays
            # server-side and is never selected by page-number-like text.
            chunk_list.append(
                f"【evidenceRef={ref}; evidenceRole=content】（{location}）{item['content']}"
            )
        context = "\n".join(chunk_list)
        partial_guidance = ""
        if state.get("subquestion_judgments"):
            partial_guidance = f"""
这是一个多子问题请求。覆盖判断如下：
{json.dumps(state['subquestion_judgments'], ensure_ascii=False)}
对 supported=true 的部分回答；对 supported=false 的部分明确写“现有文档没有足够资料回答这一部分”，不能猜测、补全或用相似规则替代。每个已回答部分只引用真正支持它的 chunkId。
"""
        condition_guidance = ""
        if state.get("evidence_guard") == "missing_rule_condition":
            condition_guidance = (
                "当前证据包含多个适用条件，但用户尚未提供决定分支的事实。"
                "请只根据原文列出各条件对应的结果，不要选择其中一个；最后询问用户能够提供的条件。"
                + (state.get("clarification_question") or "")
            )
        elif state.get("evidence_guard") == "team_person_scope":
            condition_guidance = (
                "当前文档只明确了团队层面的奖励标准，不能推断个人实际分配。"
                "请说明团队标准和文档未提供的个人分配依据。"
                + (state.get("clarification_question") or "")
            )
        if non_award_query:
            condition_guidance += (
                "用户明确询问未获奖但参加的情况。优先使用明确写出‘参加/代表学校参加’的参赛条款，"
                "不要套用获奖档次、其他章节或相似数字；若条款适用范围仍不能确认，应明确说明。"
            )
        prompt = f"""
结合历史对话回答用户问题，基于下面用户选中的知识库文档：
1. 只能使用提供的文档内容，无相关内容就回复【现有学生制度中暂无相关规定】，禁止编造
 2. 只输出标准 JSON：{{"answer":"回答", "citationRefs":["E1"]}}
3. citationRefs 只能选择本轮参考文档中显示的完整 evidenceRef；无法支持时返回空数组和拒答 answer
4. 不要输出 chunkId、页码、文件名或其他替代值；服务端会安全映射 citationRefs
   本轮唯一允许的 citationRefs 白名单为：{json.dumps(sorted((state.get('evidence_ref_map') or {}).keys()), ensure_ascii=False)}
5. 只能引用实际展示且标记为 evidenceRole=content 的 E#；目录、标题、章节名和页码导航
   不能作为事实依据，不得据此推断或编造答案。没有正文证据时必须说明无法从知识库确认。
6. 语言简洁，承接上文语义
7. 逐项核对问题对象、类别、参赛/获奖状态、级别、时间和身份等限定条件；
   只有正文明确适用的规则才能回答。相似关键词或不同类别条款不能互相替代。
8. 如果文档没有证明具体项目属于某个类别，必须明确说明无法确认适用条款，不能推断分数。
9. 对数值回答必须保留原文中的指标名称、单位、制度名称和适用条件；成绩折算分、
   五育分、学分、金额、比例、名次等不能互相改名或换算。若无法确认指标对应关系，
   只能说明差异和缺失条件，不能给出合并后的数字。
{partial_guidance}
{condition_guidance}
历史对话：{history_text}
用户问题：{state['query']}
参考文档：{context}
"""
    else:
        prompt = f"""
不需要查阅制度文档，结合历史对话直接自然回答用户问题
历史对话：{history_text}
用户问题：{state['query']}
"""
    generation_model = _provider_model("generation", bool(state.get("need_retrieval")))
    try:
        resp = generation_model.invoke(prompt)
        raw_answer = _response_text(resp).strip()
    except Exception:
        state["failure_reason"] = "generation_model_error"
        return state
    structured = _extract_structured_answer(raw_answer)
    citation_kind, citation_values = _structured_citation_values(structured)
    # Local models occasionally echo the evidence envelope instead of
    # answering.  Treat that as a bounded generation-format failure and ask
    # once for a concise answer using the same evidence; never extract an
    # answer from the echoed text or add citations automatically.
    if (isinstance(structured, dict) and isinstance(structured.get("answer"), str)
            and any(marker in structured["answer"] for marker in ("evidenceRef=", "来源页集合=", "参考文档："))):
        try:
            repaired = generation_model.invoke(
                prompt + "\n上一轮把证据原文回显为答案。请只输出简洁的最终结论 JSON，保留必要条件，并仅选择支持该结论的本轮 citationRefs。")
            repaired_structured = _extract_structured_answer(_response_text(repaired).strip())
            if isinstance(repaired_structured, dict):
                structured = repaired_structured
                raw_answer = _response_text(repaired).strip()
                citation_kind, citation_values = _structured_citation_values(structured)
        except Exception:
            pass
    if citation_kind == "refs" and not citation_values:
        # One bounded citation-only repair covers a valid answer whose model
        # omitted references.  The repair can select only request-local refs;
        # the server still validates provenance afterwards.
        try:
            repaired = generation_model.invoke(
                prompt + "\n答案可以保留，但必须从本轮 evidenceRef 白名单中选择至少一个直接支持答案的 citationRefs；不要添加解释。")
            repaired_structured = _extract_structured_answer(_response_text(repaired).strip())
            repaired_kind, repaired_values = _structured_citation_values(repaired_structured)
            if repaired_kind is not None and repaired_values:
                structured = repaired_structured
                raw_answer = _response_text(repaired).strip()
                citation_kind, citation_values = repaired_kind, repaired_values
        except Exception:
            pass
    # Provenance-valid citations do not make a metric substitution safe. Give
    # the model one bounded repair opportunity while keeping the same evidence
    # whitelist and validator.
    if (isinstance(structured, dict) and isinstance(structured.get("answer"), str)
            and _metric_mismatch(
                state.get("query", "") + "\n" + history_text, structured["answer"])):
        try:
            repaired = generation_model.invoke(
                prompt + "\n上一轮把用户询问的指标名称替换成了另一种指标。请严格保留用户问题中的原指标名称；若证据无法确认对应关系，明确说明差异，不要换算。只输出 JSON。"
            )
            repaired_structured = _extract_structured_answer(_response_text(repaired).strip())
            if isinstance(repaired_structured, dict):
                structured = repaired_structured
                raw_answer = _response_text(repaired).strip()
                citation_kind, citation_values = _structured_citation_values(structured)
        except Exception:
            pass
        if isinstance(structured, dict) and isinstance(structured.get("answer"), str):
            context_text = "\n".join(str(item.get("content") or "") for item in factual_context)
            repaired_answer = _safe_metric_label_repair(
                state.get("query", "") + "\n" + history_text,
                structured["answer"], context_text,
            )
            if repaired_answer != structured["answer"]:
                structured = dict(structured)
                structured["answer"] = repaired_answer
                raw_answer = json.dumps(structured, ensure_ascii=False)
    # A model may still select one row from a multi-branch rule despite the
    # constrained prompt.  Do not let a provenance-valid citation turn that
    # into a false single-value answer.  Preserve only model-selected refs;
    # never add a citation or infer a branch here.
    if ((state.get("evidence_guard") == "missing_rule_condition" or generation_rule_gap)
        and isinstance(structured, dict)
        and isinstance(structured.get("answer"), str)):
        if generation_rule_gap:
            state["rule_branch_labels"] = generation_rule_gap.get("labels", [])
        labels = [str(label) for label in state.get("rule_branch_labels", [])]
        mentioned = sum(1 for label in labels if label and label in structured["answer"])
        if len(labels) >= 2 and mentioned < 2:
            structured = dict(structured)
            structured["answer"] = (
                "当前文档列出了多个适用条件，但当前问题没有提供足以确定具体档次的事实。"
                + (state.get("clarification_question") or "请补充适用的条件或档次。")
            )
            raw_answer = json.dumps(structured, ensure_ascii=False)
        elif len(labels) >= 2:
            # Even if the model repeats several labels, it may still attach a
            # number to only one row or mix labels from unrelated clauses.
            # The safe contract for an unresolved branch is clarification;
            # the model is not allowed to resolve the branch by itself.
            structured = dict(structured)
            structured["answer"] = (
                "当前文档列出了多个适用条件，但当前问题没有提供足以确定具体档次的事实。"
                + (state.get("clarification_question") or "请补充适用的条件或档次。")
            )
            raw_answer = json.dumps(structured, ensure_ascii=False)
    if citation_kind is None:
        # Bounded repair only asks the model to preserve the same answer and
        # choose IDs from the same context. It never invents or widens IDs.
        try:
            repaired = generation_model.invoke(prompt + f"\n上一轮输出不是有效结构化 JSON：{raw_answer[:1000]}\n请只输出合法 JSON，并仅使用上下文中的 citationRefs。")
            repaired_text = _response_text(repaired).strip()
            repaired_structured = _extract_structured_answer(repaired_text)
            if isinstance(repaired_structured, dict):
                structured = repaired_structured
                raw_answer = repaired_text
                citation_kind, citation_values = _structured_citation_values(structured)
        except Exception:
            pass
    if citation_kind is not None:
        allowed_ids = {str((item.get("metadata") or {}).get("chunkId"))
                       for item in _factual_chunks(state.get("context_chunks") or [])
                       if (item.get("metadata") or {}).get("chunkId")}
        ref_map = state.get("evidence_ref_map") or assign_evidence_refs(
            _factual_chunks(state.get("context_chunks") or []))
        state["evidence_ref_map"] = ref_map
        if citation_kind == "refs":
            mapped_ids, ref_status = resolve_evidence_refs(citation_values, ref_map)
            invalid_ids = [] if ref_status == "ok" else citation_values
            if ref_status != "ok":
                mapped_ids = list(citation_values)
        else:
            mapped_ids, ref_status = list(citation_values), "legacy_ids"
            invalid_ids = [item for item in citation_values if item not in allowed_ids]
        # One bounded, schema-constrained repair is allowed for a model that
        # returned a well-formed object but copied a page label or truncated
        # ID.  The repair must choose an exact ID from this request-local
        # whitelist; no suffix matching or candidate inference is performed.
        if invalid_ids and state.get("need_retrieval") and generation_model is not llm:
            try:
                repaired = generation_model.invoke(
                    prompt + "\n上一轮 citationRefs 无效。请保留 answer 原意，只能从以下完整白名单逐字复制 evidenceRef："
                    + json.dumps(sorted(ref_map), ensure_ascii=False)
                )
                repaired_structured = _extract_structured_answer(_response_text(repaired).strip())
                if (isinstance(repaired_structured, dict)
                        and isinstance(repaired_structured.get("answer"), str)
                        and isinstance(repaired_structured.get("citationRefs"), list)
                        and all(isinstance(item, str) and item in ref_map
                                for item in repaired_structured["citationRefs"])):
                    structured = repaired_structured
                    citation_kind, citation_values = _structured_citation_values(structured)
                    mapped_ids, ref_status = resolve_evidence_refs(citation_values, ref_map)
            except Exception:
                pass
        state["final_answer"] = structured["answer"].strip()
        state["answer_citation_refs"] = list(citation_values)
        state["answer_citation_ids"] = mapped_ids
        state["answer_status"] = "structured"
        if state.get("subquestion_judgments"):
            statuses = [item["supported"] for item in state["subquestion_judgments"]]
            if any(statuses) and not all(statuses):
                # Do not rely on a local model to remember the unknown clause.
                # Add only the conservative, machine-judged limitation; never
                # add an answer or citation for the unsupported part.
                unsupported = [item["question"] for item in state["subquestion_judgments"]
                               if not item["supported"]]
                if unsupported and not any(token in state["final_answer"]
                                           for token in ("没有足够资料", "无法回答", "暂无资料")):
                    state["final_answer"] += "\n\n" + "\n".join(
                        f"对于“{question}”，现有文档没有足够资料回答这一部分。"
                        for question in unsupported)
                state["answer_status"] = "partially_answered"
    else:
        # Non-retrieval conversational answers intentionally have no citation
        # contract.  Keep the existing lightweight chat behavior.
        if not state.get("need_retrieval"):
            state["final_answer"] = raw_answer
            state["answer_status"] = "text_fallback"
            return state
        parsed = extract_json(raw_answer)
        if not isinstance(parsed, dict):
            state["failure_reason"] = "generation_json_invalid"
        elif not isinstance(parsed.get("answer"), str):
            state["failure_reason"] = "generation_answer_missing"
        elif not isinstance(parsed.get("citationRefs", parsed.get("citationChunkIds")), list):
            state["failure_reason"] = "generation_citation_missing"
        else:
            state["failure_reason"] = "generation_json_invalid"
        state["answer_status"] = "generation_failed"
    return state


def no_answer(state: AgentState) -> AgentState:
    """Explicit terminal branch for insufficient evidence or system failures."""
    if state.get("final_answer"):
        return state
    messages = {
        "retrieval_limit": NO_ANSWER_MESSAGE,
        "evidence_insufficient": NO_ANSWER_MESSAGE,
        "needs_clarification": CLARIFICATION_MESSAGE,
        "intent_model_error": DECISION_FAILURE_MESSAGE,
        "intent_decision_invalid": DECISION_FAILURE_MESSAGE,
        "evidence_model_error": EVIDENCE_DECISION_FAILURE_MESSAGE,
        "evidence_decision_invalid": EVIDENCE_DECISION_FAILURE_MESSAGE,
        "retrieval_error": RETRIEVAL_FAILURE_MESSAGE,
        "citation_metadata_missing": CITATION_FAILURE_MESSAGE,
        "answer_citation_invalid": CITATION_FAILURE_MESSAGE,
        "generation_model_error": GENERATION_JSON_FAILURE_MESSAGE,
        "generation_json_invalid": GENERATION_JSON_FAILURE_MESSAGE,
        "generation_answer_missing": GENERATION_ANSWER_MISSING_MESSAGE,
        "generation_citation_missing": GENERATION_CITATION_MISSING_MESSAGE,
    }
    state["final_answer"] = messages.get(state.get("failure_reason"), NO_ANSWER_MESSAGE)
    return state


def validate_citation_records(state: AgentState) -> AgentState:
    """Validate that structured citations belong to actual context chunks."""
    valid, reason = validate_citations(
        state.get("citations") or [],
        state.get("context_chunks") or [],
    )
    state["citation_status"] = reason
    if not valid:
        state["failure_reason"] = "citation_metadata_missing"
        state["final_answer"] = CITATION_FAILURE_MESSAGE
    return state


def _prepare_bounded_citation_retry(state: AgentState, reason: str) -> bool:
    """Prepare at most one additional retrieval after citation rejection."""
    retry_count = int(state.get("citation_retry_count", 0) or 0)
    attempts = int(state.get("retrieval_attempts", 0) or 0)
    if retry_count >= 1 or attempts >= _max_attempts(state):
        return False

    query = str(state.get("query") or "").strip()
    state["citation_retry_count"] = retry_count + 1
    state["citation_retry_pending"] = True
    state["retrieve_query"] = (
        f"{query} 正文 具体规定".strip()
        if reason == "navigation_only_citation" else query
    )
    state["failure_reason"] = None
    state["final_answer"] = ""
    state["answer_status"] = None
    state["answer_citation_ids"] = None
    state["answer_citation_refs"] = None
    state["evidence_ref_map"] = {}
    state["chunk_id_to_ref"] = {}
    state["info_enough"] = None
    state["evidence_guard"] = None
    state["subquestion_judgments"] = None
    return True


def validate_answer_citation_records(state: AgentState) -> AgentState:
    """Post-generation provenance check, separate from evidence validation."""
    if not state.get("need_retrieval"):
        state["answer_citation_status"] = "not_applicable"
        return state
    if state.get("failure_reason") and not (
            state.get("failure_reason") or "").startswith("generation_"):
        state["answer_citation_status"] = "not_run_previous_failure"
        return state
    if (state.get("failure_reason") or "").startswith("generation_"):
        state["answer_citation_status"] = "not_run_generation_failure"
        return state
    if state.get("answer_citation_ids") is not None:
        state["answer_citation_ids"] = resolve_citation_ids(
            state["answer_citation_ids"], state.get("citations") or []
        )
    # Provenance alone is not enough for a participant-without-award numeric
    # claim.  The selected evidence must state the participation condition and
    # its per-event score; otherwise a nearby award/organization rule could be
    # presented as the user's personal score.
    query = str(state.get("query") or "")
    if any(marker in query for marker in ("没有获奖", "未获奖", "未中奖", "没有得奖")):
        selected = set(state.get("answer_citation_ids") or [])
        selected_chunks = [
            item for item in state.get("context_chunks") or []
            if str((item.get("metadata") or {}).get("chunkId")) in selected
        ]
        supported_scope = any(
            "代表学校参加" in str(item.get("content") or "")
            and "每次加" in str(item.get("content") or "")
            for item in selected_chunks
        )
        if not supported_scope:
            state["answer_citation_status"] = "answer_scope_unverified"
            state["failure_reason"] = "answer_scope_unverified"
            state["final_answer"] = "当前引用未能确认该数值适用于‘参赛但未获奖’的情况，暂不安全给出具体分值。"
            return state
    valid, reason = validate_answer_citations(
        state.get("final_answer", ""),
        state.get("citations") or [],
        state.get("answer_citation_ids"),
    )
    state["answer_citation_status"] = reason
    if not valid:
        if _prepare_bounded_citation_retry(state, reason):
            return state
        state["citation_retry_pending"] = False
        if reason == "candidate_sources_only":
            state["failure_reason"] = "answer_citation_missing"
        elif reason == "navigation_only_citation":
            state["failure_reason"] = "answer_citation_navigation_only"
        else:
            state["failure_reason"] = "answer_citation_invalid"
        state["final_answer"] = NO_ANSWER_MESSAGE
    return state


# 构建工作流
def build_agent_graph():
    workflow = StateGraph(AgentState)
    workflow.add_node("judge_intent", judge_intent)
    workflow.add_node("retrieve_docs", retrieve_docs)
    workflow.add_node("judge_enough", judge_enough)
    workflow.add_node("generate_reply", generate_reply)
    workflow.add_node("no_answer", no_answer)
    workflow.add_node("validate_citations", validate_citation_records)
    workflow.add_node("validate_answer_citations", validate_answer_citation_records)

    workflow.set_entry_point("judge_intent")

    # 是否检索分支
    def route_need_retrieval(s: AgentState):
        if s.get("failure_reason"):
            return "no_answer"
        return "retrieve_docs" if s["need_retrieval"] else "generate_reply"
    workflow.add_conditional_edges("judge_intent", route_need_retrieval)

    # 资料是否充足分支
    def route_info_enough(s: AgentState):
        if s.get("failure_reason"):
            return "no_answer"
        if s["info_enough"]:
            return "validate_citations"
        if s.get("retrieval_attempts", 0) >= _max_attempts(s):
            s["failure_reason"] = "evidence_insufficient"
            return "no_answer"
        return "retrieve_docs"
    workflow.add_conditional_edges("judge_enough", route_info_enough)

    def route_citation_validation(s: AgentState):
        return "no_answer" if s.get("failure_reason") else "generate_reply"
    workflow.add_conditional_edges("validate_citations", route_citation_validation)

    def route_retrieval_result(s: AgentState):
        return "no_answer" if s.get("failure_reason") else "judge_enough"
    workflow.add_conditional_edges("retrieve_docs", route_retrieval_result)
    workflow.add_edge("generate_reply", "validate_answer_citations")
    def route_answer_citation_validation(s: AgentState):
        if s.get("citation_retry_pending"):
            return "retrieve_docs"
        return "no_answer" if s.get("failure_reason") else END
    workflow.add_conditional_edges("validate_answer_citations", route_answer_citation_validation)
    workflow.add_edge("no_answer", END)
    return workflow.compile()


agent_app = build_agent_graph()

def run_agent_state(
        user_query: str,
        chat_history: List[dict] = None,
        max_retrieval_attempts: int = DEFAULT_MAX_RETRIEVAL_ATTEMPTS,
        retriever_backend_override: Any = None,
):
    if chat_history is None:
        chat_history = []
    init_state: AgentState = {
        "query": user_query,
        "chat_history": chat_history,
        "need_retrieval": None,
        "retrieve_query": "",
        "context_chunks": [],
        "info_enough": None,
        "final_answer": "",
        "retrieval_attempts": 0,
        "retrieval_retries": 0,
        "max_retrieval_attempts": max(1, int(max_retrieval_attempts)),
        "failure_reason": None,
        "citations": [],
        "citation_status": None,
        "answer_citation_status": None,
        "answer_citation_ids": None,
        "answer_citation_refs": None,
        "evidence_ref_map": {},
        "chunk_id_to_ref": {},
        "citation_retry_pending": False,
        "citation_retry_count": 0,
        "answer_status": None,
        "clarification_question": None,
        "evidence_guard": None,
        "subquestion_judgments": None,
        "retriever_backend": retriever_backend_override,
    }
    return agent_app.invoke(init_state)


def run_agent(
        user_query: str,
        chat_history: List[dict] = None,
        max_retrieval_attempts: int = DEFAULT_MAX_RETRIEVAL_ATTEMPTS,
):
    """Backward-compatible answer/history entry point."""
    res = run_agent_state(user_query, chat_history, max_retrieval_attempts)
    return res["final_answer"], res["chat_history"]
