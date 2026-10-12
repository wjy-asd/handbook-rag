# -*- coding: utf-8 -*-
"""
LangGraph Agent 智能体
✅ vector_store.py、embedding.py 完全不改动
✅ 使用本机已存在模型：qwen2.5:7b-instruct-q4_K_M + bge-m3:latest
✅ 修复：上下文记忆生效 + 实时星期准确获取 + JSON容错
"""
from typing import TypedDict, List, Optional
from langgraph.graph import StateGraph, END
from langchain_ollama import ChatOllama
import json
import re
from datetime import datetime

from src.vector_store import ChromaStore
from src.embedding import OllamaEmbedding

# ========== 模型配置（和你本地ollama list保持一致） ==========
MODEL_NAME = "qwen2.5:7b-instruct-q4_K_M"
EMBED_MODEL = "bge-m3:latest"
OLLAMA_BASE_URL = "http://localhost:11434"
DEFAULT_MAX_RETRIEVAL_ATTEMPTS = 2

NO_ANSWER_MESSAGE = "现有学生制度中暂无足够资料回答该问题。"
DECISION_FAILURE_MESSAGE = "暂时无法可靠判断该问题的检索范围，请稍后重试。"
RETRIEVAL_FAILURE_MESSAGE = "知识库检索服务暂时不可用，请稍后重试。"
EVIDENCE_DECISION_FAILURE_MESSAGE = "暂时无法可靠判断检索证据是否足够，请稍后重试。"
# ==========================================================

llm = ChatOllama(
    model=MODEL_NAME,
    base_url=OLLAMA_BASE_URL,
    temperature=0.1
)
# Delay opening Chroma until a retrieval is actually requested.  This keeps
# importing the graph side-effect free and makes isolated graph tests possible.
chroma_client = None
embedding_client = None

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
            pass
    return None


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


def judge_intent(state: AgentState) -> AgentState:
    """节点1：意图判断，携带完整历史上下文，识别指代问题（承接上文奖学金）"""
    history_text = "\n".join([f"{item['role']}:{item['content']}" for item in state["chat_history"]])
    # 优先拦截时间类问题，直接返回结果，不走检索
    if any(k in state["query"] for k in ["星期几", "几号", "今天日期", "现在几点"]):
        state["need_retrieval"] = False
        state["retrieve_query"] = ""
        state["final_answer"] = f"今天是{get_weekday()}"
        return state

    prompt = """
你是意图判断专家，知识库内容是【广州华商学院学生手册、各类学生管理制度】（奖学金、测评、处分、资助、学籍、考勤、竞赛等）
严格硬性要求：
1. 只输出标准半角JSON，**绝对不能加任何解释、前言、换行**
2. 冒号、引号全部使用英文半角
固定格式：{"need_retrieval": true/false, "rewrite_query": "优化后的检索词"}
规则：
1. 结合历史对话理解用户指代，如果上文在聊奖学金，用户只问“挂科还能拿吗”，识别为【挂科是否可以申请奖学金】
2. 问题属于华商制度相关 → need_retrieval=true，提炼精准检索词
3. 无关问题（闲聊、时间、天气、编程等）→ need_retrieval=false，rewrite_query填空字符串
"""
    msg = prompt + f"\n【历史对话】：{history_text}\n【用户当前问题】：{state['query']}"
    try:
        resp = llm.invoke(msg)
        res = extract_json(resp.content.strip())
    except Exception:
        return _set_failure(state, "intent_model_error", DECISION_FAILURE_MESSAGE)
    if not isinstance(res, dict) or not isinstance(res.get("need_retrieval"), bool):
        return _set_failure(state, "intent_decision_invalid", DECISION_FAILURE_MESSAGE)
    rewrite_query = res.get("rewrite_query", "")
    if not isinstance(rewrite_query, str):
        return _set_failure(state, "intent_decision_invalid", DECISION_FAILURE_MESSAGE)
    state["need_retrieval"] = res["need_retrieval"]
    state["retrieve_query"] = rewrite_query
    return state


def retrieve_docs(state: AgentState) -> AgentState:
    """节点2：向量检索，首次调用才初始化embedding"""
    global embedding_client, chroma_client
    attempts = int(state.get("retrieval_attempts", 0))
    max_attempts = _max_attempts(state)
    if attempts >= max_attempts:
        return _set_failure(state, "retrieval_limit", NO_ANSWER_MESSAGE)

    state["retrieval_attempts"] = attempts + 1
    state["retrieval_retries"] = max(0, state["retrieval_attempts"] - 1)
    try:
        if embedding_client is None:
            embedding_client = OllamaEmbedding(model_name=EMBED_MODEL)
        if chroma_client is None:
            chroma_client = ChromaStore()
        text = state["retrieve_query"]
        vec = embedding_client.embed_query(text)
        chunks = chroma_client.query(query_embedding=vec, top_k=4)
    except Exception:
        return _set_failure(state, "retrieval_error", RETRIEVAL_FAILURE_MESSAGE)
    state["context_chunks"] = chunks
    return state


def judge_enough(state: AgentState) -> AgentState:
    """节点3：判断检索内容是否充足，携带历史上下文"""
    history_text = "\n".join([f"{item['role']}:{item['content']}" for item in state["chat_history"]])
    chunk_text = "\n".join([f"元数据:{c['metadata']} 内容:{c['content']}" for c in state["context_chunks"]])
    prompt = """
严格硬性要求：
1. 只输出标准半角JSON，禁止任何额外文字
2. 符号全部英文半角
格式：{"enough":true/false,"new_query":"新检索词"}
结合历史对话，判断下面文档内容是否足够回答用户当前问题，如果信息不足，优化检索关键词
"""
    msg = prompt + f"\n【历史对话】：{history_text}\n【用户当前问题】：{state['query']}\n【已有文档】：{chunk_text}"
    try:
        resp = llm.invoke(msg)
        res = extract_json(resp.content.strip())
    except Exception:
        return _set_failure(state, "evidence_model_error", EVIDENCE_DECISION_FAILURE_MESSAGE)
    if not isinstance(res, dict) or not isinstance(res.get("enough"), bool):
        return _set_failure(state, "evidence_decision_invalid", EVIDENCE_DECISION_FAILURE_MESSAGE)
    state["info_enough"] = res["enough"]
    if not state["info_enough"]:
        new_query = res.get("new_query")
        if not isinstance(new_query, str) or not new_query.strip():
            return _set_failure(state, "evidence_decision_invalid", EVIDENCE_DECISION_FAILURE_MESSAGE)
        state["retrieve_query"] = new_query
    return state


def generate_reply(state: AgentState) -> AgentState:
    """节点4：生成最终回答"""
    # 如果已经提前生成时间答案，直接复用
    if "final_answer" in state and state["final_answer"]:
        return state
    history_text = "\n".join([f"{item['role']}:{item['content']}" for item in state["chat_history"]])
    if state["need_retrieval"]:
        chunk_list = []
        for item in state["context_chunks"]:
            page = item["metadata"].get("page", "未知页码")
            chunk_list.append(f"【第{page}页】{item['content']}")
        context = "\n".join(chunk_list)
        prompt = f"""
结合历史对话回答用户问题，基于下面广州华商学院制度文档：
1. 只能使用提供的文档内容，无相关内容就回复【现有学生制度中暂无相关规定】，禁止编造
2. 回答标注来源页码
3. 语言简洁，承接上文语义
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
    resp = llm.invoke(prompt)
    state["final_answer"] = resp.content.strip()
    return state


def no_answer(state: AgentState) -> AgentState:
    """Explicit terminal branch for insufficient evidence or system failures."""
    if state.get("final_answer"):
        return state
    messages = {
        "retrieval_limit": NO_ANSWER_MESSAGE,
        "evidence_insufficient": NO_ANSWER_MESSAGE,
        "intent_model_error": DECISION_FAILURE_MESSAGE,
        "intent_decision_invalid": DECISION_FAILURE_MESSAGE,
        "evidence_model_error": EVIDENCE_DECISION_FAILURE_MESSAGE,
        "evidence_decision_invalid": EVIDENCE_DECISION_FAILURE_MESSAGE,
        "retrieval_error": RETRIEVAL_FAILURE_MESSAGE,
    }
    state["final_answer"] = messages.get(state.get("failure_reason"), NO_ANSWER_MESSAGE)
    return state


# 构建工作流
def build_agent_graph():
    workflow = StateGraph(AgentState)
    workflow.add_node("judge_intent", judge_intent)
    workflow.add_node("retrieve_docs", retrieve_docs)
    workflow.add_node("judge_enough", judge_enough)
    workflow.add_node("generate_reply", generate_reply)
    workflow.add_node("no_answer", no_answer)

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
            return "generate_reply"
        if s.get("retrieval_attempts", 0) >= _max_attempts(s):
            s["failure_reason"] = "evidence_insufficient"
            return "no_answer"
        return "retrieve_docs"
    workflow.add_conditional_edges("judge_enough", route_info_enough)

    def route_retrieval_result(s: AgentState):
        return "no_answer" if s.get("failure_reason") else "judge_enough"
    workflow.add_conditional_edges("retrieve_docs", route_retrieval_result)
    workflow.add_edge("generate_reply", END)
    workflow.add_edge("no_answer", END)
    return workflow.compile()


agent_app = build_agent_graph()

def run_agent(
        user_query: str,
        chat_history: List[dict] = None,
        max_retrieval_attempts: int = DEFAULT_MAX_RETRIEVAL_ATTEMPTS,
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
    }
    res = agent_app.invoke(init_state)
    return res["final_answer"], res["chat_history"]
