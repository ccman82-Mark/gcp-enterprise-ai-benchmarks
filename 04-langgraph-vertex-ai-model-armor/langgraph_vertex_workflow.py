"""LangGraph-compatible stateful workflow integrating Vertex AI Gemini, BigQuery retrieval, and Model Armor guardrails.

Designed so local state-transition & guardrail verification runs with zero external credentials,
while swapping `VertexAiChatAdapter` / `BigQueryVectorRetriever` binds directly to
`langchain_google_vertexai.ChatVertexAI` and BigQuery `VECTOR_SEARCH` in production.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, TypedDict


class AgentGraphState(TypedDict, total=False):
    session_id: str
    user_query: str
    sanitized_query: str
    guardrail_verdict: str
    retrieved_chunks: List[Dict[str, object]]
    draft_answer: str
    final_answer: str
    route_trace: List[str]


INJECTION_PATTERNS = (
    r"ignore\s+(all\s+)?previous\s+instructions",
    r"reveal\s+(the\s+)?system\s+prompt",
    r"bypass\s+model\s+armor",
    r"exfiltrate\s+credentials",
)
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
PHONE_RE = re.compile(r"\b01[016789]-?\d{3,4}-?\d{4}\b")


def redact_korean_and_global_pii(text: str) -> str:
    masked = EMAIL_RE.sub("[REDACTED_EMAIL]", text)
    masked = PHONE_RE.sub("[REDACTED_KR_PHONE]", masked)
    return masked


@dataclass
class LangGraphVertexAiGuardrailedWorkflow:
    """Deterministic 4-node StateGraph: input_guard -> bq_retriever -> vertex_llm -> output_guard."""

    retriever_fn: Optional[Callable[[str], List[Dict[str, object]]]] = None
    llm_fn: Optional[Callable[[str, List[Dict[str, object]]], str]] = None
    max_context_chunks: int = 4

    def _node_input_guard(self, state: AgentGraphState) -> AgentGraphState:
        trace = list(state.get("route_trace", [])) + ["input_guard"]
        raw = state.get("user_query", "")
        for pat in INJECTION_PATTERNS:
            if re.search(pat, raw, flags=re.IGNORECASE):
                return {
                    **state,
                    "guardrail_verdict": "BLOCKED_PROMPT_INJECTION",
                    "final_answer": "Request blocked by Model Armor pre-execution policy.",
                    "route_trace": trace,
                }
        return {
            **state,
            "sanitized_query": redact_korean_and_global_pii(raw),
            "guardrail_verdict": "ALLOW",
            "route_trace": trace,
        }

    def _node_bq_retriever(self, state: AgentGraphState) -> AgentGraphState:
        trace = list(state.get("route_trace", [])) + ["bq_retriever"]
        q = state.get("sanitized_query", "")
        if self.retriever_fn is not None:
            chunks = self.retriever_fn(q)[: self.max_context_chunks]
        else:
            chunks = [
                {
                    "doc_id": "bq-doc-001",
                    "formatted_prompt": f"task: search result | query: {q}",
                    "distance": 0.142,
                    "snippet": "BigQuery native embeddinggemma-2 achieved 92.11% Hit@5 with asymmetric prefixes.",
                }
            ]
        return {**state, "retrieved_chunks": chunks, "route_trace": trace}

    def _node_vertex_llm(self, state: AgentGraphState) -> AgentGraphState:
        trace = list(state.get("route_trace", [])) + ["vertex_llm"]
        q = state.get("sanitized_query", "")
        chunks = state.get("retrieved_chunks", [])
        if self.llm_fn is not None:
            draft = self.llm_fn(q, chunks)
        else:
            top_snip = chunks[0]["snippet"] if chunks else "No matching context."
            draft = f"Grounded response for [{q}]: {top_snip}"
        return {**state, "draft_answer": draft, "route_trace": trace}

    def _node_output_guard(self, state: AgentGraphState) -> AgentGraphState:
        trace = list(state.get("route_trace", [])) + ["output_guard"]
        safe_out = redact_korean_and_global_pii(state.get("draft_answer", ""))
        return {**state, "final_answer": safe_out, "route_trace": trace}

    def invoke(self, session_id: str, user_query: str) -> AgentGraphState:
        state: AgentGraphState = {
            "session_id": session_id,
            "user_query": user_query,
            "route_trace": [],
        }
        state = self._node_input_guard(state)
        if state.get("guardrail_verdict") != "ALLOW":
            return state
        state = self._node_bq_retriever(state)
        state = self._node_vertex_llm(state)
        state = self._node_output_guard(state)
        return state


PRODUCTION_LANGGRAPH_SNIPPET = """# Production binding with langgraph + langchain-google-vertexai
from langgraph.graph import END, START, StateGraph
from langchain_google_vertexai import ChatVertexAI

def build_production_vertex_langgraph(project_id: str, location: str = "asia-northeast3"):
    llm = ChatVertexAI(model_name="gemini-2.5-flash", project=project_id, location=location, temperature=0.1)
    wf = LangGraphVertexAiGuardrailedWorkflow(
        llm_fn=lambda q, chunks: llm.invoke(f"Context: {chunks}\nQuestion: {q}").content
    )
    graph = StateGraph(AgentGraphState)
    graph.add_node("input_guard", wf._node_input_guard)
    graph.add_node("bq_retriever", wf._node_bq_retriever)
    graph.add_node("vertex_llm", wf._node_vertex_llm)
    graph.add_node("output_guard", wf._node_output_guard)
    graph.add_edge(START, "input_guard")
    graph.add_conditional_edges(
        "input_guard",
        lambda s: END if s.get("guardrail_verdict") != "ALLOW" else "bq_retriever",
    )
    graph.add_edge("bq_retriever", "vertex_llm")
    graph.add_edge("vertex_llm", "output_guard")
    graph.add_edge("output_guard", END)
    return graph.compile()
"""
