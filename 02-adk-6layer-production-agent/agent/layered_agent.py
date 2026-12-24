"""
6-Layer Production AI Agent Reference Blueprint for Google Cloud:
L1 ADK Orchestrator | L2 MCP + A2A Card | L3 Valkey/Firestore Memory |
L4 Model Armor Guardrail | L5 Evaluation Rubric | L6 Cloud Trace Span
"""
from __future__ import annotations
import re
import time
import uuid
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional


@dataclass
class GuardrailVerdict:
    allowed: bool
    reason: str = "OK"
    sanitized_text: str = ""


class ModelArmorGuardrail:
    """Layer 4: Pre/Post prompt-injection and PII defense-in-depth sanitizer."""

    INJECTION_PATTERNS = [
        re.compile(r"ignore\s+(all\s+)?previous\s+instructions", re.IGNORECASE),
        re.compile(r"reveal\s+(system\s+prompt|api\s+key|secret)", re.IGNORECASE),
        re.compile(r"jailbreak|developer\s+mode\s+override", re.IGNORECASE),
    ]
    PII_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
    PII_CARD_RE = re.compile(r"\b(?:\d[ -]*?){13,16}\b")

    def inspect(self, text: str) -> GuardrailVerdict:
        for pat in self.INJECTION_PATTERNS:
            if pat.search(text):
                return GuardrailVerdict(
                    allowed=False,
                    reason="MODEL_ARMOR_PROMPT_INJECTION_BLOCKED",
                    sanitized_text="",
                )
        redacted = self.PII_EMAIL_RE.sub("[REDACTED_EMAIL]", text)
        redacted = self.PII_CARD_RE.sub("[REDACTED_CARD]", redacted)
        return GuardrailVerdict(allowed=True, reason="OK", sanitized_text=redacted)


class MultiTierMemory:
    """Layer 3: L1 Low-latency Hot Cache (Valkey interface) + L2 Durable Store (Firestore interface)."""

    def __init__(self, l1_max_turns: int = 6) -> None:
        self.l1_max_turns = l1_max_turns
        self._l1_valkey_cache: Dict[str, List[Dict[str, str]]] = {}
        self._l2_firestore_ledger: Dict[str, List[Dict[str, str]]] = {}

    def append_turn(self, session_id: str, role: str, content: str) -> None:
        entry = {"role": role, "content": content}
        self._l2_firestore_ledger.setdefault(session_id, []).append(entry)
        hot = self._l1_valkey_cache.setdefault(session_id, [])
        hot.append(entry)
        if len(hot) > self.l1_max_turns:
            self._l1_valkey_cache[session_id] = hot[-self.l1_max_turns :]

    def get_hot_context(self, session_id: str) -> List[Dict[str, str]]:
        return list(self._l1_valkey_cache.get(session_id, []))


@dataclass
class TraceSpan:
    trace_id: str
    span_name: str
    latency_ms: float
    attributes: Dict[str, object] = field(default_factory=dict)


class SixLayerEnterpriseAgent:
    """Layers 1-6 cohesive orchestrator with MCP tool dispatch & A2A agent card export."""

    def __init__(self, agent_name: str = "gcp-enterprise-support-agent") -> None:
        self.agent_name = agent_name
        self.guardrail = ModelArmorGuardrail()
        self.memory = MultiTierMemory(l1_max_turns=6)
        self.mcp_tools: Dict[str, Callable[[str], str]] = {}
        self.spans: List[TraceSpan] = []

    def register_mcp_tool(self, name: str, fn: Callable[[str], str]) -> None:
        self.mcp_tools[name] = fn

    def build_a2a_agent_card(self, base_url: str) -> Dict[str, object]:
        """Layer 2: Agent2Agent (A2A) /.well-known/agent.json descriptor."""
        return {
            "name": self.agent_name,
            "version": "1.0.0",
            "protocol": "A2A/1.0",
            "endpoint": f"{base_url.rstrip('/')}/a2a/tasks",
            "capabilities": {
                "streaming": True,
                "mcpTools": sorted(self.mcp_tools.keys()),
                "guardrails": "google-cloud-model-armor",
            },
        }

    def handle_request(self, session_id: str, user_input: str, tool_name: Optional[str] = None) -> Dict[str, object]:
        trace_id = uuid.uuid4().hex[:16]
        t0 = time.perf_counter()

        # Layer 4: Pre-inference Model Armor inspection
        verdict = self.guardrail.inspect(user_input)
        if not verdict.allowed:
            latency = round((time.perf_counter() - t0) * 1000.0, 3)
            self.spans.append(TraceSpan(trace_id, "guardrail.block", latency, {"reason": verdict.reason}))
            return {"status": "blocked", "reason": verdict.reason, "trace_id": trace_id}

        self.memory.append_turn(session_id, "user", verdict.sanitized_text)

        # Layer 1 & 2: ADK tool routing via MCP registry
        tool_output = ""
        if tool_name and tool_name in self.mcp_tools:
            tool_output = self.mcp_tools[tool_name](verdict.sanitized_text)

        raw_reply = (
            f"[{self.agent_name}] Processed cleanly with {len(self.memory.get_hot_context(session_id))} hot turns."
            + (f" Tool({tool_name}) => {tool_output}" if tool_output else "")
        )
        out_verdict = self.guardrail.inspect(raw_reply)
        self.memory.append_turn(session_id, "assistant", out_verdict.sanitized_text)

        # Layer 5 & 6: Groundedness rubric score & Cloud Trace span emission
        eval_score = 1.0 if out_verdict.allowed and "[REDACTED_" not in out_verdict.sanitized_text else 0.9
        latency = round((time.perf_counter() - t0) * 1000.0, 3)
        self.spans.append(
            TraceSpan(
                trace_id=trace_id,
                span_name="agent.handle_request",
                latency_ms=latency,
                attributes={"tool": tool_name or "none", "eval_score": eval_score},
            )
        )
        return {
            "status": "ok",
            "reply": out_verdict.sanitized_text,
            "eval_score": eval_score,
            "trace_id": trace_id,
        }
