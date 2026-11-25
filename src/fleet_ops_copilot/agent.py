"""Agent tool calling loop over simulated fleet data.

Implements the design in DESIGN.md section 9. The loop is a hand written
decide, call, observe cycle:

1. A planner decides the next action from the question and the
   observations collected so far. The default planner is deterministic
   and rule based, so the whole loop runs offline with no API key and
   its decisions can be unit tested. A real language model planner can
   replace it behind the same Planner protocol.
2. Tools return simulated device state, simulated rollout state, or
   document chunks from the hybrid retriever. Tool errors, including an
   unknown device or rollout id, are observations with a found flag,
   never exceptions and never invented state.
3. The loop has a hard step limit (default 6 tool calls per question).
   Reaching the limit ends the run with a partial answer that states
   what could not be confirmed.
4. Every tool call is logged as one structured record: step number,
   timestamp, tool name, arguments, result summary, duration, and
   whether the call succeeded. The log is part of the response, so a
   diagnosis path can be replayed and explained.

Simulated data lives in fleet_data.py. The agent never presents
simulated state as real fleet state, and every response says so.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Protocol, runtime_checkable

from . import fleet_data
from .retrieval import HybridRetriever

MAX_STEPS_DEFAULT = 6

_DEVICE_RE = re.compile(r"\b(?:gw|sensor|node|dev)-[a-z0-9]+(?:-[a-z0-9]+)*\b", re.IGNORECASE)
_ROLLOUT_RE = re.compile(r"\brollout-[a-z0-9]+(?:-[a-z0-9]+)*\b", re.IGNORECASE)

# Diagnosis search queries keyed by the error state a status tool
# reported. Each query uses the vocabulary of the matching corpus
# troubleshooting guide, so retrieval lands on the right document.
_ERROR_QUERIES = {
    "cloud_unreachable": (
        "gateway solid amber LED cannot reach the cloud connectivity loss"
    ),
    "low_battery": "sensor node low battery drain diagnosis steps",
    "unreachable": (
        "sensor node unreachable check battery and distance from the gateway"
    ),
    "hardware_fault": "gateway blinking red LED hardware fault",
}
_ROLLOUT_PROBLEM_QUERY = (
    "failed rollout diagnosis steps stop expansion rollback previous "
    "configuration version"
)


@dataclass
class ToolCall:
    tool_name: str
    arguments: dict


@dataclass
class ToolCallLog:
    step: int
    timestamp: str
    tool_name: str
    arguments: dict
    result_summary: str
    duration_ms: float
    ok: bool

    def to_dict(self) -> dict:
        return {
            "step": self.step,
            "timestamp": self.timestamp,
            "tool_name": self.tool_name,
            "arguments": self.arguments,
            "result_summary": self.result_summary,
            "duration_ms": round(self.duration_ms, 3),
            "ok": self.ok,
        }


class AgentTools:
    """The three agent tools. Each returns a plain dict observation."""

    def __init__(self, retriever: HybridRetriever) -> None:
        self._retriever = retriever

    def get_device_status(self, device_id: str) -> dict:
        record = fleet_data.DEVICES.get(device_id.strip().lower())
        if record is None:
            return {
                "found": False,
                "device_id": device_id,
                "error": f"no simulated device with id {device_id}",
                "simulation": True,
            }
        result = record.to_dict()
        result["found"] = True
        return result

    def get_rollout_status(self, rollout_id: str) -> dict:
        record = fleet_data.ROLLOUTS.get(rollout_id.strip().lower())
        if record is None:
            return {
                "found": False,
                "rollout_id": rollout_id,
                "error": f"no simulated rollout with id {rollout_id}",
                "simulation": True,
            }
        result = record.to_dict()
        result["found"] = True
        return result

    def search_docs(self, query: str, k: int = 3) -> dict:
        results = self._retriever.search(query, k=k)
        return {
            "found": bool(results),
            "query": query,
            "results": [
                {
                    "chunk_id": r.chunk.chunk_id,
                    "doc_id": r.chunk.doc_id,
                    "title": r.chunk.title,
                    "heading_path": r.chunk.heading_path,
                    "text": r.chunk.text,
                    "score": r.score,
                }
                for r in results
            ],
            "simulation": True,
        }

    def dispatch(self, call: ToolCall) -> dict:
        if call.tool_name == "get_device_status":
            return self.get_device_status(str(call.arguments["device_id"]))
        if call.tool_name == "get_rollout_status":
            return self.get_rollout_status(str(call.arguments["rollout_id"]))
        if call.tool_name == "search_docs":
            return self.search_docs(
                str(call.arguments["query"]),
                k=int(call.arguments.get("k", 3)),
            )
        raise ValueError(f"unknown tool {call.tool_name}")


@runtime_checkable
class Planner(Protocol):
    """Decides the next tool call, or None to finish with an answer."""

    def next_call(
        self, question: str, observations: list[dict]
    ) -> ToolCall | None:
        ...


def _find_device_id(question: str) -> str | None:
    match = _DEVICE_RE.search(question)
    return match.group(0).lower() if match else None


def _find_rollout_id(question: str) -> str | None:
    match = _ROLLOUT_RE.search(question)
    return match.group(0).lower() if match else None


def _observation_for(observations: list[dict], tool_name: str) -> dict | None:
    for obs in observations:
        if obs["tool_name"] == tool_name:
            return obs["result"]
    return None


class RuleBasedPlanner:
    """Deterministic planner implementing the routing in DESIGN.md
    section 9: status tools for questions about a specific device or
    rollout, search_docs for how and why questions, and both combined
    for a diagnosis (fetch the state first, then search the matching
    troubleshooting guide)."""

    def next_call(
        self, question: str, observations: list[dict]
    ) -> ToolCall | None:
        device_id = _find_device_id(question)
        rollout_id = _find_rollout_id(question)
        docs = _observation_for(observations, "search_docs")

        if device_id is not None:
            device = _observation_for(observations, "get_device_status")
            if device is None:
                return ToolCall("get_device_status", {"device_id": device_id})
            if device.get("found") and device.get("error_state"):
                if docs is None:
                    query = _ERROR_QUERIES.get(
                        device["error_state"],
                        f"{device['device_type']} {device['error_state']} diagnosis",
                    )
                    return ToolCall("search_docs", {"query": query, "k": 3})
            return None

        if rollout_id is not None:
            rollout = _observation_for(observations, "get_rollout_status")
            if rollout is None:
                return ToolCall("get_rollout_status", {"rollout_id": rollout_id})
            if rollout.get("found") and (
                rollout.get("phase") == "failed" or rollout.get("error_summary")
            ):
                if docs is None:
                    return ToolCall(
                        "search_docs", {"query": _ROLLOUT_PROBLEM_QUERY, "k": 3}
                    )
            return None

        if docs is None:
            return ToolCall("search_docs", {"query": question, "k": 3})
        return None


def _summarize(call: ToolCall, result: dict) -> str:
    if call.tool_name == "get_device_status":
        if not result.get("found"):
            return f"device {result.get('device_id')} not found"
        return (
            f"device {result['device_id']} status {result['status']}, "
            f"error_state {result['error_state']}"
        )
    if call.tool_name == "get_rollout_status":
        if not result.get("found"):
            return f"rollout {result.get('rollout_id')} not found"
        return (
            f"rollout {result['rollout_id']} phase {result['phase']}, "
            f"succeeded {result['succeeded']}, failed {result['failed']}, "
            f"pending {result['pending']}"
        )
    if call.tool_name == "search_docs":
        top = result["results"][0] if result.get("results") else None
        top_text = f", top {top['doc_id']}" if top else ""
        return f"{len(result.get('results', []))} chunks{top_text}"
    return str(result)[:120]


def _best_sentence(text: str, query: str) -> str:
    """Pick the sentence in a chunk that overlaps the search query most,
    so the diagnosis path quotes the relevant line of the guide rather
    than whatever sentence happens to come first in the section."""
    text = " ".join(text.split())
    sentences = []
    for part in text.split(". "):
        sentence = part.strip().lstrip("#").strip()
        if sentence:
            sentences.append(sentence.rstrip(".") + ".")
    if not sentences:
        return text
    query_tokens = set(re.findall(r"[a-z0-9]+", query.lower()))
    return max(
        sentences,
        key=lambda s: len(
            query_tokens & set(re.findall(r"[a-z0-9]+", s.lower()))
        ),
    )


def _compose_answer(question: str, observations: list[dict]) -> str:
    parts: list[str] = []
    device = _observation_for(observations, "get_device_status")
    rollout = _observation_for(observations, "get_rollout_status")
    docs = _observation_for(observations, "search_docs")

    if device is not None:
        if not device.get("found"):
            parts.append(
                f"No simulated device with id {device.get('device_id')} "
                "exists, so its state cannot be confirmed."
            )
        else:
            battery = (
                f", battery {device['battery_percent']} percent"
                if device["battery_percent"] is not None
                else ""
            )
            parts.append(
                f"Device {device['device_id']} ({device['device_type']}) is "
                f"{device['status']}, on firmware {device['firmware_version']}, "
                f"last seen {device['last_seen']}{battery}. "
                f"{device['detail']}"
            )
    if rollout is not None:
        if not rollout.get("found"):
            parts.append(
                f"No simulated rollout with id {rollout.get('rollout_id')} "
                "exists, so its state cannot be confirmed."
            )
        else:
            parts.append(
                f"Rollout {rollout['rollout_id']} is in phase "
                f"{rollout['phase']} at step {rollout['current_step']}: "
                f"{rollout['succeeded']} of {rollout['target_count']} "
                f"devices succeeded, {rollout['failed']} failed, "
                f"{rollout['pending']} pending, configuration version "
                f"{rollout['config_version']}."
            )
            if rollout.get("error_summary"):
                parts.append(rollout["error_summary"])
    if docs is not None and docs.get("results"):
        top = docs["results"][0]
        parts.append(
            "Diagnosis path from the documents: "
            f"{_best_sentence(top['text'], docs.get('query', ''))} "
            f"[{top['doc_id']}, {top['heading_path']}]"
        )
    if not parts:
        parts.append("No tool returned usable information for this question.")
    parts.append("All device and rollout state above is simulated data.")
    return " ".join(parts)


@dataclass
class AgentResponse:
    question: str
    answer: str
    completed: bool
    limit_reached: bool
    tool_calls: list[ToolCallLog] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "question": self.question,
            "answer": self.answer,
            "completed": self.completed,
            "limit_reached": self.limit_reached,
            "tool_calls": [c.to_dict() for c in self.tool_calls],
        }


class Agent:
    """The decide, call, observe loop with logging and a step limit."""

    def __init__(
        self,
        tools: AgentTools,
        planner: Planner | None = None,
        max_steps: int = MAX_STEPS_DEFAULT,
    ) -> None:
        if max_steps <= 0:
            raise ValueError("max_steps must be positive")
        self._tools = tools
        self._planner = planner or RuleBasedPlanner()
        self._max_steps = max_steps

    def run(self, question: str) -> AgentResponse:
        question = (question or "").strip()
        observations: list[dict] = []
        logs: list[ToolCallLog] = []
        for step in range(1, self._max_steps + 1):
            call = self._planner.next_call(question, observations)
            if call is None:
                return AgentResponse(
                    question=question,
                    answer=_compose_answer(question, observations),
                    completed=True,
                    limit_reached=False,
                    tool_calls=logs,
                )
            started = time.perf_counter()
            try:
                result = self._tools.dispatch(call)
                ok = True
                summary = _summarize(call, result)
            except Exception as exc:  # a tool error is an observation
                duration_ms = (time.perf_counter() - started) * 1000.0
                logs.append(ToolCallLog(
                    step=step,
                    timestamp=datetime.now(timezone.utc).isoformat(),
                    tool_name=call.tool_name,
                    arguments=call.arguments,
                    result_summary=f"tool error: {exc}",
                    duration_ms=duration_ms,
                    ok=False,
                ))
                answer = _compose_answer(question, observations)
                return AgentResponse(
                    question=question,
                    answer=(
                        f"{answer} The {call.tool_name} tool failed with "
                        f"an error ({exc}), so the run stopped and this "
                        "part could not be confirmed."
                    ),
                    completed=False,
                    limit_reached=False,
                    tool_calls=logs,
                )
            duration_ms = (time.perf_counter() - started) * 1000.0
            logs.append(ToolCallLog(
                step=step,
                timestamp=datetime.now(timezone.utc).isoformat(),
                tool_name=call.tool_name,
                arguments=call.arguments,
                result_summary=summary,
                duration_ms=duration_ms,
                ok=ok,
            ))
            observations.append(
                {"tool_name": call.tool_name, "arguments": call.arguments,
                 "result": result}
            )
        answer = _compose_answer(question, observations)
        return AgentResponse(
            question=question,
            answer=(
                f"{answer} The step limit of {self._max_steps} tool calls "
                "was reached, so this is a partial answer and anything "
                "not covered above could not be confirmed."
            ),
            completed=False,
            limit_reached=True,
            tool_calls=logs,
        )
