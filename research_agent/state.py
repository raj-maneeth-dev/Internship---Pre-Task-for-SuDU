"""Shared graph state.

LangGraph passes one state object through every node. Each node returns a
*partial* dict and LangGraph merges it in. Only `messages` uses a reducer
(`add_messages` appends); every other field is simply overwritten.

Fields are split in two groups:
  * PER-TURN fields are reset by the `intake` node at the start of each user turn.
  * PERSISTENT fields (`memory`, `last_subjects`, `messages`) survive across turns
    because the checkpointer stores the full state under a thread_id.
"""
from __future__ import annotations

from typing import Annotated, Literal, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

Intent = Literal["clarify", "new_research", "followup_memory", "followup_research"]


class Finding(TypedDict):
    """One piece of evidence plus where it came from (needed for citations)."""
    text: str
    title: str
    url: str
    tool: str
    subject: str


class PlanStep(TypedDict):
    tool: str      # name in tools.TOOLS
    query: str     # argument passed to the tool
    subject: str   # which subject this evidence is about


class AgentState(TypedDict, total=False):
    # ---- persistent across turns ----
    messages: Annotated[list[AnyMessage], add_messages]  # full conversation
    memory: dict[str, list[Finding]]                     # subject -> findings gathered so far
    last_subjects: list[str]                             # subjects of the previous turn

    # ---- per-turn (reset in intake) ----
    intent: Intent
    question: str            # cleaned user question for this turn
    subjects: list[str]      # what this turn is about (2 entries for comparisons)
    is_compare: bool
    plan: list[PlanStep]
    step: int                # index of the next plan step to run
    findings: list[Finding]  # evidence collected this turn
    errors: list[str]        # graceful-degradation notes shown to the user
    failed_tools: list[str]  # tools that failed this turn (circuit breaker: not retried again)
    replans: int             # how many times the evaluator widened the plan
    trace: list[str]         # human-readable log of tool calls (used by the demo)
