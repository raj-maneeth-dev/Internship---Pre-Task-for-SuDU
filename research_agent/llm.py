"""Optional LLM polish step.

The agent works fully offline with deterministic heuristics. If ANTHROPIC_API_KEY is set
and `langchain-anthropic` is installed, the responder asks an LLM to rewrite the evidence
into a fluent answer. ANY failure here returns None and the heuristic answer is used, so the
LLM can never break the graph. (This path is optional and not exercised by the unit tests.)
"""
from __future__ import annotations

import os


def polish_answer(question: str, evidence: str) -> str | None:
    if not os.getenv("ANTHROPIC_API_KEY"):
        return None
    try:
        from langchain_anthropic import ChatAnthropic

        llm = ChatAnthropic(model=os.getenv("RESEARCH_AGENT_MODEL", "claude-sonnet-5-5"), max_tokens=700)
        prompt = (
            "Answer the question using ONLY the numbered evidence below. Keep the [n] citation "
            "markers next to the claims they support. Be concise.\n\n"
            f"Question: {question}\n\nEvidence:\n{evidence}"
        )
        return llm.invoke(prompt).content
    except Exception:  # noqa: BLE001 - optional enhancement, never fatal
        return None
