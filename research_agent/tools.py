"""Tools the agent can call.

Two tools are provided, both runnable offline with no API keys:

  * web_search          - SIMULATED web search over data/simulated_web.json
  * retrieve_documents  - keyword retrieval over the local knowledge_base/*.md files

Swapping in a real search API only means rewriting `web_search` (see README).
Tools are exposed through a registry and invoked via `execute_tool_call`,
which gives the researcher node a uniform "function calling" interface.
"""
from __future__ import annotations

import json
import math
import os
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KB_DIR = ROOT / "knowledge_base"
WEB_FILE = ROOT / "data" / "simulated_web.json"

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "for", "from", "how", "in", "is",
    "it", "its", "of", "on", "or", "that", "the", "their", "this", "to", "was", "what", "which",
    "with", "about", "main", "me", "tell", "more", "please", "does", "do", "vs", "versus",
}

# Flip this (CLI command `/fail`, or env var) to demonstrate graceful error handling.
SIMULATE_SEARCH_FAILURE = os.getenv("SIMULATE_SEARCH_FAILURE") == "1"


class ToolError(Exception):
    """Raised when a tool fails in an expected, recoverable way."""


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens without stopwords and with a crude plural stem."""
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [w[:-1] if len(w) > 3 and w.endswith("s") else w for w in words if w not in STOPWORDS]


# --------------------------------------------------------------------------- #
# Tool 1: simulated web search
# --------------------------------------------------------------------------- #
def web_search(query: str, max_results: int = 3) -> list[dict]:
    """Return the top matching (simulated) web results for `query`."""
    if SIMULATE_SEARCH_FAILURE:
        raise ToolError("search backend timed out (simulated failure)")
    results = json.loads(WEB_FILE.read_text(encoding="utf-8"))
    q = set(tokenize(query))
    scored = []
    for r in results:
        # Keywords count double so topical matches beat incidental snippet matches.
        kw_hits = len(q & set(tokenize(" ".join(r["keywords"]))))
        if kw_hits:  # must match a curated keyword; snippet-only matches are too noisy
            scored.append((2 * kw_hits + len(q & set(tokenize(r["snippet"]))), r))
    scored.sort(key=lambda s: -s[0])
    return [
        {"text": r["snippet"], "title": r["title"], "url": r["url"]}
        for _, r in scored[:max_results]
    ]


# --------------------------------------------------------------------------- #
# Tool 2: local document retrieval (tiny TF-IDF over paragraphs)
# --------------------------------------------------------------------------- #
def _load_paragraphs() -> list[dict]:
    """Split every knowledge-base file into paragraphs, keeping title and source URL."""
    paras = []
    for path in sorted(KB_DIR.glob("*.md")):
        lines = path.read_text(encoding="utf-8").strip().splitlines()
        title = lines[0].lstrip("# ").strip()
        m = re.search(r"\((https?://[^)]+)\)", lines[1]) if len(lines) > 1 else None
        url = m.group(1) if m else f"kb/{path.name}"
        for block in "\n".join(lines[2:]).split("\n\n"):
            block = block.strip()
            if block:
                paras.append({"text": block, "title": f"{title} (local KB: {path.name})", "url": url})
    return paras


def retrieve_documents(query: str, max_results: int = 3) -> list[dict]:
    """Return the knowledge-base paragraphs most relevant to `query`."""
    paras = _load_paragraphs()
    docs = [Counter(tokenize(p["text"] + " " + p["title"])) for p in paras]
    n = len(docs)
    scored = []
    for p, tf in zip(paras, docs):
        score = 0.0
        for tok in set(tokenize(query)):
            if tf[tok]:
                df = sum(1 for d in docs if d[tok])
                score += (1 + math.log(tf[tok])) * math.log(1 + n / df)  # TF-IDF
        if score:
            scored.append((score, p))
    scored.sort(key=lambda s: -s[0])
    return [dict(p) for _, p in scored[:max_results]]


# --------------------------------------------------------------------------- #
# Registry + uniform dispatcher ("function calling")
# --------------------------------------------------------------------------- #
TOOLS = {
    "web_search": {"fn": web_search, "description": "Search the (simulated) web for snippets and URLs."},
    "retrieve_documents": {"fn": retrieve_documents, "description": "Retrieve paragraphs from the local knowledge base."},
}


def execute_tool_call(name: str, args: dict) -> list[dict]:
    """Dispatch a tool call by name. Unknown tools raise ToolError, not KeyError."""
    if name not in TOOLS:
        raise ToolError(f"unknown tool '{name}'")
    return TOOLS[name]["fn"](**args)
