"""Graph nodes. Each node takes the state and returns a partial state update.

intake -> (clarify | planner | responder)
planner -> researcher -> evaluator -> (researcher | responder)
"""
from __future__ import annotations

import re

from langchain_core.messages import AIMessage, HumanMessage

from . import tools
from .llm import polish_answer
from .state import AgentState, Finding, PlanStep
from .tools import ToolError, tokenize

MAX_RETRIES = 2          # attempts per tool call before falling back
MAX_REPLANS = 1          # how many times the evaluator may widen the plan
MIN_SOURCES = 2          # distinct sources needed to call the evidence "sufficient"

_PREFIX = re.compile(
    r"^\s*(please\s+)?(research|tell me about|find (out )?(about|information on)|"
    r"what (is|are)|explain|give me an overview of|look up)\s+", re.I)
_PRONOUN = re.compile(r"\b(it|its|they|them|their|that|this|those|these)\b", re.I)
_FOLLOW_START = re.compile(r"^\s*(and |also |but |so )?(what about|how about|compare|tell me more|more on|elaborate|why)", re.I)
_COMPARE = re.compile(r"\b(compare|vs\.?|versus|compared (to|with))\b", re.I)
_OTHER = re.compile(r"(?:compare\s+(?:it|this|them)?\s*(?:with|to|and)\s+|\bvs\.?\s+|\bversus\s+|compared (?:to|with)\s+)(.+)", re.I)


def _clean(text: str) -> str:
    return re.sub(r"[?!.]+$", "", _PREFIX.sub("", text.strip())).strip()


def _last_human(state: AgentState) -> str:
    for m in reversed(state.get("messages", [])):
        if isinstance(m, HumanMessage):
            return str(m.content)
    return ""


def _log(state: AgentState, line: str) -> list[str]:
    return [*state.get("trace", []), line]


# --------------------------------------------------------------------------- #
# 1. intake: decide what kind of turn this is, reset per-turn fields
# --------------------------------------------------------------------------- #
def intake(state: AgentState) -> dict:
    text = _last_human(state)
    memory = state.get("memory", {})
    last = state.get("last_subjects", [])
    reset = {"plan": [], "step": 0, "findings": [], "errors": [], "failed_tools": [], "replans": 0, "trace": [], "is_compare": False}

    if len(tokenize(text)) == 0:
        return {**reset, "intent": "clarify", "question": text, "subjects": []}

    is_followup = bool(last) and not text.lower().lstrip().startswith("research") and (
        bool(_PRONOUN.search(text)) or bool(_FOLLOW_START.match(text)) or bool(_COMPARE.search(text)))

    if not is_followup:
        topic = _clean(text)
        return {**reset, "intent": "new_research", "question": topic, "subjects": [topic],
                "trace": [f"intake: new research topic '{topic}'"]}

    subjects = list(last)
    is_compare = bool(_COMPARE.search(text))
    if is_compare and (m := _OTHER.search(text)):
        other = _clean(m.group(1))
        if other and other.lower() not in (s.lower() for s in subjects):
            subjects.append(other)

    # Can the answer come from what we already know? Every subject must have stored evidence,
    # and some non-subject word of the question must appear in that evidence.
    have_all = all(s in memory and memory[s] for s in subjects)
    subj_tokens = {t for s in subjects for t in tokenize(s)}
    focus = [t for t in tokenize(text) if t not in subj_tokens and t not in {"compare", "why", "also", "so", "but"}]
    stored = " ".join(f["text"] for s in subjects for f in memory.get(s, []))
    covered = bool(set(focus) & set(tokenize(stored)))
    intent = "followup_memory" if (have_all and (covered or is_compare)) else "followup_research"
    return {**reset, "intent": intent, "question": text, "subjects": subjects, "is_compare": is_compare,
            "trace": [f"intake: follow-up ({intent}) about {subjects}"]}


# --------------------------------------------------------------------------- #
# clarify: graceful exit for empty / meaningless input
# --------------------------------------------------------------------------- #
def clarify(state: AgentState) -> dict:
    msg = "I need a topic to research. Try something like: 'Research solar energy'."
    return {"messages": [AIMessage(content=msg)]}


# --------------------------------------------------------------------------- #
# 2. planner: turn the question into concrete tool calls
# --------------------------------------------------------------------------- #
def planner(state: AgentState) -> dict:
    memory = state.get("memory", {})
    question, subjects = state["question"], state["subjects"]
    # Only research subjects we have no evidence for yet (e.g. the new side of a comparison).
    targets = [s for s in subjects if s not in memory or not memory[s]] if state["intent"] == "followup_research" and state.get("is_compare") \
        else subjects if state["intent"] == "new_research" else subjects[:1]
    plan: list[PlanStep] = []
    for s in targets:
        if state["intent"] == "followup_research" and not state.get("is_compare"):
            focus = " ".join(t for t in tokenize(question) if t not in set(tokenize(s)))
            plan += [{"tool": "retrieve_documents", "query": f"{s} {focus}", "subject": s},
                     {"tool": "web_search", "query": f"{s} {focus}", "subject": s}]
        else:
            plan += [{"tool": "retrieve_documents", "query": s, "subject": s},
                     {"tool": "web_search", "query": s, "subject": s},
                     {"tool": "web_search", "query": f"{s} benefits challenges", "subject": s}]
    return {"plan": plan, "step": 0, "trace": _log(state, f"planner: {len(plan)} step(s)")}


# --------------------------------------------------------------------------- #
# 3. researcher: run ONE plan step, with retry + fallback to the other tool
# --------------------------------------------------------------------------- #
def researcher(state: AgentState) -> dict:
    step: PlanStep = state["plan"][state["step"]]
    errors, trace = list(state.get("errors", [])), list(state.get("trace", []))
    failed = list(state.get("failed_tools", []))
    results, used = None, step["tool"]

    # Primary tool first, then the other tools as fallbacks. A tool that already failed this
    # turn is skipped (circuit breaker) so we don't burn retries on every remaining step.
    for tool_name in [step["tool"], *[t for t in tools.TOOLS if t != step["tool"]]]:
        if tool_name in failed:
            continue
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                results = tools.execute_tool_call(tool_name, {"query": step["query"]})
                used = tool_name
                trace.append(f"researcher: {tool_name}('{step['query']}') -> {len(results)} result(s)")
                break
            except ToolError as e:
                trace.append(f"researcher: {tool_name} attempt {attempt}/{MAX_RETRIES} failed: {e}")
                if attempt == MAX_RETRIES:
                    failed.append(tool_name)
                    errors.append(f"{tool_name} failed after {MAX_RETRIES} attempts ({e})")
        if results is not None:
            break

    new: list[Finding] = [{"text": r["text"], "title": r["title"], "url": r["url"], "tool": used,
                           "subject": step["subject"]} for r in (results or [])]
    return {"findings": [*state.get("findings", []), *new], "step": state["step"] + 1,
            "errors": errors, "failed_tools": failed, "trace": trace}


# --------------------------------------------------------------------------- #
# 4. evaluator: decide whether to keep researching (conditional edge target)
# --------------------------------------------------------------------------- #
def evaluator(state: AgentState) -> dict:
    if state["step"] < len(state["plan"]):
        return {}  # plan not finished -> router sends us back to the researcher
    sources = {f["url"] for f in state.get("findings", [])}
    if len(sources) < MIN_SOURCES and state.get("replans", 0) < MAX_REPLANS:
        # Not enough evidence: widen the search to the bare subject names.
        planned = {(p["tool"], p["query"]) for p in state["plan"]}
        extra = [{"tool": t, "query": s, "subject": s} for s in state["subjects"] for t in tools.TOOLS
                 if (t, s) not in planned and t not in state.get("failed_tools", [])]
        if not extra:  # nothing new to try -> go with what we have
            return {"trace": _log(state, f"evaluator: {len(sources)} source(s); nothing new to try")}
        return {"plan": [*state["plan"], *extra], "replans": state.get("replans", 0) + 1,
                "trace": _log(state, f"evaluator: only {len(sources)} source(s); widening plan")}
    return {"trace": _log(state, f"evaluator: {len(sources)} source(s); moving to responder")}


# --------------------------------------------------------------------------- #
# 5. responder: synthesise an answer with numbered citations, update memory
# --------------------------------------------------------------------------- #
def _rank(findings: list[Finding], question: str, k: int) -> list[Finding]:
    q = set(tokenize(question))
    overlap = lambda f: len(q & set(tokenize(f["text"])))  # noqa: E731
    pool = [f for f in findings if overlap(f) > 0] or findings  # prefer on-topic evidence
    seen, ranked = set(), []
    for f in sorted(pool, key=lambda f: -overlap(f)):
        if f["text"] not in seen:
            seen.add(f["text"])
            ranked.append(f)
    return ranked[:k]


def responder(state: AgentState) -> dict:
    memory = {k: list(v) for k, v in state.get("memory", {}).items()}
    # Merge this turn's evidence into long-term (per-thread) memory, de-duplicated.
    for f in state.get("findings", []):
        if f["text"] not in {x["text"] for x in memory.setdefault(f["subject"], [])}:
            memory[f["subject"]].append(f)

    subjects, question = state["subjects"], state["question"]
    pool = {s: memory.get(s, []) for s in subjects}
    chosen: list[tuple[str, Finding]] = []
    if state["intent"] == "new_research":
        chosen = [(s, f) for s in subjects for f in _rank(pool[s], s + " benefits challenges", 5)]
    else:
        per = 3
        chosen = [(s, f) for s in subjects for f in _rank(pool[s], question, per)]

    lines, cites, body = [], {}, ""
    if not chosen:
        body = f"I couldn't find anything on '{question}' with my tools. Try rephrasing or a different topic."
    else:
        cur = None
        for s, f in chosen:
            n = cites.setdefault(f["url"], len(cites) + 1)
            if len(subjects) > 1 and s != cur:
                lines.append(f"{s}:")
                cur = s
            lines.append(f"- {f['text']} [{n}]")
        head = "Here is what I found" if state["intent"] != "followup_memory" else "From what I already gathered"
        body = f"{head} on {' vs '.join(subjects)}:\n" + "\n".join(lines)
        evidence = "\n".join(f"[{cites[f['url']]}] {f['text']}" for _, f in chosen)
        polished = polish_answer(question, evidence)
        if polished:
            body = polished

    notes = []
    for e in state.get("errors", []):
        notes.append(f"Note: {e}; I used the other available tool instead where possible.")
    if chosen and len(cites) < MIN_SOURCES and state["intent"] != "followup_memory":
        notes.append(f"Low confidence: only {len(cites)} source found.")
    src_lines = []
    seen = {}
    for _, f in chosen:
        seen.setdefault(f["url"], f)
    for url, n in cites.items():
        f = seen[url]
        src_lines.append(f"[{n}] {f['title']} - {url}")
    answer = body + ("\n\nSources:\n" + "\n".join(src_lines) if src_lines else "")
    if notes:
        answer += "\n\n" + "\n".join(notes)

    return {"messages": [AIMessage(content=answer)], "memory": memory,
            "last_subjects": subjects if chosen else state.get("last_subjects", []),
            "trace": _log(state, "responder: answer written, memory updated")}
