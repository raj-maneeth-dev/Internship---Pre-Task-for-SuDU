---
title: "Research Assistant Agent (LangGraph) - Write-up"
---

## 1. Architecture

![Graph architecture. Dashed arrows are conditional edges.](docs/architecture.png){width=3.8in}

Six nodes share one typed state (`AgentState`). **intake** classifies each turn (new topic, follow-up answerable from memory, follow-up needing research, or empty input) and resets per-turn fields. **planner** turns the question into tool calls. **researcher** runs one plan step per visit. **evaluator** decides whether to loop back or finish. **responder** writes a cited answer and updates memory. **clarify** handles empty input. Conditional edges: after `intake` (3-way) and after `evaluator` (loop vs. finish). Tools: `web_search` (simulated, offline) and `retrieve_documents` (TF-IDF over local markdown), called through a registry and a single `execute_tool_call` dispatcher.

**State and persistence.** `messages` uses the `add_messages` reducer; `memory` (subject to findings) and `last_subjects` persist across turns. A checkpointer keyed by `thread_id` stores state after every node: `MemorySaver` by default, SQLite with `--db` so a conversation survives a restart (covered by a test).

## 2. Design decisions and trade-offs

- **One plan step per researcher visit.** The loop `researcher -> evaluator -> researcher` is slightly more verbose than a single node that runs the whole plan, but every step is checkpointed, visible in the stream, and the evaluator can change the plan mid-run.
- **Memory-first follow-ups.** If the stored evidence already covers a follow-up ("What are its main challenges?"), the graph skips planning and research entirely. This is cheaper and faster, and makes state reuse observable. The cost is a coverage heuristic that can wrongly decide "covered".
- **Findings carry their source.** Every finding stores title, URL and tool, so citations are built from data, never generated, and cannot drift from the evidence.
- **Graceful degradation.** Tool calls retry twice, then fall back to the other tool; a per-turn circuit breaker stops retrying a tool that has already failed. The answer states what failed and flags low confidence when fewer than two sources were found.
- **Deterministic by default, LLM optional.** Intent detection and planning use regex and keyword heuristics, so the agent runs and tests without API keys. The graph structure is what carries over to an LLM-driven version. The optional LLM step only rewrites the final answer and can never fail the graph.
- **Simulated search.** The web corpus is a small JSON file with real URLs and my own paraphrased snippets. That is honest for a pre-task but means "web search" coverage is limited to eight pages.

## 3. What I would improve with more time

1. Replace the heuristics in `intake` and `planner` with LLM structured output (tool calling), keeping the same nodes and edges.
2. Plug in a real search API and embedding-based retrieval, with chunking and de-duplication across sources.
3. Verify claims: add a node that checks each answer sentence against its cited evidence.
4. Use LangGraph's `Send` to run plan steps in parallel, and `interrupt` for a human-approval step on expensive searches.
5. Evaluation set with tracked metrics (source coverage, citation accuracy), plus tracing.

## 4. One challenge and how I solved it

**Problem:** when `web_search` was down, my first demo run retried it on every plan step (six failed calls), and the evaluator then "widened" the plan with queries that had already run, repeating work for no new evidence.
**Fix:** a `failed_tools` field in state acts as a circuit breaker so a tool that failed twice is skipped for the rest of the turn, and the evaluator only widens the plan with queries not already planned or tied to a failed tool. If nothing new can be tried it moves on. A test asserts the degraded answer still carries sources and a failure note.
