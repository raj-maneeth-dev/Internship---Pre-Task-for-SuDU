# Research Assistant Agent (LangGraph)

A multi-turn research agent built with **LangGraph**. Give it a topic; it plans, calls tools, evaluates whether it has enough evidence, and answers with numbered **sources**. It remembers what it learned, so follow-up questions are answered from state and comparisons only research what is new.

Runs **offline with no API keys** (simulated web search + local knowledge base). Tested with Python 3.12, `langgraph 1.2.24`, `langchain-core 1.8.5`.

![architecture](docs/architecture.png)

## Setup

**Requirements:** Python 3.10 - 3.13 (tested on 3.12 and 3.13). Python 3.14+ may fail to install because some dependencies have no prebuilt wheels yet. No API keys needed.

**Windows (PowerShell)**

```powershell
py -3.13 -m venv .venv                 # or py -3.12
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pytest -q      # expect: 8 passed
```

**macOS / Linux**

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pytest -q          # expect: 8 passed
```

(Using `.venv\Scripts\python` / `.venv/bin/python` runs Python inside the virtual environment, so no activation step is needed.)

## Run

Interactive chat (you type each message; state is kept for the session):

```powershell
.venv\Scripts\python -m research_agent.cli                                   # Windows
.venv/bin/python -m research_agent.cli                                        # macOS / Linux
```

To keep state across restarts, add `--db agent_state.sqlite --thread me`.

Scripted demo that plays a fixed conversation automatically: `python demo.py --restart-test` (use the venv's python as above).

Chat commands: `/state` (what the agent remembers), `/fail` (toggle a simulated search outage), `/quit`.

Try this conversation:

| You | What happens |
|---|---|
| `Research solar energy` | planner -> 3 researcher steps (both tools) -> evaluator -> responder with `[1] [2]` sources |
| `What are its main challenges?` | answered **from memory**: no planner/researcher, no tool calls |
| `Compare it with electric vehicles` | researches only the **new** subject, merges with stored evidence |
| `/fail` then `Research retrieval-augmented generation` | `web_search` fails twice, agent falls back to the local KB and tells you |

## How it maps to the requirements

| Requirement | Where |
|---|---|
| Research topic as input | `intake` node (`research_agent/nodes.py`) |
| >= 2 tools | `web_search`, `retrieve_documents` in `research_agent/tools.py` |
| Tool/function-calling mechanism | `TOOLS` registry + `execute_tool_call` dispatcher; plan steps are `{tool, query}` calls |
| >= 3 nodes | intake, planner, researcher, evaluator, responder, clarify |
| Conditional edges | `route_after_intake` (3-way), `route_after_evaluator` (loop/finish) in `graph.py` |
| State management | typed `AgentState` in `state.py`; per-turn fields reset in `intake`, persistent fields kept |
| Multi-turn state / persistence | checkpointer per `thread_id`: `MemorySaver`, or SQLite with `--db` |
| Sources | each finding stores title + URL + tool; answers list `Sources:` with `[n]` markers |
| Error handling | retry x2, fallback to other tool, circuit breaker, user-visible note, low-confidence flag; empty input -> `clarify` |

## Project layout

```
research_agent/  state.py  tools.py  nodes.py  graph.py  llm.py  cli.py
knowledge_base/  local documents used by retrieve_documents
data/            simulated_web.json (corpus for the simulated web_search)
tests/           test_agent.py
demo.py          scripted demo     docs/DEMO_SCRIPT.md   recording guide
WRITEUP.md/.pdf  1-2 page write-up with architecture diagram
```

## Honest limitations

- `web_search` is **simulated** (8 curated pages with real URLs and paraphrased snippets). Replace the body of `web_search` in `tools.py` with a real API (Tavily, SerpAPI, DuckDuckGo) returning `[{"text", "title", "url"}]` and nothing else changes.
- Intent detection and planning are **heuristic** (regex/keywords), chosen so everything is deterministic and testable offline. Follow-up detection is brittle, for example a pronoun after a multi-subject comparison refers only to the last turn's subjects.
- Optional LLM polish: `pip install langchain-anthropic` and set `ANTHROPIC_API_KEY` to have the responder rewrite the evidence into prose (model via `RESEARCH_AGENT_MODEL`). This path is **not covered by tests** and falls back silently on any error.
- Add your own topics by dropping a markdown file in `knowledge_base/` (line 1 `# Title`, line 2 `Source: Name (https://url)`, then paragraphs) and entries in `data/simulated_web.json`.
