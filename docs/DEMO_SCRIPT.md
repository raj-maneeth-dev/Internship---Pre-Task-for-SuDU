# Demo script (about 3 minutes)

Record the terminal (or share screen) running `python -m research_agent.cli --db demo.sqlite --thread demo`.
Delete `demo.sqlite` first for a clean run.

1. **Intro (15s).** Show `docs/architecture.png`: six nodes, dashed lines are conditional edges.
2. **Multi-step query (45s).** Type `Research solar energy`. Point at the streamed `[node: ...]` lines:
   intake -> planner -> researcher x3 (both tools: `retrieve_documents`, `web_search`) -> evaluator -> responder.
   Highlight the `[1] [2]` citations and the Sources list.
3. **State across turns (45s).** Type `What are its main challenges?`. Only intake -> responder runs and
   no tool is called, because the answer comes from stored memory. Then `Compare it with electric vehicles`:
   only the new subject is researched. Run `/state` to show both subjects stored.
4. **Persistence (30s).** Type `/quit`, restart the same command, type `What are its main benefits?` (or a follow-up about
   solar/EVs). The agent still answers from memory because state was reloaded from SQLite.
5. **Error handling (30s).** Type `/fail`, then `Research retrieval-augmented generation`. Show the failed attempts in
   the trace, the fallback to the local KB, and the note + low-confidence flag in the answer.
6. **Close (15s).** `pytest -q` shows 8 passing tests.
