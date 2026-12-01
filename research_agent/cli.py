"""Interactive CLI. State persists per --thread; with --db it also survives restarts."""
from __future__ import annotations

import argparse
import sqlite3

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import MemorySaver

from . import tools
from .graph import build_graph


def make_checkpointer(db: str | None):
    """SQLite file = state survives process restarts; otherwise in-memory (lost on exit)."""
    if not db:
        return MemorySaver()
    from langgraph.checkpoint.sqlite import SqliteSaver
    return SqliteSaver(sqlite3.connect(db, check_same_thread=False))


def ask(graph, thread: str, text: str, verbose: bool = True) -> str:
    """Send one user turn; stream node updates so the demo shows which nodes ran."""
    config = {"configurable": {"thread_id": thread}}
    answer, shown = "", 0
    for update in graph.stream({"messages": [HumanMessage(text)]}, config, stream_mode="updates"):
        for node, delta in update.items():
            delta = delta or {}
            if verbose:
                print(f"  [node: {node}]")
                for line in delta.get("trace", [])[shown:]:   # print only trace lines not yet shown
                    print(f"      {line}")
                shown = max(shown, len(delta.get("trace", [])))
            if node in ("responder", "clarify"):
                answer = delta["messages"][-1].content
    return answer


def main() -> None:
    p = argparse.ArgumentParser(description="LangGraph research assistant")
    p.add_argument("--thread", default="default", help="conversation id (state is kept per thread)")
    p.add_argument("--db", help="SQLite file for persistence across restarts, e.g. agent_state.sqlite")
    args = p.parse_args()
    graph = build_graph(make_checkpointer(args.db))
    print("Research assistant. Commands: /state  /fail (toggle search failure)  /quit")
    while True:
        try:
            text = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if text == "/quit":
            break
        if text == "/fail":
            tools.SIMULATE_SEARCH_FAILURE = not tools.SIMULATE_SEARCH_FAILURE
            print(f"web_search failure simulation: {'ON' if tools.SIMULATE_SEARCH_FAILURE else 'OFF'}")
            continue
        if text == "/state":
            st = graph.get_state({"configurable": {"thread_id": args.thread}}).values
            print("subjects remembered:", {k: len(v) for k, v in st.get("memory", {}).items()})
            print("messages so far:", len(st.get("messages", [])))
            continue
        print("\nagent>", ask(graph, args.thread, text))


if __name__ == "__main__":
    main()
