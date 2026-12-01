"""Scripted demo: multi-step conversation, state kept across turns, tools visible, error handled.

Run:  python demo.py            (add --restart-test to also show persistence across a 'restart')
"""
import os
import sys
import tempfile

from research_agent import tools
from research_agent.cli import ask, make_checkpointer
from research_agent.graph import build_graph


def turn(graph, thread, text):
    print(f"\n{'=' * 70}\nyou> {text}")
    print(ask(graph, thread, text))
    print("\nagent>", end=" ")


def main():
    db = os.path.join(tempfile.mkdtemp(), "demo_state.sqlite")
    graph = build_graph(make_checkpointer(db))
    t = "demo"

    def run(text):
        print(f"\n{'=' * 70}\nyou> {text}")
        out = ask(graph, t, text)
        print(f"\nagent> {out}")

    run("Research solar energy")                      # 1. full research: planner -> researcher x3 -> evaluator -> responder
    run("What are its main challenges?")              # 2. follow-up answered from MEMORY (no tool calls)
    run("Compare it with electric vehicles")          # 3. multi-step: researches only the NEW subject, merges with memory
    tools.SIMULATE_SEARCH_FAILURE = True              # 4. error case: web search breaks mid-conversation
    run("Research retrieval-augmented generation")
    tools.SIMULATE_SEARCH_FAILURE = False

    if "--restart-test" in sys.argv:                  # 5. persistence: brand-new graph + same SQLite file
        print("\n" + "#" * 70 + "\n# simulating a process restart (new graph object, same SQLite file)")
        graph = build_graph(make_checkpointer(db))
        run("What are its main benefits?")


if __name__ == "__main__":
    main()
