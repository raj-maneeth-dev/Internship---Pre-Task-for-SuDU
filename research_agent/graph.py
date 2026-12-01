r"""Assemble the LangGraph.

            +--------+  clarify   +---------+
 START ---> | intake | ---------> | clarify | ---> END
            +--------+            +---------+
              |   \  followup_memory (no research needed)
              |    +---------------------------------+
              v new_research / followup_research     v
          +---------+     +------------+     +-----------+  enough  +-----------+
          | planner | --> | researcher | --> | evaluator | -------> | responder | ---> END
          +---------+     +------------+     +-----------+          +-----------+
                               ^   more steps / widened plan |
                               +-----------------------------+
"""
from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from .nodes import clarify, evaluator, intake, planner, researcher, responder
from .state import AgentState


def route_after_intake(state: AgentState) -> str:
    """Conditional edge #1: pick the path based on the turn's intent."""
    return {"clarify": "clarify", "followup_memory": "responder"}.get(state["intent"], "planner")


def route_after_evaluator(state: AgentState) -> str:
    """Conditional edge #2: loop back to research or finish."""
    return "researcher" if state["step"] < len(state["plan"]) else "responder"


def build_graph(checkpointer=None):
    """Build and compile the graph. Pass a checkpointer to persist state per thread_id."""
    g = StateGraph(AgentState)
    for name, fn in [("intake", intake), ("clarify", clarify), ("planner", planner),
                     ("researcher", researcher), ("evaluator", evaluator), ("responder", responder)]:
        g.add_node(name, fn)

    g.add_edge(START, "intake")
    g.add_conditional_edges("intake", route_after_intake, ["clarify", "planner", "responder"])
    g.add_edge("planner", "researcher")
    g.add_edge("researcher", "evaluator")
    g.add_conditional_edges("evaluator", route_after_evaluator, ["researcher", "responder"])
    g.add_edge("clarify", END)
    g.add_edge("responder", END)
    return g.compile(checkpointer=checkpointer)
