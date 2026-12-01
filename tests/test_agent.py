"""Run with:  pytest -q   (no API keys or network needed)."""
import pytest
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import MemorySaver

from research_agent import tools
from research_agent.cli import ask, make_checkpointer
from research_agent.graph import build_graph


@pytest.fixture(autouse=True)
def _reset_failure_flag():
    tools.SIMULATE_SEARCH_FAILURE = False
    yield
    tools.SIMULATE_SEARCH_FAILURE = False


def run(graph, text, thread="t"):
    """Invoke one turn and return the final state values."""
    cfg = {"configurable": {"thread_id": thread}}
    return graph.invoke({"messages": [HumanMessage(text)]}, cfg)


def test_new_topic_uses_two_tools_and_cites_sources():
    out = run(build_graph(MemorySaver()), "Research solar energy")
    used = {f["tool"] for f in out["findings"]}
    assert used == {"web_search", "retrieve_documents"}          # >= 2 tools actually called
    answer = out["messages"][-1].content
    assert "Sources:" in answer and "[1]" in answer and "http" in answer


def test_followup_is_answered_from_memory_without_new_tool_calls():
    g = build_graph(MemorySaver())
    run(g, "Research solar energy")
    out = run(g, "What are its main challenges?")
    assert out["intent"] == "followup_memory"
    assert not any("researcher:" in line for line in out["trace"])  # researcher never ran
    assert "intermittency" in out["messages"][-1].content


def test_compare_researches_only_the_new_subject():
    g = build_graph(MemorySaver())
    run(g, "Research solar energy")
    out = run(g, "Compare it with electric vehicles")
    assert out["subjects"] == ["solar energy", "electric vehicles"]
    assert {f["subject"] for f in out["findings"]} == {"electric vehicles"}
    assert set(out["memory"]) == {"solar energy", "electric vehicles"}


def test_threads_are_isolated():
    g = build_graph(MemorySaver())
    run(g, "Research solar energy", thread="a")
    out = run(g, "What are its main challenges?", thread="b")      # thread b has no history
    assert out["intent"] == "new_research"


def test_search_failure_degrades_gracefully():
    tools.SIMULATE_SEARCH_FAILURE = True
    out = run(build_graph(MemorySaver()), "Research retrieval-augmented generation")
    answer = out["messages"][-1].content
    assert "web_search failed" in answer                            # user is told
    assert "Sources:" in answer                                     # but still gets an answer
    assert out["failed_tools"] == ["web_search"]                    # circuit breaker engaged


def test_empty_input_asks_for_clarification():
    out = run(build_graph(MemorySaver()), "???")
    assert out["intent"] == "clarify"
    assert "topic" in out["messages"][-1].content


def test_unknown_tool_raises_toolerror():
    with pytest.raises(tools.ToolError):
        tools.execute_tool_call("nope", {})


def test_state_survives_restart_with_sqlite(tmp_path):
    db = str(tmp_path / "state.sqlite")
    ask(build_graph(make_checkpointer(db)), "t", "Research solar energy", verbose=False)
    fresh = build_graph(make_checkpointer(db))                      # new graph object = "restart"
    out = run(fresh, "What are its main challenges?", thread="t")
    assert out["intent"] == "followup_memory"
