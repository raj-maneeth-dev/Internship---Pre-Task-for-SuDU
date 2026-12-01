# LangGraph overview
Source: LangGraph documentation (https://langchain-ai.github.io/langgraph/)

LangGraph is a library for building stateful, multi-step agent applications as graphs. Each node is a function that reads the shared state and returns a partial update, and edges decide which node runs next.

Conditional edges let an agent branch at runtime, for example looping back to a research node when the evidence is thin or moving on to a responder when it is sufficient.

State is described by a typed schema, and reducers such as add_messages define how updates to a field are merged. Checkpointers save the state after every step, which gives short-term memory per thread and allows a conversation to be resumed later.

Compared with a single prompt-and-tool loop, an explicit graph makes the control flow inspectable, testable and easier to debug.
