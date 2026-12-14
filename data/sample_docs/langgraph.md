# LangGraph

LangGraph is a library for building stateful, multi-step applications (agents) with large language models, built on top of LangChain. Instead of a simple chain, LangGraph models an application as a graph of nodes connected by edges.

The core abstraction is a StateGraph: nodes are Python functions that receive the current state and return a state update, and edges define which node runs next. State is a TypedDict (or Pydantic model) shared across nodes. Conditional edges let the application branch at runtime based on the current state — for example, sending a query back for rewriting when retrieved documents are irrelevant.

LangGraph supports short-term memory through the channel state, and long-term memory through checkpointers and stores. Applications can be persisted with a checkpointer so a run can resume after a failure, and human-in-the-loop interrupts can pause execution for human review.

LangGraph is commonly used to implement corrective RAG and self-RAG patterns: a retrieval node, a grading node that checks document relevance, a query-rewriting node, and a generation node, wired together with conditional edges so the agent can loop until it finds good evidence.
