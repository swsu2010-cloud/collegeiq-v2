from uuid import uuid4

from langchain_core.messages import HumanMessage
from llm.provider import create_model

from database.connection import connect


class AgentSession:
    """Create one instance per session. Close it when the session ends."""

    def __init__(self, build_graph, *, engine=None, model=None):
        if model is None:
            model = create_model()
        self.owns_engine = engine is None
        self.engine = engine if engine is not None else connect()
        self.thread = str(uuid4())
        self.graph = build_graph(self.engine, model)

    def ask(self, question: str) -> str:
        if not question.strip():
            raise ValueError("Please enter a question.")
        result = self.graph.invoke(
            {"messages": [HumanMessage(content=question.strip())]},
            {"configurable": {"thread_id": self.thread}},
        )
        return result["messages"][-1].text

    def reset(self):
        self.graph.checkpointer.delete_thread(self.thread)
        self.thread = str(uuid4())

    def close(self):
        self.reset()
        if self.owns_engine:
            self.engine.dispose()
