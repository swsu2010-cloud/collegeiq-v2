from uuid import uuid4

from langchain_core.messages import HumanMessage
from llm.provider import create_model

from database.connection import connect
from observability.callbacks import callbacks
from observability.tracer import agent_call


class AgentSession:
    """Create one instance per session. Close it when the session ends."""

    def __init__(self, build_graph, *, engine=None, model=None):
        if model is None:
            model = create_model()
        self.owns_engine = engine is None
        self.engine = engine if engine is not None else connect()
        self.thread = str(uuid4())
        self.graph = build_graph(self.engine, model)
        self.card_title = None

    def _answer(self, result):
        message = result["messages"][-1]
        self.card_title = message.response_metadata.get("card_title")
        return message.text

    @agent_call
    def ask(self, question: str) -> str:
        if not question.strip():
            raise ValueError("Please enter a question.")
        result = self.graph.invoke(
            {"messages": [HumanMessage(content=question.strip())]},
            {"configurable": {"thread_id": self.thread}, **callbacks()},
        )
        return self._answer(result)

    def reset(self):
        self.card_title = None
        self.graph.checkpointer.delete_thread(self.thread)
        self.thread = str(uuid4())

    def close(self):
        self.reset()
        if self.owns_engine:
            self.engine.dispose()
