from functools import partial

from langchain_core.messages import HumanMessage
from agents.card_response import direct_title
from agents.session import AgentSession
from observability.callbacks import callbacks
from observability.tracer import agent_call
from .graph import build_graph
from .prompts import TITLE_GUIDE


class CollegeRecommendationAgent(AgentSession):
    @staticmethod
    def shortlist_title(labels, *, model=None):
        return direct_title("ranking", labels, TITLE_GUIDE, model=model)

    def __init__(self, *, engine=None, model=None, embedding_client=None):
        super().__init__(partial(build_graph, client=embedding_client), engine=engine, model=model)

    @agent_call
    def ask_with_profile(self, question, profile):
        """Pin the validated profile for this turn even if a tool call repeats old values."""
        result = self.graph.invoke(
            {"messages": [HumanMessage(content=question)]},
            {"configurable": {"thread_id": self.thread, "student_preferences": profile}, **callbacks()},
        )
        return self._answer(result)
