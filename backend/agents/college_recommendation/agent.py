from functools import partial

from langchain_core.messages import HumanMessage
from agents.session import AgentSession
from .graph import build_graph


class CollegeRecommendationAgent(AgentSession):
    def __init__(self, *, engine=None, model=None, embedding_client=None):
        super().__init__(partial(build_graph, client=embedding_client), engine=engine, model=model)

    def ask_with_profile(self, question, profile):
        """Pin the validated profile for this turn even if a tool call repeats old values."""
        result = self.graph.invoke(
            {"messages": [HumanMessage(content=question)]},
            {"configurable": {"thread_id": self.thread, "student_preferences": profile}},
        )
        return result["messages"][-1].text
