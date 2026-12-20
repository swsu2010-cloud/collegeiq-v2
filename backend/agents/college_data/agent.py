from agents.session import AgentSession
from .graph import build_graph


class CollegeDataAgent(AgentSession):
    def __init__(self, *, engine=None, model=None):
        super().__init__(build_graph, engine=engine, model=model)
