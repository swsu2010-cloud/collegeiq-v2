from functools import partial

from agents.session import AgentSession
from .graph import build_graph


class MajorDiscoveryAgent(AgentSession):
    def __init__(self, *, engine=None, model=None, embedding_client=None):
        super().__init__(partial(build_graph, client=embedding_client), engine=engine, model=model)
