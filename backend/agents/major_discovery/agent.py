from functools import partial

from agents.card_response import direct_title
from agents.session import AgentSession
from .graph import build_graph
from .prompts import TITLE_GUIDE


class MajorDiscoveryAgent(AgentSession):
    @staticmethod
    def matches_title(labels, *, model=None):
        return direct_title("majors", labels, TITLE_GUIDE, model=model)

    def __init__(self, *, engine=None, model=None, embedding_client=None):
        super().__init__(partial(build_graph, client=embedding_client), engine=engine, model=model)
