from agents.runtime import create_bounded_agent
from .prompts import SYSTEM, TITLE_GUIDE
from .tools import build_tools


def build_graph(engine, model, *, client=None):
    return create_bounded_agent(model, build_tools(engine, client=client), SYSTEM, title_guide=TITLE_GUIDE)
