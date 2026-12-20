import json
from copy import deepcopy
from uuid import uuid4

from agents.runtime import CONTEXT_TURNS, MODEL_CALLS_PER_THREAD
from database.connection import connect
from llm.provider import create_model
from .graph import build_graph
from .tools.preferences import Changes
from .tools.delegation import SPECIALISTS


class ConversationOrchestrator:
    """One instance per student session. Specialists share the reader and chat model."""

    def __init__(self, *, engine=None, model=None, turn_limit=MODEL_CALLS_PER_THREAD):
        if turn_limit < 1:
            raise ValueError("Set a positive turn limit.")
        self.model = model if model is not None else create_model()
        self.specialists = {}
        self.graph = build_graph(self.model, self._delegate)
        self.owns_engine = engine is None
        self.engine = connect() if engine is None else engine
        self.config = {"configurable": {"thread_id": str(uuid4())}}
        self.turn_limit = turn_limit
        self.remaining = turn_limit

    def _delegate(self, route, question, profile):
        if route not in self.specialists:
            self.specialists[route] = SPECIALISTS[route](engine=self.engine, model=self.model)
        if route == "recommend":
            return self.specialists[route].ask_with_profile(question, profile)
        return self.specialists[route].ask(question)

    @property
    def profile(self):
        return deepcopy(self.graph.get_state(self.config).values.get("profile", {}))

    @property
    def follow_up(self):
        return self.graph.get_state(self.config).values.get("follow_up")

    def latest_tool_result(self, route, name):
        """Read structured card data only from the current specialist turn."""
        if self.graph.get_state(self.config).values.get("route") != route:
            return None
        agent = self.specialists[route]
        config = {"configurable": {"thread_id": agent.thread}}
        for message in reversed(agent.graph.get_state(config).values["messages"]):
            if message.type == "human":
                break
            if message.type == "tool" and message.name == name and message.status == "success":
                try:
                    return json.loads(message.text)
                except ValueError:
                    return None
        return None

    def set_profile(self, profile, *, turns=()):
        """Replace the current preferences without routing a chat turn."""
        clean = Changes.model_validate(profile).model_dump(exclude_none=True, exclude_unset=True)
        changes = {"profile": clean}
        if turns:
            history = self.graph.get_state(self.config).values.get("history", [])
            changes["history"] = (history + list(turns))[-CONTEXT_TURNS:]
        self.graph.update_state(self.config, changes, as_node="remember")

    def ask(self, message, *, history=None):
        if not message.strip():
            raise ValueError("Please enter a question.")
        if not self.remaining:
            return "Conversation limit reached. Reset to begin a new session."
        self.remaining -= 1
        inputs = {"message": message.strip()}
        if history is not None:
            inputs["history"] = history[-CONTEXT_TURNS:]
        return self.graph.invoke(inputs, self.config)["answer"]

    def reset(self):
        for agent in self.specialists.values():
            agent.close()
        self.specialists.clear()
        self.graph.checkpointer.delete_thread(self.config["configurable"]["thread_id"])
        self.remaining = self.turn_limit

    def close(self):
        self.reset()
        if self.owns_engine:
            self.engine.dispose()
