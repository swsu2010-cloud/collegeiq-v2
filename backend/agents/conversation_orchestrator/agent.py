import json
from copy import deepcopy
from uuid import uuid4

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI

from agents.runtime import CONTEXT_TURNS, MODEL_CALLS_PER_THREAD
from database.connection import connect
from llm.provider import create_model
from observability.callbacks import callbacks
from observability.tracer import agent_call, event
from .graph import build_graph
from .prompts import DIRECT_TITLE
from .state import clean_card_title
from .tools.preferences import Changes
from .tools.delegation import SPECIALISTS


def direct_card_title(kind, labels, *, model=None):
    """Title a direct search or ranking without routing it or sending the student profile."""
    try:
        model = model if model is not None else create_model()
        messages = [SystemMessage(content=DIRECT_TITLE),
                    HumanMessage(content=json.dumps({"kind": kind, "labels": labels}))]
        options = {"max_tokens": 80, "timeout": 12} if isinstance(model, ChatOpenAI) else {}
        if isinstance(model, ChatOllama):
            options["reasoning"] = False
        reply = model.invoke(messages, config=callbacks(), **options)
        return clean_card_title(reply.text)
    except Exception as error:
        # A failed optional heading must never prevent the actual results from appearing.
        event("service.fallback", "card title", reason=type(error).__name__)
        return None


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
        event("agents.delegate", route, reused=route in self.specialists)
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

    @property
    def clarification(self):
        return self.graph.get_state(self.config).values.get("clarification")

    @property
    def card_title(self):
        return self.graph.get_state(self.config).values.get("card_title")

    def turn_results(self):
        """Return the active route and successful tool payloads from this turn only."""
        route = self.graph.get_state(self.config).values.get("route")
        if route not in self.specialists:
            return route, []
        agent = self.specialists[route]
        config = {"configurable": {"thread_id": agent.thread}}
        results = []
        for message in reversed(agent.graph.get_state(config).values["messages"]):
            if message.type == "human":
                break
            if message.type == "tool":
                if message.status != "success":
                    if not results:
                        return route, []
                    continue
                try:
                    results.append((message.name, json.loads(message.text)))
                except ValueError as exc:
                    event("service.error", "tool result decoding", route=route, tool=message.name,
                          error_type=type(exc).__name__)
                    continue
        return route, results[::-1]

    def set_profile(self, profile, *, turns=()):
        """Replace the current preferences without routing a chat turn."""
        clean = Changes.model_validate(profile).model_dump(exclude_none=True, exclude_unset=True)
        changes = {"profile": clean}
        if turns:
            history = self.graph.get_state(self.config).values.get("history", [])
            changes["history"] = (history + list(turns))[-CONTEXT_TURNS:]
        self.graph.update_state(self.config, changes, as_node="remember")

    @agent_call
    def ask(self, message, *, history=None):
        if not message.strip():
            raise ValueError("Please enter a question.")
        if not self.remaining:
            return "Conversation limit reached. Reset to begin a new session."
        self.remaining -= 1
        inputs = {"message": message.strip()}
        if history is not None:
            inputs["history"] = history[-CONTEXT_TURNS:]
        return self.graph.invoke(inputs, {**self.config, **callbacks()})["answer"]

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
