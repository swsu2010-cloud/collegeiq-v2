import json

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.checkpoint.memory import InMemorySaver
from langchain_ollama import ChatOllama
from langgraph.graph import END, START, StateGraph
from pydantic import ValidationError

from agents.runtime import CONTEXT_TURNS
from .prompts import SYSTEM
from .state import Conversation, Decision
from .tools.delegation import request_for
from .tools.preferences import PROFILE_ORDER, next_profile_field, next_profile_question, update


def build_graph(model, delegate):
    # Ollama ignores forced tool_choice. Constrain the decision using its native JSON schema.
    local = isinstance(model, ChatOllama)
    if local:
        router = model.bind(format=Decision.model_json_schema())
        prompt = SYSTEM + "\nReturn one JSON object with route, question, changes and follow_up. Use {} for no changes."
    else:
        router = model.bind_tools([Decision], tool_choice="Decision", parallel_tool_calls=False)
        prompt = SYSTEM

    def route(state):
        context = {key: state.get(key) for key in ("profile", "history", "pending", "message")}
        context["profile_order"] = PROFILE_ORDER
        reply = router.invoke([SystemMessage(content=prompt), HumanMessage(content=json.dumps(context))])
        try:
            if local:
                decision = Decision.model_validate_json(reply.text)
            else:
                calls = reply.tool_calls
                if len(calls) != 1 or calls[0]["name"] != "Decision":
                    raise ValueError("Expected one routing decision.")
                decision = Decision.model_validate(calls[0]["args"])
            profile = update(state.get("profile", {}), decision.changes)
        except (ValidationError, ValueError):
            return {"route": "collect", "follow_up": None, "question": "Could you rephrase that request or preference?"}
        suggestion = decision.follow_up
        if suggestion and suggestion.field != next_profile_field(profile):
            suggestion = None
        return {"profile": profile, "route": decision.route, "question": decision.question,
                "follow_up": suggestion.model_dump() if suggestion else None}

    def prepare(state):
        if state["route"] == "recommend":
            question = next_profile_question(state["profile"], state.get("follow_up"))
            if question:
                return {"pending": "recommend", "route": "collect", "question": question}
        return {"pending": None if state["route"] != "collect" else state.get("pending")}

    def respond(state):
        return {"answer": state["question"]}

    def specialist(state):
        question = request_for(state["route"], state["question"], state["profile"])
        return {"answer": delegate(state["route"], question, state["profile"])}

    def remember(state):
        history = state.get("history", []) + [(state["message"], state["answer"])]
        return {"history": history[-CONTEXT_TURNS:], "turns": state.get("turns", 0) + 1}

    graph = StateGraph(Conversation)
    graph.add_node("route_turn", route)
    graph.add_node("prepare", prepare)
    graph.add_node("collect", respond)
    graph.add_node("specialist", specialist)
    graph.add_node("remember", remember)
    graph.add_edge(START, "route_turn")
    graph.add_edge("route_turn", "prepare")
    graph.add_conditional_edges("prepare", lambda s: "collect" if s["route"] == "collect" else "specialist",
                                ["collect", "specialist"])
    for node in ("collect", "specialist"):
        graph.add_edge(node, "remember")
    graph.add_edge("remember", END)
    return graph.compile(checkpointer=InMemorySaver())
