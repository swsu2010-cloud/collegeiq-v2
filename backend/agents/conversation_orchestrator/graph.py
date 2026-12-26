import json

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.checkpoint.memory import InMemorySaver
from langchain_ollama import ChatOllama
from langgraph.graph import END, START, StateGraph
from pydantic import ValidationError

from agents.runtime import CONTEXT_TURNS, student_intent
from llm.provider import provider_name
from observability.tracer import event, node
from .prompts import SYSTEM
from .state import Conversation, Decision
from .tools.delegation import request_for
from .tools.preferences import (
    CLARIFICATIONS, Changes, PROFILE_ORDER, next_profile_field, next_profile_question, profile_pick, update,
)


def _invalid_decision(error, *, provider):
    """Use only known field names and error codes. Validation inputs can be private."""
    field = None
    error_type = "invalid_tool_call"
    if isinstance(error, ValidationError):
        issue = error.errors(include_input=False, include_context=False, include_url=False)[0]
        error_type = issue["type"]
        location = issue["loc"]
        if location[:1] == ("changes",):
            location = location[1:]
        if location and location[0] in PROFILE_ORDER:
            field = location[0]
    reason = "invalid_decision"
    if field in ("residency", "preferred_states"):
        reason = "invalid_state_code"
    elif field:
        reason = "invalid_profile_value"
    event("graph.validation_error", "Decision", field=f"changes.{field}" if field else "decision",
          error_type=error_type, reason=reason, provider=provider)
    event("graph.route", "collect", reason="invalid decision")
    question = CLARIFICATIONS.get(field, "Could you rephrase that request or preference?")
    return {"route": "collect", "question": question, "card_title": None,
            "follow_up": {"field": field, "text": question} if field else None}


def build_graph(model, delegate):
    # Ollama ignores forced tool_choice. Constrain the decision using its native JSON schema.
    local = isinstance(model, ChatOllama)
    if local:
        router = model.bind(format=Decision.model_json_schema(), reasoning=False)
        prompt = SYSTEM + """
Return one JSON object with route, question, changes, follow_up and card_title.
Use {} for no changes. When a short answer replies to the last profile question,
put the answer in changes under the corresponding field. For example, if asked
about learning preferences, "Research" means {"academic_preferences":"Research"}
in changes and route "collect". A request about a college's research programs
is a separate question for route "research"."""
    else:
        router = model.bind_tools([Decision], tool_choice="Decision", parallel_tool_calls=False)
        prompt = SYSTEM

    @node("route_turn")
    def route(state):
        if pick := profile_pick(state):
            try:
                profile = update(state.get("profile", {}), Changes.model_validate(pick))
            except ValidationError as error:
                return _invalid_decision(error, provider="python")
            pending = state.get("pending") == "recommend"
            destination = "recommend" if pending else "collect"
            source = "academic_pick" if "academic_preferences" in pick else "profile_pick"
            event("graph.route", destination, source=source, changed_fields=list(pick))
            return {"route": destination, "profile": profile, "follow_up": None, "card_title": None,
                    "question": "Find my top college choices." if pending else "Got it."}
        context = {key: state.get(key) for key in ("profile", "history", "pending", "message")}
        context["profile_order"] = PROFILE_ORDER
        if local:
            context["next_missing_field"] = next_profile_field(state.get("profile", {}))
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
        except ValueError as error:
            return _invalid_decision(error, provider=provider_name())
        event("graph.route", decision.route, changed_fields=sorted(decision.changes.model_fields_set))
        suggestion = decision.follow_up
        if suggestion and suggestion.field != next_profile_field(profile):
            suggestion = None
        return {"profile": profile, "route": decision.route, "question": decision.question,
                "follow_up": suggestion.model_dump() if suggestion else None, "card_title": decision.card_title}

    @node("prepare")
    def prepare(state):
        if state["route"] == "recommend":
            question = next_profile_question(state["profile"], state.get("follow_up"))
            if question:
                event("graph.route", "collect", reason="incomplete profile", missing=next_profile_field(state["profile"]))
                return {"pending": "recommend", "route": "collect", "question": question}
        return {"pending": None if state["route"] != "collect" else state.get("pending")}

    @node("collect")
    def respond(state):
        return {"answer": state["question"]}

    @node("specialist")
    def specialist(state):
        question = request_for(state["route"], state["question"], state["profile"])
        with student_intent(state["message"]):
            return {"answer": delegate(state["route"], question, state["profile"])}

    @node("remember")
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
    for source in ("collect", "specialist"):
        graph.add_edge(source, "remember")
    graph.add_edge("remember", END)
    return graph.compile(checkpointer=InMemorySaver())
