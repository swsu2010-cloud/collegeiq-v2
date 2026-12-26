"""LangChain agent with in-memory LangGraph checkpoints and bounded calls."""
from contextlib import contextmanager
from contextvars import ContextVar
import json
import re

from langchain.agents import create_agent
from langchain.agents.middleware import (
    ModelCallLimitMiddleware,
    ToolCallLimitMiddleware,
    wrap_model_call,
    wrap_tool_call,
)
from langchain_core.messages import HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langchain_ollama import ChatOllama

from agents.card_response import final_prompt, reply_format, unpack_reply
from llm.provider import is_openrouter, ollama_options, openrouter_options
from observability.tracer import event


MODEL_CALLS_PER_QUESTION = 3
TOOL_CALLS_PER_QUESTION = 3
MODEL_CALLS_PER_THREAD = 20
TOOL_CALLS_PER_THREAD = 20
CONTEXT_TURNS = 4

_ANALYSIS_REQUEST = re.compile(
    r"\b(why|explain|compare|comparison|contrast|differences?|differ|versus|vs|"
    r"trade[ -]?offs?|pros and cons|better|weigh|justify|should I choose|how did you rank)\b",
    re.IGNORECASE,
)
_analysis_requested = ContextVar("analysis_requested", default=None)


@contextmanager
def student_intent(message):
    """Keep the original intent across router rewrites without passing profile data."""
    token = _analysis_requested.set(bool(_ANALYSIS_REQUEST.search(message)))
    try:
        yield
    finally:
        _analysis_requested.reset(token)


def _needs_thinking(turn, *, research_synthesis=False):
    """Require current evidence and either a research synthesis or an analytical question."""
    if not turn or not isinstance(turn[-1], ToolMessage):
        return False
    result = turn[-1]
    if result.status != "success" or result.name not in {"search_college_programs", "recommend_colleges"}:
        return False
    if not (research_synthesis and result.name == "search_college_programs"):
        requested = _analysis_requested.get()
        if requested is None:  # Standalone specialist, without a router.
            requested = bool(_ANALYSIS_REQUEST.search(turn[0].text.partition("\nUse this current profile,")[0]))
        if not requested:
            return False
    # A single research turn can search several disciplines. An empty final
    # lookup must not hide evidence from the rest of the same batch.
    for message in reversed(turn):
        if not isinstance(message, ToolMessage) or message.name != result.name:
            break
        if message.status != "success":
            continue
        try:
            payload = json.loads(message.text)
        except ValueError:
            event("service.fallback", "thinking check", tool=message.name, reason="invalid_json")
            continue
        if result.name == "recommend_colleges":
            return isinstance(payload, dict) and bool(payload.get("recommendations"))
        if isinstance(payload, list) and payload:
            return True
    return False


@wrap_model_call
def recent_context(request, handler):
    """Trim only the model input so checkpoint counters survive across turns."""
    starts = [i for i, msg in enumerate(request.messages) if isinstance(msg, HumanMessage)]
    start = starts[-CONTEXT_TURNS] if len(starts) >= CONTEXT_TURNS else 0
    settings = dict(request.model_settings)
    if isinstance(request.model, ChatOllama):
        thinking = _needs_thinking(request.messages[starts[-1]:]) if starts else False
        settings.update(reasoning=thinking, options=ollama_options(thinking))
        if thinking:
            # The evidence is in hand. This call should only write the answer.
            request = request.override(tools=[])
    else:
        settings["parallel_tool_calls"] = False
    return handler(request.override(messages=request.messages[start:], model_settings=settings))


@wrap_tool_call
def safe_lookup(request, handler):
    try:
        return handler(request)
    except Exception as error:
        # Only our explicit filter errors are safe to return to the model.
        message = str(error) if type(error) is ValueError else "Lookup failed. Check filters or try later."
        return ToolMessage(content=message, tool_call_id=request.tool_call["id"], status="error")


def _card_response(title_guide):
    @wrap_model_call
    def format_result(request, handler):
        # Tool selection and recovery use the selected model's routine settings.
        last = request.messages[-1]
        if not isinstance(last, ToolMessage) or last.status != "success":
            return handler(request)
        start = max((i for i, m in enumerate(request.messages) if isinstance(m, HumanMessage)), default=0)
        thinking = _needs_thinking(request.messages[start:], research_synthesis=True)
        name = request.model.model_name
        settings = openrouter_options(name, thinking=thinking, tokens=4096 if thinking else 2048)
        settings["response_format"] = reply_format(name)
        response = handler(request.override(
            system_message=final_prompt(request.system_message.text, title_guide),
            tools=[], model_settings=settings,
        ))
        return unpack_reply(response)

    return format_result


def create_bounded_agent(model, tools, prompt, *, title_guide):
    return create_agent(
        model=model,
        tools=tools,
        system_prompt=prompt,
        middleware=[
            ModelCallLimitMiddleware(
                run_limit=MODEL_CALLS_PER_QUESTION, thread_limit=MODEL_CALLS_PER_THREAD,
                exit_behavior="end",
            ),
            ToolCallLimitMiddleware(
                run_limit=TOOL_CALLS_PER_QUESTION, thread_limit=TOOL_CALLS_PER_THREAD,
                exit_behavior="end",
            ),
            recent_context,
            *([_card_response(title_guide)] if is_openrouter(model) else []),
            safe_lookup,
        ],
        checkpointer=InMemorySaver(),
    )
