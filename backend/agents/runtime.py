"""LangChain agent with in-memory LangGraph checkpoints and bounded calls."""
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


MODEL_CALLS_PER_QUESTION = 3
TOOL_CALLS_PER_QUESTION = 3
MODEL_CALLS_PER_THREAD = 20
TOOL_CALLS_PER_THREAD = 20
CONTEXT_TURNS = 4


@wrap_model_call
def recent_context(request, handler):
    """Trim only the model input so checkpoint counters survive across turns."""
    starts = [i for i, msg in enumerate(request.messages) if isinstance(msg, HumanMessage)]
    start = starts[-CONTEXT_TURNS] if len(starts) >= CONTEXT_TURNS else 0
    settings = dict(request.model_settings)
    if not isinstance(request.model, ChatOllama):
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


def create_bounded_agent(model, tools, prompt):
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
            safe_lookup,
        ],
        checkpointer=InMemorySaver(),
    )
