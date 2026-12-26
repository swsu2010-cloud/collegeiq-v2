"""LangChain lifecycle callbacks. Only project observable message content."""
from functools import wraps
import json
from uuid import uuid4

from langchain_core.callbacks import BaseCallbackHandler

from llm.diagnostics import provider_label
from llm.provider import ollama_model, provider_name
from .tracer import current


def _calls(message):
    return [{"name": c["name"], "args": c["args"]} for c in getattr(message, "tool_calls", [])]


def _message(message, *, routing=False):
    role = message.type
    if role == "tool" and message.status == "error":
        return {"role": role, "name": message.name, "status": "error"}
    key = {"human": "student", "system": "system", "tool": "result"}.get(role, "answer")
    content = {"role": role, key: message.text}
    if role == "human" and routing:
        # The orchestrator constructs this envelope itself. Redact each nested field.
        try:
            content[key] = json.loads(message.text)
        except ValueError:
            content[key] = "[redacted]"
    elif role == "human":
        # The recommendation agent receives the profile appended to the question.
        text, marker, data = message.text.rpartition("\nUse this current profile, replacing any previous one: ")
        if marker:
            content[key] = text
            try:
                content["profile"] = json.loads(data)
            except ValueError:
                content["profile"] = "[redacted]"
    if calls := _calls(message):
        content["tool_calls"] = calls
    if role == "tool":
        content["name"] = message.name
    return content


def _start_model(trace, ident, messages, params, simulated=False):
    provider = "simulated" if simulated else provider_name()
    tools = params.get("tools") or []
    names = [t.get("function", t).get("name") if isinstance(t, dict) else t for t in tools]
    if isinstance(params.get("format"), dict):
        names.append("Decision")
    phase = "routing" if "Decision" in names else (
        "after_tool" if messages and messages[-1].type == "tool" else "specialist")
    model = params.get("model") or params.get("model_name")
    if not model and provider == "ollama":
        model = ollama_model()
    details = dict(provider=provider, model=model,
                   tools=names, roles=[m.type for m in messages])
    if provider == "ollama":
        details["think_mode"] = params.get("reasoning")
    if provider == "openrouter":
        extra = params.get("extra_body") or {}
        reasoning = extra.get("reasoning") or {}
        if "effort" in reasoning:
            details["reasoning_effort"] = reasoning["effort"]
        else:
            details["think_mode"] = reasoning.get("enabled")
        # LangChain keeps per-call overrides alongside the model's default limit.
        details["token_limit"] = params.get("max_tokens") or params.get("max_completion_tokens")
    if phase == "after_tool":
        for message in reversed(messages):
            if message.type != "tool":
                break
            if message.name == "search_college_programs" and message.status == "success":
                trace.emit("rag.augmentation", message.name, provider=provider, model=model,
                           has_passages=message.text.strip() not in ("", "[]"))
    if {"llm", "prompts"} <= trace.enabled and trace.level != "SUMMARY":
        # Keep the latest question and tool result in long conversations.
        shown = messages if trace.full or len(messages) <= 10 else [messages[0], *messages[-9:]]
        details["omitted_messages"] = len(messages) - len(shown)
        details["messages"] = [_message(m, routing=phase == "routing") for m in shown]
        if trace.full:
            details["definitions"] = tools
            details["format"] = params.get("format")
    trace.start(ident, "simulated" if simulated else "llm", phase, **details)


def _end_model(trace, ident, reply, extra=None, simulated=False):
    meta = reply.response_metadata or {}
    usage = reply.usage_metadata or {}
    raw = (extra or {}).get("token_usage") or meta.get("token_usage") or {}
    stats = dict(input_tokens=usage.get("input_tokens", raw.get("prompt_tokens")),
                 output_tokens=usage.get("output_tokens", raw.get("completion_tokens")),
                 cost_usd=raw.get("cost", meta.get("cost")))
    if not simulated:
        with trace.lock:
            trace.metrics.add(**stats)
    if meta.get("done_reason"):
        stats["done_reason"] = meta["done_reason"]
    details = stats if "metrics" in trace.enabled else {}
    upstream = provider_label((extra or {}).get("upstream_provider") or meta.get("upstream_provider"))
    if upstream:
        details["upstream_provider"] = upstream
    trace.finish(ident, actual_model=meta.get("model_name") or meta.get("model"),
                 response=_message(reply), **details)


class TraceCallbacks(BaseCallbackHandler):
    """Correlate callbacks by LangChain run ID even when tools execute concurrently."""
    run_inline = True

    def on_chat_model_start(self, serialized, messages, *, run_id, **kwargs):
        if trace := current():
            _start_model(trace, run_id, messages[0], kwargs.get("invocation_params") or {})

    def on_llm_end(self, response, *, run_id, **kwargs):
        if trace := current():
            _end_model(trace, run_id, response.generations[0][0].message, response.llm_output)

    def on_tool_start(self, serialized, input_str, *, run_id, inputs=None, **kwargs):
        if trace := current():
            trace.start(run_id, "tools", serialized["name"], arguments=inputs)

    def on_tool_end(self, output, *, run_id, **kwargs):
        if trace := current():
            if getattr(output, "status", None) == "error":
                trace.finish(run_id, status="error")
            else:
                trace.finish(run_id, result=getattr(output, "text", output))

    def on_tool_error(self, error, *, run_id, **kwargs):
        if trace := current():
            trace.finish(run_id, error=error)

    on_llm_error = on_tool_error


_HANDLER = TraceCallbacks()


def callbacks():
    return {"callbacks": [_HANDLER]} if current() else {}


def simulated_call(fn):
    """The deterministic simulator has no native model callbacks."""
    @wraps(fn)
    def invoke(self, messages, *args, **kwargs):
        trace = current()
        if not trace:
            return fn(self, messages, *args, **kwargs)
        ident = uuid4()
        _start_model(trace, ident, messages, {"model": "rules", "tools": sorted(self.names)}, True)
        try:
            result = fn(self, messages, *args, **kwargs)
        except Exception as exc:
            trace.finish(ident, error=exc)
            raise
        _end_model(trace, ident, result, simulated=True)
        return result
    return invoke
