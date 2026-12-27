"""One trace per submitted action, shared by nested LangGraph and tool calls."""
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from functools import wraps
from threading import RLock
from time import perf_counter
from uuid import uuid4

from database.connection import setting
from llm.diagnostics import error_details
from . import formatter
from .metrics import Metrics

_current = ContextVar("collegeiq_trace", default=None)
_depth = ContextVar("collegeiq_depth", default=0)
_agent = ContextVar("collegeiq_agent", default=None)


def _flag(name, default="true"):
    return setting("DEBUG_" + name, default).lower() in {"1", "true", "yes", "on"}


class Trace:
    def __init__(self, session, level):
        self.request_id = uuid4().hex[:12]
        self.session = session
        self.step = 0
        self.level = level
        self.full = level == "FULL"
        self.persist = _flag("LOG_TO_FILE", "false")
        self.enabled = {key for key in ("agents", "graph", "tools", "llm", "prompts",
                                        "embeddings", "database", "rag", "scoring", "metrics")
                        if _flag(key.upper())}
        preview = setting("DEBUG_VECTOR_PREVIEW", "5")
        self.preview = min(20, int(preview)) if preview.isdecimal() and len(preview) < 4 else 5
        self.metrics = Metrics()
        self.lock = RLock()
        self.pending = {}

    def emit(self, event, name, **details):
        category = event.split(".")[0]
        if category == "simulated":
            category = "llm"
        if category not in self.enabled and category not in {"request", "frontend", "service"}:
            return
        if self.level == "SUMMARY" and event == "graph.validation_error":
            details = {k: details[k] for k in ("field", "error_type", "reason", "provider") if k in details}
        elif self.level == "SUMMARY" and category != "request" and not formatter.is_error(event):
            if event not in {"agents.start", "tools.start", "graph.route", "database.start",
                             "llm.start", "simulated.start", "embeddings.start", "rag.retrieval",
                             "rag.augmentation", "rag.matches", "scoring.ranking"}:
                return
            details = {}
        try:
            with self.lock:
                if _agent.get() and category in {"llm", "tools", "database", "embeddings", "rag"}:
                    details = {"agent": _agent.get(), **details}
                self.step += 1
                formatter.write(dict(
                    timestamp=datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                    request_id=self.request_id, session_id=self.session, step=self.step,
                    depth=_depth.get(), event=event, name=name, details=details,
                ), self.persist)
        except Exception:
            # Diagnostics must never change the response or leak an exception payload.
            pass

    def start(self, ident, category, name, **details):
        with self.lock:
            self.metrics.counts[category] += 1
            number = self.metrics.counts[category]
            model_info = {k: details[k] for k in ("provider", "model") if category == "llm" and k in details}
            self.pending[ident] = (category, name, number, perf_counter(), model_info)
            self.emit(category + ".start", name, call=number, **details)

    def finish(self, ident, error=None, **details):
        with self.lock:
            entry = self.pending.pop(ident, None)
            if not entry:
                return
            category, name, number, start, model_info = entry
            if error is not None:
                self.metrics.counts["errors"] += 1
                details["error_type"] = type(error).__name__
                status = getattr(error, "status_code", None)
                if isinstance(status, int):
                    details["http_status"] = status
                if model_info.get("provider") == "openrouter":
                    details.update(model_info)
                    details.update(error_details(error))
            self.emit(category + (".error" if error is not None else ".end"), name, call=number,
                      duration_ms=round((perf_counter() - start) * 1000, 2), **details)


def current():
    return _current.get()


def event(kind, name, **details):
    if trace := current():
        if kind == "service.cache" and details.get("hit"):
            with trace.lock:
                trace.metrics.counts["cache_hits"] += 1
        if formatter.is_error(kind):
            with trace.lock:
                trace.metrics.counts["errors"] += 1
        trace.emit(kind, name, **details)


@contextmanager
def request(action, *, session=None, turn=None):
    """Only the outermost entry point owns the request and its summary."""
    if current() or not _flag("ENABLED", "false"):
        yield
        return
    level = setting("DEBUG_LEVEL", "DETAILED").upper()
    if level not in {"SUMMARY", "DETAILED", "FULL"}:
        yield
        return
    trace = Trace(session or uuid4().hex[:12], level)
    token = _current.set(trace)
    start = perf_counter()
    trace.emit("request.start", action, session=trace.session, turn=turn)
    status = "success"
    try:
        yield
    except BaseException as exc:
        status = "failed"
        trace.emit("request.error", action, error_type=type(exc).__name__)
        raise
    finally:
        _current.reset(token)
        if status == "success" and trace.metrics.counts["errors"]:
            status = "recovered"
        totals = trace.metrics.summary() if "metrics" in trace.enabled else {}
        trace.emit("request.summary", action, status=status,
                   duration_ms=round((perf_counter() - start) * 1000, 2), **totals)


@contextmanager
def span(category, name, **details):
    output = {}
    trace = current()
    if not trace:
        yield output
        return
    ident = uuid4()
    trace.start(ident, category, name, **details)
    token = _depth.set(_depth.get() + 1)
    try:
        yield output
    except BaseException as exc:
        trace.finish(ident, error=exc)
        raise
    finally:
        _depth.reset(token)
    trace.finish(ident, **output)


def agent_call(method):
    @wraps(method)
    def invoke(self, *args, **kwargs):
        name = type(self).__name__
        session = getattr(self, "thread", None) or self.config["configurable"]["thread_id"]
        with request(name, session=session[:12]):
            if not current():
                return method(self, *args, **kwargs)
            token = _agent.set(name)
            try:
                with span("agents", name, module=type(self).__module__, method=method.__name__) as output:
                    answer = method(self, *args, **kwargs)
                    output["answer"] = answer
                    return answer
            finally:
                _agent.reset(token)
    return invoke


def node(name):
    def decorate(fn):
        @wraps(fn)
        def run(state):
            with span("graph", name, route=state.get("route")) as output:
                changes = fn(state)
                output.update({k: changes[k] for k in ("route", "pending", "turns") if k in changes})
                return changes
        return run
    return decorate
