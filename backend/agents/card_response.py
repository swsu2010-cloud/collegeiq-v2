"""Shared formatting for specialist answers and optional card headings."""
import json
from dataclasses import replace

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, ConfigDict, ValidationError, field_validator

from agents.conversation_orchestrator.prompts import DIRECT_TITLE, TITLE_STYLE
from agents.conversation_orchestrator.state import clean_card_title
from llm.capabilities import MODELS
from llm.provider import create_model, is_openrouter, openrouter_options
from observability.callbacks import callbacks
from observability.tracer import event


class SpecialistReply(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    answer: str
    card_title: str | None

    @field_validator("card_title", mode="before")
    @classmethod
    def optional_heading(cls, value):
        return clean_card_title(value, source="specialist")


def reply_format(model_name):
    if not MODELS[model_name].strict_schema:
        return {"type": "json_object"}
    return {
        "type": "json_schema",
        "json_schema": {"name": "specialist_reply", "strict": True,
                        "schema": SpecialistReply.model_json_schema()},
    }


def final_prompt(prompt, title_guide):
    return SystemMessage(content=f"""{prompt}
Return exactly one JSON object with two fields and no surrounding Markdown.
"answer" is a string containing the full student-facing reply and any required citations.
"card_title" is a string grounded in the current tool results, or null if there is
no evidence or there are no results. Apply these instructions only to card_title.
{TITLE_STYLE}
{title_guide}""")


def unpack_reply(response):
    """Store plain assistant text in history and keep the heading on this message only."""
    message = response.result[-1]
    if message.tool_calls:
        return response
    try:
        reply = SpecialistReply.model_validate_json(message.text)
        answer, title = reply.answer, reply.card_title
    except ValidationError:
        # An optional heading must never cost a retry or expose a broken JSON envelope.
        event("service.fallback", "specialist reply")
        answer, title = message.text.strip(), None
        if answer.startswith(("{", "[", "```")):
            try:
                data = json.loads(answer)
            except ValueError:
                data = None
            answer = data.get("answer") if isinstance(data, dict) else None
    if not isinstance(answer, str) or not answer.strip():
        answer = "I couldn’t prepare a summary for this search."
    metadata = {**message.response_metadata, "card_title": title}
    plain = message.model_copy(update={"content": answer, "response_metadata": metadata})
    return replace(response, result=[*response.result[:-1], plain])


def direct_title(kind, labels, guide, *, model=None):
    """Button actions have no specialist turn. Send public labels only, once per cache key."""
    try:
        model = model if model is not None else create_model()
        messages = [SystemMessage(content=f"{DIRECT_TITLE}\n{guide}"),
                    HumanMessage(content=json.dumps({"kind": kind, "labels": labels}))]
        options = {}
        if is_openrouter(model):
            tokens = MODELS[model.model_name].title_tokens
            options = {**openrouter_options(model.model_name, tokens=tokens), "timeout": 12}
        elif isinstance(model, ChatOpenAI):
            options = {"max_tokens": 80, "timeout": 12}
        elif isinstance(model, ChatOllama):
            options = {"reasoning": False}
        reply = model.invoke(messages, config=callbacks(), **options)
        return clean_card_title(reply.text, source="direct")
    except Exception as error:
        event("service.fallback", "card title", reason=type(error).__name__)
        return None
