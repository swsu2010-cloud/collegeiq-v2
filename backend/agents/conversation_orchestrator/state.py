import re
from typing import Literal, TypedDict
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator
from observability.tracer import event
from .tools.preferences import Changes, ProfileField

Route = Literal["data", "majors", "research", "recommend", "collect"]


def clean_card_title(value, *, source="router"):
    """Discard malformed headings without rejecting an otherwise useful turn."""
    if not isinstance(value, str):
        event("service.title", "missing" if value is None else "rejected", source=source,
              reason="null" if value is None else "invalid_type")
        return None
    title = value.strip()
    words = len(title.split())
    # Keep the router's more permissive backup heading for older sessions.
    limits = (4, 9) if source in {"specialist", "direct"} else (1, 12)
    reason = None
    if not 3 <= len(title) <= 80:
        reason = "character_count"
    elif not limits[0] <= words <= limits[1]:
        reason = "word_count"
    elif (not title.isprintable() or not any(c.isalpha() for c in title)
          or re.search(r"[<>\[\]*`#@?$%\d]|https?://|www\.", title, re.I)):
        reason = "invalid_text"
    event("service.title", "rejected" if reason else "accepted", source=source,
          characters=len(title), words=words, reason=reason)
    if reason:
        return None
    return title


class FollowUp(BaseModel):
    """Optional wording for the first unanswered profile field after this turn."""
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    field: ProfileField
    text: str = Field(min_length=8, max_length=220)

    @field_validator("text")
    @classmethod
    def plain_question(cls, value):
        if not value.endswith("?") or value.count("?") != 1 or any(
            marker in value.lower() for marker in ("\n", "http", "@", "<", ">", "[", "]", "*", "`")
        ):
            raise ValueError("Use one plain-text question.")
        return value


class Decision(BaseModel):
    """Choose a single destination and capture explicit changes to student preferences."""
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    route: Route
    question: str = Field(min_length=1, max_length=2000,
                          description="Specialist request, brief acknowledgment, or necessary clarification")
    changes: Changes = Field(default_factory=Changes)
    follow_up: FollowUp | None = None
    card_title: str | None = Field(default=None, description="Shared topic in 4–9 words, at most 80 characters")

    @field_validator("card_title", mode="before")
    @classmethod
    def optional_title(cls, value):
        return clean_card_title(value)

    @field_validator("follow_up", mode="wrap")
    @classmethod
    def optional_wording(cls, value, handler):
        # A malformed suggestion must not discard an otherwise valid route or profile.
        try:
            return handler(value)
        except ValidationError:
            return None


class Conversation(TypedDict, total=False):
    message: str
    profile: dict
    history: list[tuple[str, str]]
    route: Route
    question: str
    answer: str
    card_title: str | None
    follow_up: dict | None
    pending: Route | None
    turns: int
