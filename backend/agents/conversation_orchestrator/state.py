import re
from typing import Annotated, Literal, TypedDict
from pydantic import AfterValidator, BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator
from pydantic_core import PydanticCustomError
from observability.tracer import event
from .tools.preferences import Changes, ProfileField

Route = Literal["data", "majors", "research", "recommend", "collect"]


def _placeholder(value):
    return isinstance(value, str) and value.strip().casefold() in {"", "none", "null"}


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
    if _placeholder(title):
        reason = "placeholder"
    elif not 3 <= len(title) <= 80:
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


def plain_question(value: str) -> str:
    if not value.endswith("?") or value.count("?") != 1 or any(
        marker in value.lower() for marker in ("\n", "http", "@", "<", ">", "[", "]", "*", "`")
    ):
        raise ValueError("Use one plain-text question.")
    return value


Question = Annotated[str, Field(max_length=220), AfterValidator(plain_question)]


class FollowUp(BaseModel):
    """Optional wording for the first unanswered profile field after this turn."""
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    field: ProfileField
    text: Question = Field(min_length=8)


class Decision(BaseModel):
    """Choose a single destination and capture explicit changes to student preferences."""
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    route: Route
    specialist_request: str | None = Field(default=None, max_length=2000,
                                           description="Self-contained request for a specialist only")
    acknowledgement: str | None = Field(default=None, max_length=2000,
                                        description="Short statement for collect, without questions")
    clarification: Question | None = Field(default=None,
                                            description="One question only if ambiguity blocks this request")
    changes: Changes = Field(default_factory=Changes)
    follow_up: FollowUp | None = None
    card_title: str | None = Field(default=None, description="Shared topic in 4–9 words, at most 80 characters")

    @model_validator(mode="after")
    def separate_replies(self):
        if self.clarification:
            # A clarification takes priority over delegation and profile prompts.
            self.route = "collect"
            self.follow_up = self.acknowledgement = self.card_title = None
        if self.route == "collect":
            self.specialist_request = None
            # Discard a leaked question. Only the validated follow_up or the local
            # profile template should ask for the next preference.
            if self.acknowledgement and "?" in self.acknowledgement:
                self.acknowledgement = None
        elif not self.specialist_request:
            raise PydanticCustomError("missing_specialist_request", "A specialist route needs a request.")
        else:
            self.acknowledgement = None
        return self

    @field_validator("specialist_request", "acknowledgement", mode="before")
    @classmethod
    def optional_text(cls, value):
        return None if _placeholder(value) else value

    @field_validator("clarification", mode="wrap")
    @classmethod
    def optional_clarification(cls, value, handler, info):
        if _placeholder(value):
            return None
        try:
            return handler(value)
        except ValidationError:
            # Ignore bad optional wording only when we can still delegate safely.
            if info.data.get("route") in (None, "collect") or not info.data.get("specialist_request"):
                raise
            event("service.fallback", "Decision", field="clarification", reason="invalid_question")
            return None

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
    specialist_request: str | None
    acknowledgement: str | None
    clarification: str | None
    profile_prompt: str | None
    answer: str
    card_title: str | None
    follow_up: dict | None
    pending: Route | None
    turns: int
