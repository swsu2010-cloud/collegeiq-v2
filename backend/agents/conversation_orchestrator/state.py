from typing import Literal, TypedDict
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator
from .tools.preferences import Changes, ProfileField

Route = Literal["data", "majors", "research", "recommend", "collect"]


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
    follow_up: dict | None
    pending: Route | None
    turns: int
