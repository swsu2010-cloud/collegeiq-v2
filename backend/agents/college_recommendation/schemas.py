from pydantic import BaseModel, ConfigDict, Field, field_validator

from agents.states import STATES, normalize_state


class Preferences(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    interests: str = Field(min_length=1, max_length=1500)
    academic_preferences: str | None = Field(default=None, min_length=1, max_length=1500)
    budget: int | None = Field(default=None, ge=0, description="Annual tuition and fees target in USD")
    residency: str | None = None
    preferred_states: list[str] = Field(default_factory=list)

    @field_validator("residency", "preferred_states")
    @classmethod
    def states(cls, value):
        if value is None:
            return None
        if isinstance(value, str):
            return normalize_state(value)
        return list(dict.fromkeys(normalize_state(item) for item in value))
