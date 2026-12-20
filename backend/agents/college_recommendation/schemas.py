from pydantic import BaseModel, ConfigDict, Field, field_validator

STATES = set("AL AK AZ AR CA CO CT DE DC FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY".split())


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
        items = [value] if isinstance(value, str) else value
        codes = [s.upper() for s in items]
        if set(codes) - STATES:
            raise ValueError("Use two-letter US state codes.")
        return codes[0] if isinstance(value, str) else codes
