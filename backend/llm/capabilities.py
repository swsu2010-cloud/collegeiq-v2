"""Approved free OpenRouter routes. Each request uses one explicitly selected model."""
from dataclasses import dataclass


@dataclass(frozen=True)
class ModelCapabilities:
    effort_levels: bool
    strict_schema: bool
    parallel_tool_calls: bool
    title_tokens: int

    def reasoning(self, deep):
        if self.effort_levels:
            return {"effort": "high" if deep else "low", "exclude": True}
        return {"enabled": deep, "exclude": True}


DEFAULT_MODEL = "nvidia/nemotron-3.5-super-vl:free"
GEMMA = ModelCapabilities(effort_levels=False, strict_schema=False,
                          parallel_tool_calls=False, title_tokens=256)
MODELS = {
    DEFAULT_MODEL: ModelCapabilities(effort_levels=False, strict_schema=True,
                                    parallel_tool_calls=False, title_tokens=512),
    "prime-intellect/intellect-4:free": ModelCapabilities(
        effort_levels=True, strict_schema=True, parallel_tool_calls=True, title_tokens=512),
    "google/gemma-4-31b-it:free": GEMMA,
    "google/gemma-4-26b-a4b-it:free": GEMMA,
}
