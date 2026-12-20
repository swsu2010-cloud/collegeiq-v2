from typing import Literal

from langchain.tools import tool
from .costs import Residency, costs
from .majors import completions


def build(reader, details, admissions):
    @tool
    def compare_colleges(colleges: list[str] | None = None,
                         criteria: list[Literal["details", "admissions", "costs", "majors"]] | None = None,
                         residency: Residency = "both", major: str | None = None, year: int = 2023) -> dict:
        """Compare named colleges or all five. Defaults to admissions and costs. Include a major for completion counts."""
        fields = set(criteria or ["admissions", "costs"])
        if major is not None:
            fields.add("majors")
        if year != 2023:
            raise ValueError("Only IPEDS reporting year 2023 is loaded.")
        result = {}
        if "details" in fields:
            result["details"] = details.invoke({"colleges": colleges})
        if "admissions" in fields:
            result["admissions"] = admissions.invoke({"colleges": colleges, "year": year})
        if "costs" in fields:
            result["costs"] = costs(reader, colleges, year, residency)
        if "majors" in fields:
            result["completions"] = completions(reader, colleges, year, major)
        return result
    return compare_colleges
