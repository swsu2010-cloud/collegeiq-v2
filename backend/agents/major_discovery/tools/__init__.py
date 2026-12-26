from langchain.tools import tool
from observability.tracer import event

from .catalog import catalog
from .search import search


def details(major):
    for code, profile in catalog().items():
        if major.strip().casefold() in (code, profile["name"].casefold()):
            event("service.lookup", "local major catalog", source="majors.json", cip_code=code)
            return {k: profile[k] for k in ("cip_code", "name", "description", "skills", "career_paths")}
    raise ValueError("Choose a pilot major by full name or CIP code.")


def build_tools(engine, *, client=None):
    @tool
    def search_similar_majors(interests: str) -> list[dict]:
        """Rank three majors from interests, hobbies, strengths and career goals only."""
        return search(engine, interests, client=client)

    @tool
    def get_major_details(major: str) -> dict:
        """Read the CollegeIQ profile by full major name or CIP code."""
        return details(major)

    @tool
    def compare_majors(first: str, second: str) -> list[dict]:
        """Retrieve two major profiles by full names or CIP codes for a comparison."""
        return [details(first), details(second)]

    return [search_similar_majors, get_major_details, compare_majors]
