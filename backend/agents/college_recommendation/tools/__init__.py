from langchain.tools import tool
from langchain_core.runnables import RunnableConfig
from ..schemas import Preferences
from .ranking import recommend


def build_tools(engine, *, client=None):
    @tool
    def recommend_colleges(profile: Preferences, config: RunnableConfig) -> dict:
        """Rank three distinct schools and their best matching disciplines using student preferences."""
        current = config.get("configurable", {}).get("student_preferences")
        if current is not None:
            profile = Preferences.model_validate(current)
        return recommend(engine, profile, client=client)
    return [recommend_colleges]
