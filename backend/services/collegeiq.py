"""Session-scoped adapter for Streamlit. Open external connections on demand."""
import re

from agents.college_data.tools import build_tools
from agents.college_recommendation.schemas import Preferences, STATES
from agents.college_recommendation.tools.ranking import retrieve, rank
from agents.college_research.sources import SCHOOLS, PROGRAMS, PAGES
from agents.conversation_orchestrator.agent import ConversationOrchestrator
from agents.conversation_orchestrator.tools.preferences import (
    Changes, next_profile_field, next_profile_question, update,
)
from agents.major_discovery.tools.catalog import catalog
from agents.major_discovery.tools.search import search
from database.connection import connect
from llm.provider import ollama_model, provider_name

MAJORS = catalog()
CAMPUSES = {name: (key, uid) for key, (uid, name) in SCHOOLS.items()}
STATE_CODES = sorted(STATES)


def programs(name):
    key, _ = CAMPUSES[name]
    for code, major in MAJORS.items():
        page = PROGRAMS[key].get(code, {})
        yield major["name"], page.get("related"), page.get("url") or PAGES[key]["requirements"]


class CollegeIQ:
    def __init__(self):
        self.profile = {}
        self.provider = provider_name()
        self.turns = []
        self.suggestion = None
        self.asked_fields = set()
        self.engine = self.chat = self.facts = self.evidence = None
        self.matches = self.results = None
        self.remaining_turns = None

    @classmethod
    def resume(cls, previous):
        """Keep student data across a code reload, rebuilding runtime clients lazily."""
        current = cls()
        for key in ("profile", "turns", "matches", "results", "suggestion", "asked_fields", "remaining_turns"):
            if hasattr(previous, key):
                setattr(current, key, getattr(previous, key))
        if previous.chat is not None:
            current.remaining_turns = previous.chat.remaining
        previous.close()
        return current

    def reader(self):
        if self.engine is None:
            self.engine = connect()
        return self.engine

    def change(self, **fields):
        new = update(self.profile, Changes(**fields))
        if self.chat:
            self.chat.set_profile(new)
        self._sync(new)

    def _sync(self, new):
        if self.profile.get("interests") != new.get("interests"):
            self.matches = self.evidence = None
        if self.profile.get("academic_preferences") != new.get("academic_preferences"):
            self.evidence = None
        if self.profile != new:
            self.results = None
            self.suggestion = None
        self.profile = new

    @property
    def transcript(self):
        """Refresh the open question on edits, keeping past exchanges intact."""
        if not self.turns or (self.chat and not self.chat.remaining):
            return self.turns
        student, reply = self.turns[-1]
        if next_profile_field(self.profile) in self.asked_fields:
            return self.turns
        prompt = next_profile_question(self.profile, self.suggestion)
        # Avoid competing with a specialist's clarification or repeating a
        # prompt while a student pursues another topic.
        if not prompt or any(prompt in answer for _, answer in self.turns[:-1]):
            return self.turns
        if "?" in re.sub(r"https?://[^\s)]+", "", reply):
            return self.turns
        return [*self.turns[:-1], (student, f"{reply}\n\n**{prompt}**")]

    def _record_turn(self, history, previous_field, question, answer, suggestion=None):
        # Track the field only once the student has responded to the displayed prompt.
        # Reading the transcript repeatedly during a Streamlit rerun has no side effects.
        if previous_field and history != self.turns:
            self.asked_fields.add(previous_field)
        self.suggestion = suggestion
        self.turns = [*history, (question, answer)]

    def choose(self, selected):
        """A suggested reply is a chat turn with a known intent. Skip paid routing."""
        interests = list(dict.fromkeys(
            [item.strip() for item in self.profile.get("interests", "").split(",") if item.strip()]
            + list(selected)))
        new = update(self.profile, Changes(interests=", ".join(interests)))
        rows = search(self.reader(), new["interests"])
        question = "I enjoy " + " and ".join(selected) + "."
        names = [row["name"] for row in rows]
        subjects = ", ".join(names[:-1]) + " and " + names[-1] if len(names) > 1 else names[0]
        answer = f"Your interests line up with {subjects}."
        history = self.transcript
        previous_field = next_profile_field(self.profile)
        if self.chat:
            self.chat.set_profile(new, turns=[(question, answer)])
        self._sync(new)
        self.matches = [r["cip_code"] for r in rows]
        self._record_turn(history, previous_field, question, answer)

    def ask(self, question):
        if self.provider != provider_name():
            raise RuntimeError("Provider changed. Start a new session.")
        if self.chat is None:
            self.chat = ConversationOrchestrator(engine=self.reader())
            if self.remaining_turns is not None:
                self.chat.remaining = min(self.chat.remaining, self.remaining_turns)
            self.chat.set_profile(self.profile)
        history = self.transcript
        previous_field = next_profile_field(self.profile)
        before = self.profile.get("interests")
        exhausted = not self.chat.remaining
        try:
            answer = self.chat.ask(question, history=history)
        finally:
            self._sync(self.chat.profile)
        self._record_turn(history, previous_field, question, answer, self.chat.follow_up)
        if exhausted or not self.profile.get("interests"):
            return
        result = self.chat.latest_tool_result("recommend", "recommend_colleges")
        if result:
            self.results = result
            self.matches = [code for name in result["majors_considered"]
                            for code, major in MAJORS.items() if major["name"] == name]
            return
        rows = self.chat.latest_tool_result("majors", "search_similar_majors")
        if not rows and before != self.profile["interests"]:
            rows = search(self.reader(), self.profile["interests"])
        if rows:
            self.matches = [row["cip_code"] for row in rows]

    def shortlist(self):
        if next_profile_field(self.profile) is not None:
            raise ValueError("Complete your profile before requesting your top three colleges.")
        profile = Preferences(**self.profile)
        if self.evidence is None:
            self.evidence = retrieve(self.reader(), profile)
        self.results = rank(profile, *self.evidence)
        self.matches = [r["cip_code"] for r in self.evidence[0]]

    def colleges(self):
        if self.facts is None:
            compare = next(t for t in build_tools(self.reader()) if t.name == "compare_colleges")
            data = compare.invoke({"criteria": ["details", "costs", "admissions"]})
            details = {r["name"]: r for r in data["details"]["colleges"]}
            costs = {r["unit_id"]: r for r in data["costs"]["annual_usd"]}
            admissions = {r["unit_id"]: r for r in data["admissions"]["admissions"]}
            self.facts = {}
            for name, (_, uid) in CAMPUSES.items():
                cost, adm = costs.get(uid, {}), admissions.get(uid, {})
                self.facts[name] = (details.get(cost.get("name") or adm.get("name"), {}), cost, adm)
        return self.facts

    def close(self):
        if self.chat:
            self.chat.close()
        if self.engine is not None:
            self.engine.dispose()
