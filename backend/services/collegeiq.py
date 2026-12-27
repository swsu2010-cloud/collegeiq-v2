"""Session-scoped adapter for Streamlit. Open external connections on demand."""
import re
from dataclasses import replace
from functools import wraps
from uuid import uuid4

from agents.college_data.tools import build_tools
from agents.college_recommendation.agent import CollegeRecommendationAgent
from agents.college_recommendation.schemas import Preferences, STATES
from agents.college_recommendation.tools.ranking import retrieve, rank
from agents.college_research.sources import SCHOOLS, PROGRAMS, PAGES
from agents.conversation_orchestrator.agent import ConversationOrchestrator
from agents.conversation_orchestrator.tools.preferences import (
    Changes, next_profile_field, next_profile_question, update,
)
from agents.major_discovery.agent import MajorDiscoveryAgent
from agents.major_discovery.tools.catalog import catalog
from agents.major_discovery.tools.search import search
from agents.runtime import MODEL_CALLS_PER_THREAD
from database.connection import connect
from llm.provider import ollama_model, provider_name
from services.presenter import card_group_title, present
from observability.callbacks import callbacks
from observability.tracer import event, request, span

MAJORS = catalog()
CAMPUSES = {name: (key, uid) for key, (uid, name) in SCHOOLS.items()}
STATE_CODES = sorted(STATES)


def programs(name):
    key, _ = CAMPUSES[name]
    for code, major in MAJORS.items():
        page = PROGRAMS[key].get(code, {})
        yield major["name"], page.get("related"), page.get("url") or PAGES[key]["requirements"]


def service_action(fn):
    @wraps(fn)
    def run(self, *args, **kwargs):
        name = "CollegeIQ." + fn.__name__
        with request(name, session=self.session_id), span("service", name) as output:
            result = fn(self, *args, **kwargs)
            output.update(turns=len(self.turns), profile_fields=sorted(self.profile),
                          matches=self.matches)
            return result
    return run


class CollegeIQ:
    def __init__(self):
        self.session_id = uuid4().hex[:12]
        self.profile = {}
        self.provider = provider_name()
        self.turns = []
        self.cards = {}
        self.direct_titles = {}
        self.suggestion = None
        self.engine = self.chat = self.facts = self.evidence = None
        self.matches = self.results = None
        self.remaining_turns = None

    @classmethod
    def resume(cls, previous):
        """Keep student data across a code reload, rebuilding runtime clients lazily."""
        current = cls()
        for key in ("session_id", "profile", "turns", "cards", "matches", "results", "suggestion",
                    "remaining_turns", "direct_titles"):
            if hasattr(previous, key):
                setattr(current, key, getattr(previous, key))
        if previous.chat is not None:
            current.remaining_turns = previous.chat.remaining
        previous.close()
        return current

    def reader(self):
        if self.engine is None:
            event("service.create", "database reader")
            self.engine = connect()
        return self.engine

    @service_action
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
            event("service.profile", "update", changed_fields=sorted(
                k for k in self.profile.keys() | new.keys() if self.profile.get(k) != new.get(k)))
            self.results = None
            self.suggestion = None
        self.profile = new

    def _follow_up(self):
        """Only the current profile and current reply determine the next prompt."""
        if self.chat and not self.chat.remaining:
            return None, "turn limit"
        prompt = next_profile_question(self.profile, self.suggestion)
        if not prompt:
            return None, "profile complete"
        reply = self.turns[-1][1]
        if prompt in reply:
            return None, "already in reply"
        if "?" in re.sub(r"https?://[^\s)]+", "", reply):
            return None, "clarification needed"
        return prompt, "missing preference"

    @property
    def transcript(self):
        """Refresh the open question on edits, keeping past exchanges intact."""
        if not self.turns:
            return self.turns
        prompt, _ = self._follow_up()
        if not prompt:
            return self.turns
        student, reply = self.turns[-1]
        return [*self.turns[:-1], (student, f"{reply} **{prompt}**")]

    def _record_turn(self, history, question, answer, suggestion=None):
        self.suggestion = suggestion
        self.turns = [*history, (question, answer)]
        # Emit once per turn, even if Streamlit reads the transcript repeatedly.
        prompt, reason = self._follow_up()
        field = next_profile_field(self.profile)
        source = "router" if suggestion and suggestion["field"] == field else "template"
        event("service.follow_up", "displayed" if prompt else "suppressed",
              field=field, reason=reason, source=source if prompt else None)

    def _store_card(self, index, card, source, *, reason):
        if not card:
            event("service.card", "suppressed", reason="no eligible items", source=source)
            return
        self.cards[index] = card
        event("service.card", "displayed", reason=reason, group=card.kind, items=len(card.items))
        event("service.title", "selected", source=source if card.title else "fallback",
              group=card.kind, title=card_group_title(card))

    def _store_direct_card(self, index, card):
        """Button requests skip the router. Cache title attempts, including failures, per session."""
        if not card:
            event("service.card", "suppressed", reason="no eligible items", source="direct")
            return
        if card.kind == "majors":
            heading = MajorDiscoveryAgent.matches_title
            labels = tuple(MAJORS[code]["name"] for code in card.items)
        else:
            heading = CollegeRecommendationAgent.shortlist_title
            labels = tuple((row["college"], row.get("related_program") or row["discipline"]) for row in card.items)
        key = (card.kind, labels)
        cached = key in self.direct_titles
        if not cached and len(self.direct_titles) < MODEL_CALLS_PER_THREAD:
            self.direct_titles[key] = heading(labels, model=self.chat.model if self.chat else None)
        self._store_card(index, replace(card, title=self.direct_titles.get(key)),
                         "cache" if cached else "direct", reason="direct choice")

    @service_action
    def choose(self, selected):
        """Interest picks use direct matching and only need a model for the heading."""
        interests = list(dict.fromkeys(
            [item.strip() for item in self.profile.get("interests", "").split(",") if item.strip()]
            + list(selected)))
        new = update(self.profile, Changes(interests=", ".join(interests)))
        event("service.direct", "major search", picks=selected)
        rows = search(self.reader(), new["interests"])
        question = "I enjoy " + " and ".join(selected) + "."
        names = [row["name"] for row in rows]
        subjects = ", ".join(names[:-1]) + " and " + names[-1] if len(names) > 1 else "".join(names)
        answer = (f"Your interests line up with {subjects}." if names
                  else "I couldn't find a matching major. Try another interest.")
        history = self.transcript
        if self.chat:
            self.chat.set_profile(new, turns=[(question, answer)])
        self._sync(new)
        self.matches = [r["cip_code"] for r in rows]
        self._record_turn(history, question, answer)
        self._store_direct_card(len(history), present("majors", [("search_similar_majors", rows)], answer))

    @service_action
    def ask(self, question):
        if self.provider != provider_name():
            raise RuntimeError("Provider changed. Start a new session.")
        event("service.chat", "ConversationOrchestrator", reused=self.chat is not None,
              provider=self.provider, history_size=len(self.turns))
        if self.chat is None:
            self.chat = ConversationOrchestrator(engine=self.reader())
            if self.remaining_turns is not None:
                self.chat.remaining = min(self.chat.remaining, self.remaining_turns)
            self.chat.set_profile(self.profile)
        history = self.transcript
        before = self.profile.get("interests")
        exhausted = not self.chat.remaining
        try:
            answer = self.chat.ask(question, history=history)
        finally:
            self._sync(self.chat.profile)
        self._record_turn(history, question, answer, self.chat.follow_up)
        if exhausted:
            event("service.card", "suppressed", reason="turn limit")
            return
        if self.chat.clarification:
            event("service.card", "suppressed", reason="clarification needed")
            return
        route, payloads = self.chat.turn_results()
        if route == "collect":
            interests = self.profile.get("interests")
            if not interests or before == interests:
                event("service.card", "suppressed", reason="no new interests", route=route)
                return
            event("service.direct", "major search", reason="interests changed")
            rows = search(self.reader(), interests)
            card = present("majors", [("search_similar_majors", rows)], answer, title=self.chat.card_title)
            self.matches = card.items if card else []
            self._store_card(len(history), card, "router", reason="interests changed")
            return
        specialist = self.chat.specialists.get(route)
        title = getattr(specialist, "card_title", None)
        card = present(route, payloads, answer, profile=self.profile, title=title or self.chat.card_title)
        self._store_card(len(history), card, "specialist" if title else "router", reason="specialist results")
        tools = dict(payloads)
        result = tools.get("recommend_colleges")
        if result:
            self.results = result
            self.matches = [code for name in result["majors_considered"]
                            for code, major in MAJORS.items() if major["name"] == name]
            return
        if not self.profile.get("interests"):
            return
        rows = tools.get("search_similar_majors")
        if rows:
            self.matches = [row["cip_code"] for row in rows]

    @service_action
    def shortlist(self, *, in_chat=False):
        if next_profile_field(self.profile) is not None:
            raise ValueError("Complete your profile before requesting your top three colleges.")
        if not in_chat or self.results is None:
            profile = Preferences(**self.profile)
            event("service.cache", "recommendation evidence", hit=self.evidence is not None)
            if self.evidence is None:
                self.evidence = retrieve(self.reader(), profile)
            self.results = rank(profile, *self.evidence)
            self.matches = [r["cip_code"] for r in self.evidence[0]]
        if in_chat:
            # Keep button requests in the same history as typed recommendations.
            history = self.transcript
            question = "Find my choices"
            answer = "\n".join(
                f"{i}. {row['college']} — {row.get('related_program') or row['discipline']}"
                for i, row in enumerate(self.results["recommendations"], 1)
            ) or "I couldn't find a match with enough program and tuition data. Try adjusting your profile."
            card = present("recommend", [("recommend_colleges", self.results)], answer)
            self._record_turn(history, question, answer)
            self._store_direct_card(len(history), card)

    @service_action
    def colleges(self):
        event("service.cache", "college facts", hit=self.facts is not None)
        if self.facts is None:
            compare = next(t for t in build_tools(self.reader()) if t.name == "compare_colleges")
            data = compare.invoke({"criteria": ["details", "costs", "admissions"]}, config=callbacks())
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
