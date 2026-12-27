"""Deterministic chat for demos. Only the model is simulated, tools still run."""
import json
import re
from uuid import uuid4

from langchain_core.messages import AIMessage, ToolMessage

from agents.college_data.tools.queries import DISCIPLINES, SCHOOLS, normalize
from agents.majors import MAJORS
from agents.conversation_orchestrator.prompts import DIRECT_TITLE
from agents.college_research.sources import SCHOOLS as CAMPUSES
from agents.states import STATE_NAMES, STATES, normalize_state
from agents.conversation_orchestrator.tools.preferences import next_profile_field
from observability.callbacks import simulated_call


STATE_PATTERN = re.compile(r"\b(?:" + "|".join(STATE_NAMES) + r"|[a-z]{2})\b", re.I)
ADMISSIONS = r"\b(acceptance|admission[s]?|admit rate)\b"
TUITION = r"\b(tuition|costs?|fees)\b"
PROFILE_MARKER = "\nUse this current profile, replacing any previous one: "


def states_in(message):
    codes = []
    for token in STATE_PATTERN.findall(message):
        if token.lower() not in STATE_NAMES and token.upper() not in STATES:
            continue
        if token not in ("in", "or", "me", "hi", "ok") or len(message) == 2:
            codes.append(normalize_state(token))
    return list(dict.fromkeys(codes))


def call(name, **args):
    return AIMessage(content="", tool_calls=[dict(id=uuid4().hex, name=name, args=args)])


def matches(message, aliases):
    words = " " + normalize(message) + " "
    return [value for key, value in aliases.items() if f" {key} " in words]


def decide(context):
    message = context["message"]
    text = message.lower()
    profile = context["profile"] or {}
    field = next_profile_field(profile)
    changes = {}

    def route(name, reply=None, *, clarification=None):
        title = None
        if name == "majors" or (name == "collect" and changes.get("interests")):
            topics = matches(changes.get("interests") or message, DISCIPLINES)
            title = f"Majors for your interest in {MAJORS[topics[0]].lower()}" if topics else "Majors you might like"
        elif name == "data":
            title = "College facts at a glance"
            if re.search(TUITION, text):
                title = "What tuition and fees could cost"
            elif re.search(ADMISSIONS, text):
                title = "Acceptance rates at your selected colleges"
        elif name == "research":
            title = "A closer look at your program"
        elif name == "recommend":
            title = "College matches for your goals"
        return call("Decision", route=name, changes=changes, card_title=title,
                    specialist_request=message if name != "collect" else None,
                    acknowledgement=reply, clarification=clarification)

    picks = re.match(r"I enjoy ([^.]+)\. (.+)", message, re.S)
    if picks:
        changes["interests"] = picks[1]
        message = picks[2]
        text = message.lower()
        field = next_profile_field({**profile, **changes})

    if text.strip(" .!") in {"hi", "hello", "hey"}:
        return route("collect", "Hi! Let’s find some majors and colleges that fit you.")
    if re.search(r"\b(top (3|three)|recommend|matches|rank colleges)\b", text):
        return route("recommend")
    history = context.get("history") or []
    if history and history[-1][1] == "Which college do you mean?" and normalize(message) in SCHOOLS:
        message = "Tuition for " + message
        return route("data")
    if not matches(text, SCHOOLS) and re.search(
            r"\b(how much does it cost|what(?:'s| is) (?:its|the) tuition)\b", text):
        for earlier, _ in reversed(history):
            schools = set(matches(earlier, SCHOOLS))
            if schools:
                if len(schools) == 1:
                    message = "Tuition for " + next(name for name, uid in SCHOOLS.items() if uid in schools)
                    return route("data")
                break
        return route("collect", clarification="Which college do you mean?")
    if re.search(ADMISSIONS, text) or (re.search(TUITION, text) and
            ("?" in text or matches(text, SCHOOLS) or not re.search(r"\d", text))):
        return route("data")
    if matches(text, SCHOOLS) and (matches(text, DISCIPLINES) or re.search(
            r"\b(courses?|research|requirements)\b", text)):
        return route("research")
    if matches(text, SCHOOLS) and re.match(r"(tell me about|compare|show me|where is)\b", text):
        return route("data")
    if "?" in text or re.match(r"(show|find|tell|what|which|how|compare)\b", text):
        if matches(text, DISCIPLINES) or "major" in text:
            return route("majors")
        return route("collect", "In demo chat, try a major, a college’s acceptance rate, or a tuition question.")

    money = re.search(r"\b(\d[\d,]*)\s*(k)?\b", text)
    if text.startswith("my academic goal is "):
        changes["academic_preferences"] = message[len("My academic goal is "):]
        reply = "I’ll use that academic goal."
    elif text.startswith("i'd like to study in "):
        codes = states_in(message[len("I'd like to study in "):])
        if not codes:
            return route("collect", clarification="Which states would you like to study in?")
        changes["preferred_states"] = codes
        reply = "I’ll prioritize colleges in " + ", ".join(codes) + "."
    elif money and (field == "budget" or "$" in text or "budget" in text):
        amount = int(money[1].replace(",", "")) * (1000 if money[2] else 1)
        changes["budget"] = amount
        reply = f"I’ll compare annual tuition and fees against ${amount:,}."
    elif field in ("residency", "preferred_states") or "live in" in text:
        codes = states_in(message)
        if not codes:
            return route("collect", clarification="Which state should I use?")
        if field == "residency" or "live in" in text:
            changes["residency"] = codes[0]
            reply = f"I’ll use {codes[0]} as your home state."
        else:
            changes["preferred_states"] = codes
            reply = "I’ll prioritize colleges in " + ", ".join(codes) + "."
    elif field == "interests" or (field is None and re.match(r"i (love|enjoy|like) ", text)):
        changes["interests"] = re.sub(r"^i (love|enjoy|like) ", "", message, flags=re.I).strip(" .")
        reply = "Thanks for sharing your interests."
    elif field == "academic_preferences":
        changes["academic_preferences"] = message
        reply = "I’ll look for programs that fit how you want to learn."
    elif field == "budget":
        return route("collect", clarification="What annual tuition budget should I use?")
    else:
        return route("collect", "Try asking for your top three colleges or a specific college’s tuition.")

    if next_profile_field({**profile, **changes}) is None:
        if context.get("pending") == "recommend":
            return route("recommend")
        reply += " Your profile is ready."
    return route("collect", reply)


def summarize(result):
    if result.status == "error":
        return "I couldn’t complete that lookup. Check the search details and try again."
    data = json.loads(result.text)
    if not data:
        return "No results found for that search."
    if result.name == "search_similar_majors":
        return "Your interests line up with " + ", ".join(row["name"] for row in data) + "."
    if result.name == "get_major_details":
        return f"**{data['name']}** — {data['description']}"
    if result.name == "compare_colleges":
        return "IPEDS college profiles · " + ", ".join(r["name"] for r in data["details"]["colleges"])
    if result.name == "get_admission_stats":
        return f"Fall {data['fall']} acceptance rates (IPEDS)\n\n" + "\n".join(
            f"- {r['name']} — {r['acceptance_rate_pct']}%" for r in data["admissions"]
            if r.get("acceptance_rate_pct") is not None)
    if result.name == "get_tuition_costs":
        def price(row, key):
            amount = row.get(key + "_tuition_plus_fees")
            return f"${amount:,}" if amount is not None else "unavailable"
        return f"Annual tuition and fees for {data['academic_year']} (IPEDS)\n\n" + "\n".join(
            f"- {r['name']} — {price(r, 'in_state')} in state, {price(r, 'out_state')} out of state"
            for r in data["annual_usd"])
    if result.name == "recommend_colleges":
        return "\n".join(f"- **{r['college']}** — {r.get('related_program') or r['discipline']}"
                         for r in data["recommendations"]) or "I couldn’t find enough data to rank colleges."
    if result.name == "search_college_programs":
        sources = dict.fromkeys(f"- [{r['college']} · {r.get('related_program') or r['discipline']}]({r['source_url']})"
                                for r in data)
        return "Program sources to review\n\n" + "\n".join(sources)
    return "This lookup is unavailable in demo chat."


class SimulatedChat:
    """Bind independently for each specialist sharing this model instance."""

    def __init__(self, names=()):
        self.names = names

    def bind_tools(self, tools, **kwargs):
        return SimulatedChat({tool.name if hasattr(tool, "name") else tool.__name__ for tool in tools})

    @simulated_call
    def invoke(self, messages, config=None, **kwargs):
        last = messages[-1]
        if messages[0].text.startswith(DIRECT_TITLE):
            data = json.loads(last.text)
            if data["kind"] == "majors":
                return AIMessage(content=f"Majors to explore, starting with {data['labels'][0]}")
            return AIMessage(content="College and major matches for you")
        if "Decision" in self.names:
            return decide(json.loads(last.text))
        if isinstance(last, ToolMessage):
            return AIMessage(content=summarize(last))

        question, _, interests = last.text.partition("\nCurrent interests: ")
        school_ids = matches(question, SCHOOLS)
        schools = [key for key, (uid, _) in CAMPUSES.items() if uid in school_ids]
        subjects = matches(question, DISCIPLINES)
        if "recommend_colleges" in self.names and PROFILE_MARKER in question:
            return call("recommend_colleges", profile=json.loads(question.rsplit(PROFILE_MARKER, 1)[1]))
        if "get_admission_stats" in self.names:
            if any(year != "2023" for year in re.findall(r"\b20\d{2}\b", question)):
                return AIMessage(content="The demo has IPEDS data for the 2023 reporting year only.")
            if re.search(ADMISSIONS, question, re.I):
                return call("get_admission_stats", colleges=schools or None)
            if re.search(TUITION, question, re.I):
                return call("get_tuition_costs", colleges=schools or None)
            if schools:
                return call("compare_colleges", colleges=schools, criteria=["details", "costs", "admissions"])
        if "search_college_programs" in self.names and subjects:
            return call("search_college_programs", major=MAJORS[subjects[0]], schools=schools or None,
                        question=question)
        if "search_similar_majors" in self.names:
            if subjects and ("?" in question or not interests):
                return call("get_major_details", major=MAJORS[subjects[0]])
            return call("search_similar_majors", interests=interests or question)
        return AIMessage(content="Try a specific major, college tuition or acceptance rate in demo chat.")
