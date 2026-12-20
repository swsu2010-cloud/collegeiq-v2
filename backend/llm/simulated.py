"""Deterministic chat for demos. Only the model is simulated, tools still run."""
import json
import re
from uuid import uuid4

from langchain_core.messages import AIMessage, ToolMessage

from agents.college_data.tools.queries import DISCIPLINES, SCHOOLS, normalize
from agents.majors import MAJORS
from agents.college_research.sources import SCHOOLS as CAMPUSES
from agents.college_recommendation.schemas import STATES
from agents.conversation_orchestrator.tools.preferences import next_profile_field


STATE_NAMES = {
    "alabama": "AL", "alaska": "AK", "arizona": "AZ", "arkansas": "AR", "california": "CA",
    "colorado": "CO", "connecticut": "CT", "delaware": "DE", "district of columbia": "DC",
    "florida": "FL", "georgia": "GA", "hawaii": "HI", "idaho": "ID", "illinois": "IL",
    "indiana": "IN", "iowa": "IA", "kansas": "KS", "kentucky": "KY", "louisiana": "LA",
    "maine": "ME", "maryland": "MD", "massachusetts": "MA", "michigan": "MI",
    "minnesota": "MN", "mississippi": "MS", "missouri": "MO", "montana": "MT",
    "nebraska": "NE", "nevada": "NV", "new hampshire": "NH", "new jersey": "NJ",
    "new mexico": "NM", "new york": "NY", "north carolina": "NC", "north dakota": "ND",
    "ohio": "OH", "oklahoma": "OK", "oregon": "OR", "pennsylvania": "PA",
    "rhode island": "RI", "south carolina": "SC", "south dakota": "SD", "tennessee": "TN",
    "texas": "TX", "utah": "UT", "vermont": "VT", "virginia": "VA", "washington": "WA",
    "west virginia": "WV", "wisconsin": "WI", "wyoming": "WY",
}
STATE_PATTERN = re.compile(r"\b(?:" + "|".join(STATE_NAMES) + r"|[a-z]{2})\b", re.I)
ADMISSIONS = r"\b(acceptance|admission[s]?|admit rate)\b"
TUITION = r"\b(tuition|costs?|fees)\b"
PROFILE_MARKER = "\nUse this current profile, replacing any previous one: "


def states_in(message):
    codes = []
    for token in STATE_PATTERN.findall(message):
        code = STATE_NAMES.get(token.lower(), token.upper())
        if code in STATES and (token not in ("in", "or", "me", "hi", "ok") or len(message) == 2):
            codes.append(code)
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

    def route(name, reply=None):
        return call("Decision", route=name, question=reply or message, changes=changes)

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
    if re.search(ADMISSIONS, text) or (re.search(TUITION, text) and
            ("?" in text or matches(text, SCHOOLS) or not re.search(r"\d", text))):
        return route("data")
    if matches(text, DISCIPLINES) and matches(text, SCHOOLS):
        return route("research")
    if "?" in text or re.match(r"(show|find|tell|what|which|how|compare)\b", text):
        if matches(text, DISCIPLINES) or "major" in text:
            return route("majors")
        return route("collect", "In demo chat, try a major, a college’s acceptance rate, or a tuition question.")

    money = re.search(r"\b(\d[\d,]*)\s*(k)?\b", text)
    if money and (field == "budget" or "$" in text or "budget" in text):
        amount = int(money[1].replace(",", "")) * (1000 if money[2] else 1)
        changes["budget"] = amount
        reply = f"I’ll compare annual tuition and fees against ${amount:,}."
    elif field in ("residency", "preferred_states") or "live in" in text:
        codes = states_in(message)
        if not codes:
            return route("collect", "Which state should I use? You can enter a name or a two-letter code.")
        if field == "residency" or "live in" in text:
            changes["residency"] = codes[0]
            reply = f"I’ll use {codes[0]} as your home state."
        else:
            changes["preferred_states"] = codes
            reply = "I’ll prioritize colleges in " + ", ".join(codes) + "."
    elif field == "interests" or (field is None and re.match(r"i (love|enjoy|like) ", text)):
        changes["interests"] = re.sub(r"^i (love|enjoy|like) ", "", message, flags=re.I).strip(" .")
        return route("majors")
    elif field == "academic_preferences":
        changes["academic_preferences"] = message
        reply = "I’ll look for programs that fit how you want to learn."
    elif field == "budget":
        return route("collect", "What annual tuition budget should I use? Try a number like $40,000.")
    else:
        return route("collect", "Try asking for your top three colleges or a specific college’s tuition.")

    if next_profile_field({**profile, **changes}) is None:
        if context.get("pending") == "recommend":
            return route("recommend")
        reply += " Your profile is ready. Select **Find my top 3** to see your matches."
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

    def invoke(self, messages, config=None, **kwargs):
        last = messages[-1]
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
        if "search_college_programs" in self.names and subjects:
            return call("search_college_programs", major=MAJORS[subjects[0]], schools=schools or None,
                        question=question)
        if "search_similar_majors" in self.names:
            if subjects and ("?" in question or not interests):
                return call("get_major_details", major=MAJORS[subjects[0]])
            return call("search_similar_majors", interests=interests or question)
        return AIMessage(content="Try a specific major, college tuition or acceptance rate in demo chat.")
