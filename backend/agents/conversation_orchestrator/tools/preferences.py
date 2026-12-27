import re
from typing import Literal, get_args

from agents.college_recommendation.schemas import Preferences
from agents.states import STATE_NAMES, STATES


ProfileField = Literal["interests", "academic_preferences", "budget", "residency", "preferred_states"]
PROFILE_ORDER = get_args(ProfileField)
CLARIFICATIONS = {
    "interests": "Which subjects or activities do you enjoy?",
    "academic_preferences": "Would you prefer projects, research, or an internship?",
    "budget": "What yearly tuition and fees budget should I use in whole dollars?",
    "residency": "Which US state do you currently live in?",
    "preferred_states": "Which US states would you like to study in?",
}

_BUDGET = re.compile(r"\$?\s*(-?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+))\s*([kK]?)")
_STATE_SEPARATOR = re.compile(r"\s*,\s*(?:and\s+)?|\s+and\s+|\s*&\s*", re.I)
_NON_ANSWER = re.compile(
    r"(?:please |can (?:i|we) |let's )?skip(?: (?:it|this|that|this question))?(?: for now| please)?"
    r"|pass|maybe later|not (?:now|yet)|no preference|undecided|unsure"
    r"|(?:(?:i'm|i am) )?not sure(?: yet)?|(?:i )?(?:don't|do not) know(?: yet)?"
    r"|i (?:don't|do not) want to (?:say|answer|share)"
    r"|(?:(?:i|i'd|i would) )?(?:prefer|rather) not(?: to)? (?:say|answer|share)"
)


def is_non_answer(text):
    """Match standalone replies only. Mixed questions still need routing."""
    normalized = " ".join(text.casefold().replace("’", "'").split()).rstrip(".!?")
    return bool(_NON_ANSWER.fullmatch(normalized))


def next_profile_field(profile):
    """Zero is a valid budget. Other empty values still need a preference."""
    for key in PROFILE_ORDER:
        if profile.get(key) is None or profile[key] in ("", []):
            return key
    return None


class Changes(Preferences):
    """Only changed fields. Omit unchanged keys. Explicit null clears a field."""
    interests: str | None = None


def profile_pick(state):
    """Parse only complete answers to the last displayed profile question."""
    history = state.get("history")
    profile = state.get("profile", {})
    if not history:
        return None
    previous = history[-1][1].rstrip().removesuffix("**")
    suggestion = state.get("follow_up")
    # A correction can concern a field other than the next missing one.
    if suggestion and previous == CLARIFICATIONS.get(suggestion["field"]):
        field = suggestion["field"]
    else:
        field = next_profile_field(profile)
        if not field or not previous.endswith(next_profile_question(profile, suggestion)):
            return None
    if field == "interests":
        return None

    answer = state["message"].strip()
    if field == "academic_preferences":
        if answer.casefold() in {"research", "hands-on projects", "internships", "lab research", "fieldwork"}:
            return {field: answer}
    elif field == "budget":
        if match := _BUDGET.fullmatch(answer):
            amount = int(match[1].replace(",", "")) * (1000 if match[2] else 1)
            return {field: amount}
    elif field in ("residency", "preferred_states"):
        parts = _STATE_SEPARATOR.split(" ".join(answer.split()))
        # Never extract just the recognized portion of a free-form request.
        # A code-shaped typo such as XX goes through the normal validator.
        if all(part.casefold() in STATE_NAMES or part.upper() in STATES
               or re.fullmatch(r"[A-Z]{2}", part) for part in parts):
            return {field: answer if field == "residency" else parts}
    return None


def update(current, changes):
    result = dict(current)
    for key, value in changes.model_dump(exclude_unset=True).items():
        if key in {"interests", "academic_preferences"} and value and is_non_answer(value):
            continue
        if value is None or value == []:
            result.pop(key, None)
        else:
            result[key] = value
    return Changes.model_validate(result).model_dump(exclude_unset=True)


def next_profile_question(profile, suggestion=None):
    """Ask about one missing preference, using only facts the student provided."""
    field = next_profile_field(profile)
    if field is None:
        return None
    if suggestion and suggestion["field"] == field:
        return suggestion["text"]
    if field == "interests":
        return "Which subjects or activities do you enjoy most?"
    if field == "academic_preferences":
        interests = profile["interests"].lower()
        if any(topic in interests for topic in ("coding", "robot", "programming", "engineering")):
            return "Would you prefer building projects, research, or an internship?"
        return "How would you like to learn in college?"
    if field == "budget":
        return "What’s your yearly budget for tuition and fees?"
    if field == "residency":
        return "Which state do you live in?"
    return "Which states would you like to study in?"
