from typing import Literal, get_args

from agents.college_recommendation.schemas import Preferences


ProfileField = Literal["interests", "academic_preferences", "budget", "residency", "preferred_states"]
PROFILE_ORDER = get_args(ProfileField)


def next_profile_field(profile):
    """Zero is a valid budget. Other empty values still need a preference."""
    for key in PROFILE_ORDER:
        if profile.get(key) is None or profile[key] in ("", []):
            return key
    return None


class Changes(Preferences):
    """Only changed fields. Omit unchanged keys. Explicit null clears a field."""
    interests: str | None = None


def update(current, changes):
    result = dict(current)
    for key, value in changes.model_dump(exclude_unset=True).items():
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
            return "What would you most like to try in college — building projects, doing research, or an internship?"
        return "How would you like to learn in college — through hands-on projects, research, internships, or something else?"
    if field == "budget":
        return "What yearly budget should I use for tuition and fees, before housing?"
    if field == "residency":
        return "Which state do you live in? That helps me compare in-state and out-of-state tuition."
    return "Which states would you like to study in?"
