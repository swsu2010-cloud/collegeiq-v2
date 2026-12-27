"""Compact display and editable reply suggestions. No model calls."""
import re


INTERESTS = ["Coding", "Robotics", "Math", "Biology", "Business", "Psychology", "Politics", "Design"]


def inline_reply(answer, *, highlight=True):
    """Keep the original transcript intact. Emphasize only the last question sentence."""
    line = " ".join(answer.split())
    # Mask links for sentence detection only, keeping the original character offsets.
    masked = re.sub(r"https?://[^\s)]+", lambda m: "x" * len(m[0]), line)
    end = masked.rfind("?") + 1
    if not end:
        return line, ""
    start = max((m.end() for m in re.finditer(r"[.!?](?:\*\*)?\s+", masked[:end])), default=0)
    question = line[start:end].replace("**", "")
    tail = line[end:].removeprefix("**")
    emphasis = "**" if highlight else ""
    return f"{line[:start]}{emphasis}{question}{emphasis}{tail}", question


def reply_choices(question, field, schools, states):
    """Prefer a known profile field over guessing from a personalized question."""
    if not question:
        return []
    text = question.lower()
    if not field:
        if "in-state" in text and "out-of-state" in text:
            return ["In-state", "Out-of-state", "Compare both"]
        if "budget" in text or "afford" in text:
            field = "budget"
        elif re.search(r"\bstates?\b|where .*study|where .*live", text):
            field = "residency"
        elif re.search(r"which (?:college|school|campus|university)|what (?:college|school)", text):
            return list(schools)
        elif "tuition" in text and ("admission" in text or "acceptance" in text):
            return ["Tuition and fees", "Acceptance rate", "Both"]
        elif re.search(r"\b(internships?|projects?|research|fieldwork|labs?|like to learn|prefer to learn)\b", text):
            field = "academic_preferences"
        elif re.search(r"\b(activities|subjects?|interests?|enjoy)\b", text):
            field = "interests"
        elif "major" in text:
            return ["Computer Science", "Biology", "Business Administration", "Psychology"]
        elif re.match(r"(would|do|is|are|did|should|can)\b", text):
            return ["Yes", "No", "I'm not sure"]
        else:
            return ["Find a major", "Compare colleges"]
    if field == "interests":
        return INTERESTS
    if field == "budget":
        return ["$15,000", "$25,000", "$40,000", "$60,000"]
    if field in ("residency", "preferred_states"):
        return list(dict.fromkeys(states))
    if "lab" in text or "fieldwork" in text or "in the field" in text:
        return ["Lab research", "Fieldwork", "Internships"]
    return ["Hands-on projects", "Research", "Internships"]
