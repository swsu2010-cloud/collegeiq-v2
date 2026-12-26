"""Sanitize before either sink. Never stringify arbitrary clients or exceptions."""
import json
import re
from datetime import date
from decimal import Decimal

MASK = "[redacted]"
PRIVATE = re.compile(
    r"api[_-]?key|authorization|password|secret|database_url|access_token|cookie|"
    r"reasoning|thinking|chain_of_thought|email|phone|student_name|full_name|address|"
    r"budget|residency|preferred_states|over_budget_usd", re.I)
THINK = re.compile(r"<(think|thinking|reasoning)\b[^>]*>.*?(?:</\1>|$)", re.I | re.S)
SECRETS = re.compile(
    r"\b(?:postgres(?:ql)?(?:\+\w+)?|mysql)://\S+|\bhttps?://[^/\s]+@\S+|"
    r"\b(?:authorization\s*[:=]\s*)?bearer\s+\S+|\bsk-[\w-]+|"
    r"\b[\w.-]*(?:api[_-]?key|password|secret|token)\s*[:=]\s*[^\s,]+|"
    r"[\w.+-]+@[\w.-]+|(?<!\w)\+?\d[\d .()-]{8,}\d\b|"
    r"(?:\$|USD\s*)\s*\d[\d,.]*[kK]?|\b\d[\d,]*[kK]\b|"
    r"\b(?:my name is|call me|i live (?:at|in)|my budget is)\s+[^.!?\n]+|"
    r"\b(?:my budget|budget of|budget is|budget:)\s*\d[\d,]*|"
    r"\bCurrent state of residence:.*|\b\w+ as your home state\b|"
    r"\bprioritize colleges in [^.\n]+", re.I)

# Preserve recognizable search terms in previews without printing arbitrary
# student names, contact info, free-form goals, addresses or bare dollar amounts.
TERMS = set("""
i like love enjoy coding robotics math biology business psychology politics design
computer science electrical mechanical engineering data political economics
mathematics administration software projects hands on research internship internships
what is are was how much does cost for the a an and at in my find me show top
majors major compare colleges college university stanford berkeley ucla uc asu
purdue cs acceptance rate admission admissions fall tuition fees courses degree
requirements program programs undergraduate opportunities interests can study
instruct retrieve query high school student given most relevant descriptions
passages answering question favorite interests programming software activities
""".split())


def student_text(value, full):
    text = SECRETS.sub(MASK, THINK.sub("", value))
    if full:
        return text
    def mask(match):
        word = match.group()
        return word if word.lower() in TERMS or word in {"2023", "s"} else "…"
    preview = re.sub(r"\w+", mask, text[:300])
    return re.sub(r"…(?: …)+", "…", preview)


def clean(value, full=False, key="", depth=0):
    if key == "reasoning_effort" and value in ("low", "high"):
        return value
    if depth > 16 or PRIVATE.search(key):
        return MASK
    if isinstance(value, dict):
        return {SECRETS.sub(MASK, str(k)): clean(v, full, str(k), depth + 1)
                for k, v in value.items() if isinstance(k, (str, int))}
    if isinstance(value, (list, tuple)):
        items = value if full or key == "preview" else value[:10]
        result = [clean(item, full, key, depth + 1) for item in items]
        if len(value) > len(items):
            result.append(f"… {len(value)-len(items)} more")
        return result
    if isinstance(value, str):
        # Never expand arbitrary JSON supplied by a student into trusted fields.
        if key in {"result", "answer"} and value.lstrip().startswith(("{", "[")):
            try:
                return clean(json.loads(value), full, key, depth + 1)
            except (ValueError, RecursionError):
                pass
        if key in {"student", "message", "question", "interests", "academic_preferences",
                   "history", "embedding_input", "picks"}:
            return student_text(value, full)
        text = SECRETS.sub(MASK, THINK.sub("", value))
        if key in {"source_url", "website"}:
            text = text.partition("?")[0].partition("#")[0]
        limit = 500 if key in {"system", "sql"} else 240
        return text if full or len(text) <= limit else text[:limit] + "…"
    if isinstance(value, (date, Decimal)):
        return str(value)
    if value is None or type(value) in (int, float, bool):
        return value
    return MASK
