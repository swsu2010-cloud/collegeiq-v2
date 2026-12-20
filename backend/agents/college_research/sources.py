"""Official undergraduate CS sources keyed by campus and topic."""
from pathlib import Path

CIP = "11.0701"
CACHE = Path(__file__).resolve().parents[2] / "data" / "stanford-cs"  # existing pilot cache
SCHOOLS = {
    "stanford": (243744, "Stanford"),
    "berkeley": (110635, "UC Berkeley"),
    "ucla": (110662, "UCLA"),
    "purdue": (243780, "Purdue"),
    "asu": (104151, "Arizona State University"),
}
PAGES = {
    "stanford": {
        "requirements": "https://www.cs.stanford.edu/bs-degree-requirements",
        "research": "https://www.cs.stanford.edu/bachelors/research-opportunities",
        "independent-study": "https://www.cs.stanford.edu/research/independent-study-research",
        "honors": "https://www.cs.stanford.edu/bs-requirements-honors-program",
    },
    "berkeley": {
        "requirements": "https://eecs.berkeley.edu/academics/undergraduate/cs-ba/",
        "research": "https://eecs.berkeley.edu/resources/undergrads/undergraduate-research/",
    },
    "ucla": {
        "requirements": "https://www.cs.ucla.edu/undergraduate-requirements/",
        "engineering-research": "https://www.seasoasa.ucla.edu/urp/",
    },
    "purdue": {
        "requirements": "https://www.cs.purdue.edu/undergraduate/curriculum/bachelor.html",
        "research": "https://www.cs.purdue.edu/undergraduate/undergraduate-research.html",
    },
    "asu": {
        "requirements": "https://scai.engineering.asu.edu/computer-science-bs/degree-requirements/",
        "research": "https://students.engineering.asu.edu/furi/about/",
    },
}


def html_path(school, topic):
    key = topic if school == "stanford" else f"{school}-cs-{topic}"
    return CACHE / f"{key}.html"


def program_registry():
    import json
    from agents.majors import MAJORS

    codes = {name: code for code, name in MAJORS.items()}
    data = json.loads(Path(__file__).with_name("programs.json").read_text())
    return {school: {codes[name]: page for name, page in pages.items()}
            for school, pages in data.items()}


PROGRAMS = program_registry()


def resolve_major(value):
    from agents.majors import MAJORS

    name = value.strip().casefold()
    for code, label in MAJORS.items():
        if name in (code, label.casefold()):
            return code
    if name == "cs":
        return CIP
    raise ValueError("Use a pilot discipline: " + ", ".join(MAJORS.values()))


def program_id(school, code):
    return f"{school}-major-{code}"
