"""Exercise school and discipline filters using local Ollama and optional Supabase."""
import argparse

from agents.college_research.sources import PROGRAMS, SCHOOLS
from agents.college_research.tools.search import search
from agents.majors import MAJORS
from database.connection import connect

CASES = [
    ("stanford", "Data Science", "Which courses cover computation?", "106a"),
    ("berkeley", "Political Science", "What is the subfield specialization requirement?", "subfield"),
    ("ucla", "Psychology", "What is the focus of this major?", "psychology major"),
    ("purdue", "Mechanical Engineering", "How do I apply at West Lafayette?", "west lafayette"),
    ("asu", "Biology", "Can I take an accelerated degree?", "accelerated"),
    ("ucla", "Data Science", "Which statistics course should transfer students take?", "introductory"),
]


def evaluate(engine=None):
    checked = 0
    for code in PROGRAMS["stanford"]:
        rows = search(f"What will I study in {MAJORS[code]}?", engine, major=code)
        for school, (_, label) in SCHOOLS.items():
            page = PROGRAMS[school][code]
            matches = [r for r in rows if r["college"] == label]
            if not matches or not all(
                r["source_url"] == page["url"] and r["discipline"] == MAJORS[code]
                and r["related_program"] == page.get("related") for r in matches
            ):
                raise ValueError(f"Incorrect program attribution for {school} {code}")
            checked += 1
    print("Program scopes verified:", checked)
    for school, major, question, term in CASES:
        rows = search(question, engine, schools=[school], major=major)
        rank = next((i for i, row in enumerate(rows, 1) if term in row["content"].lower()), None)
        print(school, major, "evidence rank", rank)
        if rank is None:
            raise ValueError(f"Missing evidence: {question}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--supabase", action="store_true")
    args = parser.parse_args()
    engine = connect() if args.supabase else None
    try:
        evaluate(engine)
    finally:
        if engine is not None:
            engine.dispose()
