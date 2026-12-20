"""Check source + passage recall, including a balanced five-school comparison."""
import argparse
from agents.college_research.ingest import documents, prepare
from agents.college_research.sources import PAGES, SCHOOLS
from agents.college_research.tools.search import search
from database.connection import connect

CASES = [
    ("stanford", "requirements", "What are the grading rules for courses on the CS major program sheet?", "letter grade"),
    ("stanford", "research", "How can I find a professor to do undergraduate research with?", "office hours"),
    ("stanford", "independent-study", "What independent study course can I take for research credit?", "cs191"),
    ("stanford", "honors", "What are the eligibility requirements for the CS honors program?", "gpa"),
    ("berkeley", "requirements", "How do first-year students enter the CS BA?", "first-years"),
    ("berkeley", "research", "What is the research apprentice program?", "urap"),
    ("ucla", "requirements", "Where do undergraduate CS applicants apply?", "oasa"),
    ("ucla", "engineering-research", "What does the Undergraduate Research Program offer?", "urp"),
    ("purdue", "requirements", "How many core courses start the CS curriculum?", "six"),
    ("purdue", "research", "How do I get involved in undergraduate research?", "first step"),
    ("asu", "requirements", "What math is required for this degree?", "math intensive"),
    ("asu", "research", "What is the Fulton Undergraduate Research Initiative?", "furi"),
]


def evaluate(engine=None):
    failed = []
    for school, topic, q, phrase in CASES:
        hits = search(q, engine, schools=[school])
        position = next((i for i, h in enumerate(hits, 1)
                         if h["source_url"] == PAGES[school][topic] and phrase in h["content"].lower()), None)
        print(school, topic, "evidence rank", position)
        if position is None or any(h["college"] != SCHOOLS[school][1] for h in hits):
            failed.append((school, topic))
    hits = search("What undergraduate research opportunities are available?", engine)
    for school, (_, name) in SCHOOLS.items():
        group = [h for h in hits if h["college"] == name]
        print(name, [h["section"][:35] for h in group])
        if len(group) != 2 or not any("research" in h["content"].lower() for h in group):
            failed.append((school, "comparison"))
    if failed:
        raise SystemExit(f"Review evidence: {failed}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--supabase", action="store_true")
    args = parser.parse_args()
    if args.supabase:
        engine = connect()
        try:
            evaluate(engine)
        finally:
            engine.dispose()
    else:
        docs = prepare(list(documents()))
        print("Indexed", sum(len(d["chunks"]) for d in docs), "chunks")
        evaluate()
