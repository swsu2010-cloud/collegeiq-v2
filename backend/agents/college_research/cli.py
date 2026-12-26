import argparse
import json
from database.connection import connect
from observability.tracer import request
from .tools.search import search
from .sources import SCHOOLS


def main():
    parser = argparse.ArgumentParser(description="Search undergraduate program sources")
    parser.add_argument("question")
    parser.add_argument("--school", choices=SCHOOLS, action="append", help="Repeat to compare schools")
    parser.add_argument("--major", help="Discipline name or CIP code (default Computer Science)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--supabase", action="store_true", help="Read the uploaded index")
    mode.add_argument("--chat", action="store_true", help="Use the configured chat API and Supabase")
    args = parser.parse_args()
    if args.chat:
        if args.school or args.major:
            parser.error("For chat, include schools and majors in your question.")
        from .agent import CollegeResearchAgent
        agent = CollegeResearchAgent()
        try:
            print(agent.ask(args.question))
        finally:
            agent.close()
        return
    engine = connect() if args.supabase else None
    try:
        with request("college_research.cli"):
            results = search(args.question, engine, schools=args.school, major=args.major or "Computer Science")
            print(json.dumps(results, indent=2, default=str))
    finally:
        if engine is not None:
            engine.dispose()


if __name__ == "__main__":
    main()
