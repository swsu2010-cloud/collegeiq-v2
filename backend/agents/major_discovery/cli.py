import argparse
import json

from openai import OpenAIError
from sqlalchemy.exc import SQLAlchemyError

from database.connection import connect
from observability.tracer import request
from .agent import MajorDiscoveryAgent
from .tools import details, search
from .local import match


def main():
    parser = argparse.ArgumentParser(description="CollegeIQ major discovery")
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--details", help="Offline profile by major name or CIP code")
    actions.add_argument("--compare", nargs=2, help="Offline comparison of two majors")
    actions.add_argument("--local-match", help="Rank majors locally without Supabase or chat")
    actions.add_argument("--match", help="Rank majors using a local Ollama embedding and Supabase")
    actions.add_argument("--chat", action="store_true", help="Use configured chat model and tools")
    args = parser.parse_args()
    try:
        if args.chat:
            agent = MajorDiscoveryAgent()
            try:
                while True:
                    message = input("Major discovery (/quit or /reset) > ").strip()
                    if message == "/quit":
                        break
                    if message == "/reset":
                        agent.reset()
                    elif message:
                        print(agent.ask(message))
            finally:
                agent.close()
            return
        if args.local_match is not None:
            with request("major_discovery.local"):
                result = match(args.local_match)
        elif args.match is not None:
            engine = connect()
            try:
                with request("major_discovery.cli"):
                    result = search(engine, args.match)
            finally:
                engine.dispose()
        else:
            with request("major_discovery.catalog"):
                result = [details(m) for m in args.compare] if args.compare else details(args.details)
        print(json.dumps(result, indent=2))
    except (KeyboardInterrupt, EOFError):
        print()
    except ValueError as error:
        parser.error(str(error))
    except OpenAIError as error:
        parser.error(f"Model request failed ({type(error).__name__}). Check API access and credits.")
    except SQLAlchemyError:
        parser.error("Check database connectivity, migration 004 and reader privileges.")


if __name__ == "__main__":
    main()
