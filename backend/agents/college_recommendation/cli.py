"""Read-only ranking with local embeddings. No chat API calls."""
import argparse
import json
from pydantic import ValidationError
from database.connection import connect
from observability.tracer import request
from .schemas import Preferences
from .tools.ranking import recommend


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("interests")
    parser.add_argument("--academic-preferences")
    parser.add_argument("--residency")
    parser.add_argument("--preferred-state", dest="preferred_states", action="append", default=[])
    parser.add_argument("--budget", type=int, help="Annual tuition and fees target in USD")
    try:
        profile = Preferences(**vars(parser.parse_args()))
    except ValidationError as error:
        parser.error(error.errors()[0]["msg"])
    engine = connect()
    try:
        with request("college_recommendation.cli"):
            print(json.dumps(recommend(engine, profile), indent=2))
    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
