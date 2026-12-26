import argparse
import json

from sqlalchemy.exc import SQLAlchemyError
from database.connection import connect
from observability.callbacks import callbacks
from observability.tracer import request
from .tools import build_tools

from openai import OpenAIError
from llm.provider import ProviderConfigError, provider_name

from .agent import CollegeDataAgent


def main():
    parser = argparse.ArgumentParser(description="Ask the CollegeIQ IPEDS agent a question")
    parser.add_argument("question", nargs="?")
    parser.add_argument("--tool", help="Run a read-only tool directly without an LLM")
    parser.add_argument("--args", default="{}", help="Tool arguments as a JSON object")
    args = parser.parse_args()
    if args.tool:
        if args.question:
            parser.error("Choose a question or a direct tool lookup.")
        try:
            engine = connect()
            try:
                tools = {tool.name: tool for tool in build_tools(engine)}
                if args.tool not in tools:
                    parser.error("Choose from " + ", ".join(tools))
                filters = json.loads(args.args)
                if not isinstance(filters, dict) or set(filters) - tools[args.tool].args.keys():
                    parser.error("Expected a JSON object with valid tool filters.")
                with request("college_data.cli"):
                    print(json.dumps(tools[args.tool].invoke(filters, config=callbacks()), indent=2))
            finally:
                engine.dispose()
        except SQLAlchemyError:
            parser.error("Database lookup failed. Check the reader connection.")
        except ValueError as exc:
            parser.error(str(exc))
        return
    try:
        agent = CollegeDataAgent()
    except ProviderConfigError as exc:
        parser.error(str(exc))
    except (ValueError, SQLAlchemyError):
        parser.error("Check DATABASE_URL, its reader role and SSL settings.")
    try:
        if args.question:
            print(agent.ask(args.question))
            return
        print(f"CollegeIQ | {provider_name()} | IPEDS 2023 | /reset clears this chat, /quit exits")
        while True:
            question = input("You > ").strip()
            if question == "/quit":
                break
            if question == "/reset":
                agent.reset()
                print("Chat cleared.")
            elif question:
                print(agent.ask(question))
    except (KeyboardInterrupt, EOFError):
        print()
    except OpenAIError as exc:
        status = getattr(exc, "status_code", None)
        if status == 401:
            parser.error(f"Check {provider_name().upper()}_API_KEY in backend/.env.")
        if provider_name() == "openrouter" and status == 429:
            parser.error("OpenRouter rate limit reached. Retry later or use --tool.")
        if exc.code in ("credit_balance_exhausted", "insufficient_quota"):
            parser.error(f"{provider_name()} API credits exhausted. Use --tool for a direct database lookup.")
        parser.error(f"Model request failed ({type(exc).__name__}). Check API access and billing.")
    finally:
        agent.close()


if __name__ == "__main__":
    main()
