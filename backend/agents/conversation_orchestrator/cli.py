import argparse
from .agent import ConversationOrchestrator


def main():
    parser = argparse.ArgumentParser(description="Interactive CollegeIQ chat using the configured chat API.")
    parser.add_argument("--chat", action="store_true", required=True, help="Enable API calls that may incur charges")
    parser.parse_args()
    agent = ConversationOrchestrator()
    try:
        print("Enter /reset to clear this session or /quit to exit.")
        while True:
            message = input("You > ").strip()
            if message == "/quit":
                break
            if message == "/reset":
                agent.reset()
                print("Session cleared.")
            elif message:
                print("CollegeIQ >", agent.ask(message))
    except (EOFError, KeyboardInterrupt):
        pass
    finally:
        agent.close()


if __name__ == "__main__":
    main()
