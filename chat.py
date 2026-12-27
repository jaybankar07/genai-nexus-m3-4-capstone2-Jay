"""Interactive terminal chat: python chat.py --user <employee ID>"""
import argparse
import uuid

from agent import respond


def main() -> None:
    parser = argparse.ArgumentParser(description="Chat with the incident response agent.")
    parser.add_argument("--user", required=True, help="your employee ID, e.g. E1071")
    user = parser.parse_args().user
    session_id = f"chat-{uuid.uuid4().hex[:8]}"
    print(f"Session {session_id} as {user}. Type 'exit' to quit.")
    while True:
        try:
            message = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if message.lower() in ("exit", "quit"):
            break
        if message:
            print(f"\nagent> {respond(session_id, user, message)}")


if __name__ == "__main__":
    main()
