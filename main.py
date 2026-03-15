from __future__ import annotations

import argparse
from pathlib import Path

from agent.core import DEFAULT_OPENAI_MODEL, StarterAgent


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run a starter OpenAI agent in your terminal.")
    parser.add_argument(
        "--model",
        default=None,
        help=f"Model to use. Defaults to {DEFAULT_OPENAI_MODEL} for OpenAI or the Groq default when GROQ_API_KEY is set.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    agent = StarterAgent(workspace_root=Path.cwd(), model=args.model)

    print(
        f"Starter agent ready in {Path.cwd()} using {agent.provider_name} ({agent.model}). "
        "Type 'exit' to quit."
    )
    while True:
        try:
            user_input = input("\nYou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            break

        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit"}:
            print("Bye.")
            break

        reply = agent.ask(user_input)
        print(f"\nAgent> {reply}")


if __name__ == "__main__":
    main()
