"""Terminal chat, mostly for debugging. `--trace` prints the graph steps."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.agent import ResumeAgent  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", action="store_true")
    ap.add_argument("-q", "--question", help="ask one question and exit")
    args = ap.parse_args()

    agent = ResumeAgent.from_settings()
    print(f"Chatting with {agent.resume.name}'s resume "
          f"(llm: {type(agent.llm).__name__ if agent.llm else 'none'}). Ctrl-D to quit.\n")
    history: list[tuple[str, str]] = []
    questions = [args.question] if args.question else None
    while True:
        try:
            q = questions.pop() if questions else (None if questions is not None else input("you> ").strip())
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if q is None:
            break
        if not q:
            continue
        r = agent.ask(q, history)
        history += [("user", q), ("assistant", r["answer"])]
        print(f"\nbot> {r['answer']}\n")
        if args.trace:
            for t in r["trace"]:
                print(f"     · {t}")
            print()


if __name__ == "__main__":
    main()
