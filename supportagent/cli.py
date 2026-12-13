"""python -m supportagent.cli "How long do I have to return shoes?"   (add --mode gemini for the real LLM)"""
import argparse
import json

from .factory import build_agent


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="?")
    ap.add_argument("--mode", choices=["extractive", "gemini"], default="extractive")
    ap.add_argument("--debug", action="store_true", help="print the trace as JSON")
    a = ap.parse_args(argv)
    agent = build_agent(a.mode)
    qs = [a.question] if a.question else None
    while True:
        q = qs.pop(0) if qs else (input("you> ").strip() if a.question is None else None)
        if not q:
            break
        r = agent.respond(q)
        print(r.text)
        if a.debug:
            print(json.dumps({k: v for k, v in r.__dict__.items() if k != "text"}, indent=1, default=str))
        if a.question:
            break


if __name__ == "__main__":
    main()
