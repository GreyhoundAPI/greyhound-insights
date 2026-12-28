"""
Command line for greyhound-insights.

    python -m greyhound_insights ask "which trainer had the most winners at Romford last month?"
    python -m greyhound_insights ask "how does trap 1 do at Nottingham over 500m?" \
        --provider anthropic --model claude-haiku-5-5 --trace
    python -m greyhound_insights tools

Set GREYHOUNDAPI_KEY plus the provider key (OPENAI_API_KEY or ANTHROPIC_API_KEY).
JSON goes to stdout; the disclaimer and any trace go to stderr.
"""
from __future__ import annotations

import argparse
import json
import sys

from .core import GreyhoundInsights, InsightsError
from .providers import OpenAIProvider, AnthropicProvider, ProviderError
from .tools import default_registry


def _make_provider(name: str, model):
    if name == "openai":
        return OpenAIProvider(model=model or "gpt-4o-mini")
    if name == "anthropic":
        return AnthropicProvider(model=model or "claude-haiku-5-5")
    raise InsightsError("unknown provider: {}".format(name))


def _choices(parser, first: bool) -> None:
    """The model choices, before the command or after it. After it they only count when they are given."""
    parser.add_argument("--provider", choices=["openai", "anthropic"], default="openai" if first else argparse.SUPPRESS,
                        help="LLM provider (default openai)")
    parser.add_argument("--model", default=None if first else argparse.SUPPRESS,
                        help="model name (default depends on provider)")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="greyhound-insights",
        description="Ask natural-language questions about greyhound racing data (grounded in GreyhoundAPI).")
    _choices(parser, first=True)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ask = sub.add_parser("ask", help="ask a question")
    p_ask.add_argument("question")
    _choices(p_ask, first=False)
    p_ask.add_argument("--max-steps", type=int, default=6, help="max tool-calling rounds (default 6)")
    p_ask.add_argument("--trace", action="store_true", help="print the tools the model called (to stderr)")
    p_ask.add_argument("--json", action="store_true", help="print the full result as JSON")

    sub.add_parser("tools", help="list the data tools the analyst can use")

    args = parser.parse_args(argv)

    try:
        if args.cmd == "tools":
            for t in default_registry().describe():
                print("{:<18} {}".format(t["name"], t["description"]))
            return 0

        gi = GreyhoundInsights(_make_provider(args.provider, args.model), max_steps=args.max_steps)
        result = gi.ask(args.question)

        if args.json:
            print(json.dumps({
                "question": result.question,
                "answer": result.answer,
                "steps": result.steps,
                "model": result.model,
            }, indent=2, ensure_ascii=False))
        else:
            print(result.answer)

        if args.trace and result.steps:
            print("\ntools called:", file=sys.stderr)
            for s in result.steps:
                print("  {} {}{}".format(s["tool"], json.dumps(s["arguments"]),
                                          "" if s["ok"] else "  (error)"), file=sys.stderr)
        print("\n" + result.disclaimer, file=sys.stderr)
        return 0
    except (ProviderError, InsightsError, ValueError) as exc:
        print("error: " + str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
