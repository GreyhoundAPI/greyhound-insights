"""
Minimal example: ask a natural-language question about greyhound racing data.

    export GREYHOUNDAPI_KEY=gapi_...
    export OPENAI_API_KEY=sk-...
    python examples/ask.py "which trainer had the most winners at Romford last month?"
"""
import sys

from greyhound_insights import GreyhoundInsights, OpenAIProvider

question = " ".join(sys.argv[1:]) or "Show me the most recent completed races and their winners."

gi = GreyhoundInsights(OpenAIProvider(model="gpt-4o-mini"))  # reads GREYHOUNDAPI_KEY + OPENAI_API_KEY
result = gi.ask(question)

print(result.answer)
print("\n--- data the answer used ---")
for step in result.steps:
    print(f"  {step['tool']} {step['arguments']}" + ("" if step["ok"] else "  (error)"))
print("\n" + result.disclaimer)
