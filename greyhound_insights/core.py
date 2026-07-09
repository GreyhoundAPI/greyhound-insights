"""
greyhound-insights core: a grounded, tool-using analyst over GreyhoundAPI.

``GreyhoundInsights.ask(question)`` runs a short agent loop — the model chooses
API tools, the SDK fetches real racing data, the results feed back — then returns
a plain-English answer grounded in that data, plus the tool trace. It never
invents figures; if the data isn't there, it says so.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .providers import Provider
from .tools import ToolRegistry, default_registry

try:  # optional at import time so the loop stays testable with an injected client
    from greyhoundapi import GreyhoundAPI
except Exception:  # pragma: no cover - only hit when the SDK isn't installed
    GreyhoundAPI = None


DISCLAIMER = (
    "greyhound-insights answers questions from GreyhoundAPI data using an LLM. "
    "Answers may be wrong or incomplete and should be checked against the "
    "underlying data. It is not betting advice."
)

_SYSTEM = (
    "You are a data analyst for greyhound racing, working over the GreyhoundAPI. "
    "Answer the user's question using ONLY data returned by the tools — never invent "
    "races, dogs, trainers, prices, times or results. Work step by step: decide which "
    "tools to call, call them (you may call several, and call more after seeing results — "
    "for example find_trainer then trainer_results, or list_tracks then track_stats), then "
    "give a clear, concise answer that cites the concrete figures and names you used. If the "
    "needed data isn't available — a tool returns an error, or the record is outside the "
    "sandbox — say so plainly instead of guessing. A free sandbox key exposes only roughly "
    "the last month of data on a few tracks (romford, nottingham, sandown-park-au); if a "
    "question needs more than that, say it's outside the sandbox. Prefer exact numbers over "
    "vague claims and keep the answer tight. This is research and education, not betting advice."
)


class InsightsError(Exception):
    pass


@dataclass
class Insight:
    question: str
    answer: str
    steps: List[Dict[str, Any]] = field(default_factory=list)
    model: str = ""
    disclaimer: str = DISCLAIMER


class GreyhoundInsights:
    """Ask natural-language questions about greyhound racing, grounded in real data."""

    def __init__(self, provider: Provider, *, api_key: Optional[str] = None, client: Any = None,
                 timeout: float = 30.0, max_steps: int = 6, registry: Optional[ToolRegistry] = None):
        if provider is None:
            raise InsightsError("GreyhoundInsights: a `provider` is required, e.g. OpenAIProvider(model='gpt-4o-mini').")
        self.provider = provider
        self.registry = registry or default_registry()
        self.max_steps = max(1, int(max_steps))
        if client is not None:
            self.data = client
        else:
            key = api_key or os.environ.get("GREYHOUNDAPI_KEY", "")
            if not key:
                raise InsightsError("GreyhoundInsights: set GREYHOUNDAPI_KEY, or pass api_key= or client=.")
            if GreyhoundAPI is None:
                raise InsightsError("GreyhoundInsights: the 'greyhoundapi' package isn't installed (pip install greyhoundapi).")
            self.data = GreyhoundAPI(key, timeout=timeout)

    def _model(self) -> str:
        return getattr(self.provider, "model", None) or getattr(self.provider, "name", "model")

    def ask(self, question: str, *, temperature: float = 0.1, max_tokens: int = 1024) -> Insight:
        tools = self.registry.schemas()
        messages: List[dict] = [{"role": "user", "content": str(question)}]
        steps: List[Dict[str, Any]] = []

        for _ in range(self.max_steps):
            turn = self.provider.run(_SYSTEM, messages, tools, temperature=temperature, max_tokens=max_tokens)
            if not turn.tool_calls:
                return Insight(question=str(question), answer=(turn.text or "").strip(),
                               steps=steps, model=self._model())
            messages.append({"role": "assistant", "content": turn.text, "tool_calls": turn.tool_calls})
            for tc in turn.tool_calls:
                result = self.registry.execute(tc.name, tc.arguments, self.data)
                steps.append({"tool": tc.name, "arguments": tc.arguments,
                              "ok": not result.lstrip().startswith('{"error"')})
                messages.append({"role": "tool", "tool_call_id": tc.id, "name": tc.name, "content": result})

        # Out of tool budget: force a final answer with no more tools.
        final = self.provider.run(
            _SYSTEM + " You have gathered enough now; give your best answer and do not call more tools.",
            messages, [], temperature=temperature, max_tokens=max_tokens)
        return Insight(question=str(question),
                       answer=(final.text or "I couldn't resolve that from the available data.").strip(),
                       steps=steps, model=self._model())
