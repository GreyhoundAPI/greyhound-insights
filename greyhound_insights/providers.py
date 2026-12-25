"""
LLM provider adapters for greyhound-insights (tool-using / function-calling).

Every provider exposes ``run(system, messages, tools, ...) -> Turn`` over a
normalised transcript, so the agent loop in ``core`` stays provider-agnostic.
Built-in adapters for OpenAI (and OpenAI-compatible gateways) and Anthropic
(Claude) call each provider's HTTP API using only the standard library.

Keys are read from the environment by default:
    OpenAIProvider    -> OPENAI_API_KEY
    AnthropicProvider -> ANTHROPIC_API_KEY

Model names change over time, pass ``model=`` explicitly rather than trusting a
default you find here.
"""
from __future__ import annotations

import http.client
import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional


class ProviderError(Exception):
    """Raised when a provider request fails or returns an unexpected shape."""


@dataclass
class ToolCall:
    """A single tool the model asked to run."""
    id: str
    name: str
    arguments: Dict[str, Any]


@dataclass
class Turn:
    """One model turn: free text, tool calls, or both."""
    text: Optional[str] = None
    tool_calls: List[ToolCall] = field(default_factory=list)
    # The answer exactly as it came, for a service that wants it back whole on the next call.
    raw: Any = None


class Provider:
    """Base class. Implement ``run`` to add a provider."""

    name = "provider"

    def run(self, system: str, messages: List[dict], tools: List[dict],
            *, temperature: float = 0.1, max_tokens: int = 4096) -> Turn:
        raise NotImplementedError


def _without_refused(payload: dict, detail: str) -> Optional[dict]:
    """The same request without the setting a model has just refused, or None when it was about something else."""
    if "max_tokens" in payload and "max_completion_tokens" in detail:
        changed = {k: v for k, v in payload.items() if k != "max_tokens"}
        changed["max_completion_tokens"] = payload["max_tokens"]
        return changed
    if "temperature" in payload and "temperature" in detail:
        return {k: v for k, v in payload.items() if k != "temperature"}
    return None


def _post_json(url: str, headers: Dict[str, str], payload: dict, timeout: float) -> dict:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=body, method="POST")
    req.add_header("Content-Type", "application/json")
    for key, value in headers.items():
        req.add_header(key, value)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")
        # Newer models take no temperature, and some want the limit under another name. The answer says which.
        changed = _without_refused(payload, detail) if exc.code == 400 else None
        if changed is not None:
            return _post_json(url, headers, changed, timeout)
        raise ProviderError("HTTP {} from {}: {}".format(exc.code, url, detail[:400])) from None
    except (OSError, http.client.HTTPException) as exc:  # no connection, or one that stopped part way
        raise ProviderError("Request to {} failed: {}".format(url, getattr(exc, "reason", exc))) from None


class OpenAIProvider(Provider):
    """OpenAI Chat Completions with tools (also OpenAI-compatible gateways)."""

    name = "openai"

    def __init__(self, model: str, api_key: Optional[str] = None,
                 base_url: str = "https://api.openai.com/v1", timeout: float = 60.0):
        self.model = model
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        if not self.api_key:
            raise ProviderError("OpenAIProvider: set OPENAI_API_KEY or pass api_key=.")

    def run(self, system, messages, tools, *, temperature=0.1, max_tokens=4096):
        oai: List[dict] = [{"role": "system", "content": system}]
        for m in messages:
            role = m["role"]
            if role == "user":
                oai.append({"role": "user", "content": m["content"]})
            elif role == "assistant":
                msg: Dict[str, Any] = {"role": "assistant", "content": m.get("content") or None}
                if m.get("tool_calls"):
                    msg["tool_calls"] = [{
                        "id": tc.id, "type": "function",
                        "function": {"name": tc.name, "arguments": json.dumps(tc.arguments)},
                    } for tc in m["tool_calls"]]
                oai.append(msg)
            elif role == "tool":
                oai.append({"role": "tool", "tool_call_id": m["tool_call_id"], "content": m["content"]})
        payload: Dict[str, Any] = {"model": self.model, "temperature": temperature,
                                   "max_tokens": max_tokens, "messages": oai}
        if tools:
            payload["tools"] = [{"type": "function", "function": {
                "name": t["name"], "description": t["description"], "parameters": t["parameters"]}} for t in tools]
        data = _post_json(self.base_url + "/chat/completions",
                          {"Authorization": "Bearer " + self.api_key}, payload, self.timeout)
        try:
            msg = data["choices"][0]["message"]
        except (KeyError, IndexError, TypeError):
            raise ProviderError("OpenAIProvider: unexpected response shape.") from None
        calls: List[ToolCall] = []
        for tc in (msg.get("tool_calls") or []):
            fn = tc.get("function", {}) or {}
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except ValueError:
                args = {}
            calls.append(ToolCall(id=tc.get("id", ""), name=fn.get("name", ""),
                                  arguments=args if isinstance(args, dict) else {}))
        return Turn(text=msg.get("content"), tool_calls=calls)


class AnthropicProvider(Provider):
    """Anthropic Messages API (Claude) with tools."""

    name = "anthropic"

    def __init__(self, model: str, api_key: Optional[str] = None,
                 base_url: str = "https://api.anthropic.com/v1", timeout: float = 60.0,
                 anthropic_version: str = "2023-06-01"):
        self.model = model
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.version = anthropic_version
        self._tools: List[dict] = []
        if not self.api_key:
            raise ProviderError("AnthropicProvider: set ANTHROPIC_API_KEY or pass api_key=.")

    def run(self, system, messages, tools, *, temperature=0.1, max_tokens=4096):
        anth: List[dict] = []
        i = 0
        while i < len(messages):
            m = messages[i]
            role = m["role"]
            if role == "user":
                anth.append({"role": "user", "content": [{"type": "text", "text": m["content"]}]})
                i += 1
            elif role == "assistant":
                # A thinking model must be given its own blocks back unchanged.
                content: List[dict] = list(m.get("raw") or [])
                if not content:
                    if m.get("content"):
                        content.append({"type": "text", "text": m["content"]})
                    for tc in m.get("tool_calls", []):
                        content.append({"type": "tool_use", "id": tc.id, "name": tc.name, "input": tc.arguments})
                anth.append({"role": "assistant", "content": content})
                i += 1
            elif role == "tool":
                # Anthropic wants all tool results for a turn in one user message.
                results: List[dict] = []
                while i < len(messages) and messages[i]["role"] == "tool":
                    t = messages[i]
                    results.append({"type": "tool_result", "tool_use_id": t["tool_call_id"], "content": t["content"]})
                    i += 1
                anth.append({"role": "user", "content": results})
            else:
                i += 1
        payload: Dict[str, Any] = {"model": self.model, "max_tokens": max_tokens,
                                   "temperature": temperature, "system": system, "messages": anth}
        if tools:
            self._tools = [{"name": t["name"], "description": t["description"],
                            "input_schema": t["parameters"]} for t in tools]
            payload["tools"] = self._tools
        elif self._tools and any(m["role"] == "tool" for m in messages):
            # The tools must still be named once they have been used, even when no more may be called.
            payload["tools"], payload["tool_choice"] = self._tools, {"type": "none"}
        data = _post_json(self.base_url + "/messages",
                          {"x-api-key": self.api_key, "anthropic-version": self.version}, payload, self.timeout)
        blocks = data.get("content", []) or []
        texts: List[str] = []
        calls: List[ToolCall] = []
        for b in blocks:
            if not isinstance(b, dict):
                continue
            if b.get("type") == "text":
                texts.append(b.get("text", ""))
            elif b.get("type") == "tool_use":
                inp = b.get("input", {})
                calls.append(ToolCall(id=b.get("id", ""), name=b.get("name", ""),
                                      arguments=inp if isinstance(inp, dict) else {}))
        return Turn(text=("".join(texts) or None), tool_calls=calls, raw=blocks)


class CallableProvider(Provider):
    """Wrap ``fn(system, messages, tools) -> Turn``. Handy for tests or custom models."""

    name = "callable"

    def __init__(self, fn: Callable[[str, List[dict], List[dict]], Turn]):
        self._fn = fn
        self.model = "callable"

    def run(self, system, messages, tools, *, temperature=0.1, max_tokens=4096):
        return self._fn(system, messages, tools)
