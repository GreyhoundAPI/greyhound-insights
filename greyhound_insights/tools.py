"""
Tool registry for greyhound-insights.

Each tool wraps a GreyhoundAPI SDK endpoint with an LLM-facing JSON schema. The
agent picks tools; the registry executes them against the API and returns compact
JSON. Errors — including sandbox 403s — are returned as data the model can reason
about, never raised into the agent loop.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable, Dict, List


@dataclass
class Tool:
    name: str
    description: str
    parameters: Dict[str, Any]
    fn: Callable[..., Any]


def _obj(props: Dict[str, Any], required=None) -> Dict[str, Any]:
    return {"type": "object", "properties": props, "required": required or [], "additionalProperties": False}


_STR = {"type": "string"}
_INT = {"type": "integer"}


# ---- executors: each takes the SDK client + validated kwargs ----------------
def _list_races(client, region=None, date=None, status=None, limit=20):
    p: Dict[str, Any] = {"limit": min(int(limit or 20), 25)}
    if region: p["region"] = region
    if date: p["date"] = date
    if status: p["status"] = status
    return client.races(**p)


def _get_race(client, race_id):
    return client.race(race_id)


def _latest_results(client, region=None, limit=20):
    p: Dict[str, Any] = {"limit": min(int(limit or 20), 25)}
    if region: p["region"] = region
    return client.latest_results(**p)


def _find_dog(client, name, limit=10):
    return client.search_dogs(name=name, limit=min(int(limit or 10), 15))


def _get_dog(client, dog_id):
    return client.dog(dog_id)


def _dog_form(client, dog_id, limit=6):
    return client.dog_form(dog_id, limit=min(int(limit or 6), 12))


def _dog_h2h(client, dog_id, rival_id):
    return client.dog_head_to_head(dog_id, rival_id)


def _find_trainer(client, name, limit=10):
    return client.search_trainers(name=name, limit=min(int(limit or 10), 15))


def _trainer_results(client, trainer_id, limit=20):
    return client.trainer_results(trainer_id, limit=min(int(limit or 20), 25))


def _list_tracks(client, region=None):
    p: Dict[str, Any] = {}
    if region: p["region"] = region
    return client.tracks(**p)


def _get_track(client, track_id):
    return client.track(track_id)


def _track_races(client, track_id, status=None, date=None, limit=20):
    p: Dict[str, Any] = {"limit": min(int(limit or 20), 25)}
    if status: p["status"] = status
    if date: p["date"] = date
    return client.track_races(track_id, **p)


def _track_stats(client, track_id):
    return client.track_stats(track_id)


def _reference(client):
    return client.reference()


def default_tools() -> List[Tool]:
    return [
        Tool("list_races",
             "List races, optionally filtered by region (GB or AU), date (YYYY-MM-DD) or status (scheduled, complete). Returns race_id, track, grade, distance and status.",
             _obj({"region": {**_STR, "description": "GB or AU"},
                   "date": {**_STR, "description": "YYYY-MM-DD"},
                   "status": {**_STR, "description": "scheduled | complete | off | results_pending"},
                   "limit": {**_INT, "description": "max rows (default 20)"}}), _list_races),
        Tool("get_race",
             "Full detail for one race: every runner (trap, dog, trainer, price), grade, distance, and the finishing order if the race is complete.",
             _obj({"race_id": {**_INT, "description": "the race_id"}}, ["race_id"]), _get_race),
        Tool("latest_results",
             "The most recent completed races with their results. Good for 'recent winners' questions.",
             _obj({"region": {**_STR, "description": "GB or AU"},
                   "limit": {**_INT, "description": "max rows (default 20)"}}), _latest_results),
        Tool("find_dog",
             "Find a dog by name. Returns candidate dogs with their dog_id — call this before get_dog or dog_form.",
             _obj({"name": {**_STR, "description": "dog name or part of it"}, "limit": _INT}, ["name"]), _find_dog),
        Tool("get_dog",
             "A dog's profile: sex, age, sire, dam, trainer and career summary.",
             _obj({"dog_id": _INT}, ["dog_id"]), _get_dog),
        Tool("dog_form",
             "A dog's recent completed runs (form): finishing position, time, track, grade and distance per run.",
             _obj({"dog_id": _INT, "limit": {**_INT, "description": "runs to return (default 6)"}}, ["dog_id"]), _dog_form),
        Tool("dog_head_to_head",
             "Races two dogs have both run in, and how they finished relative to each other.",
             _obj({"dog_id": _INT, "rival_id": _INT}, ["dog_id", "rival_id"]), _dog_h2h),
        Tool("find_trainer",
             "Find a trainer by name. Returns candidates with trainer_id — call this before trainer_results.",
             _obj({"name": _STR, "limit": _INT}, ["name"]), _find_trainer),
        Tool("trainer_results",
             "A trainer's recent runners and results (their dogs' recent finishing positions).",
             _obj({"trainer_id": _INT, "limit": _INT}, ["trainer_id"]), _trainer_results),
        Tool("list_tracks",
             "All tracks with track_id, region and slug. Use to resolve a track name to a track_id.",
             _obj({"region": {**_STR, "description": "GB or AU"}}), _list_tracks),
        Tool("get_track",
             "Detail for one track.",
             _obj({"track_id": _INT}, ["track_id"]), _get_track),
        Tool("track_races",
             "Races at a given track, optionally filtered by status or date.",
             _obj({"track_id": _INT, "status": _STR, "date": _STR, "limit": _INT}, ["track_id"]), _track_races),
        Tool("track_stats",
             "Aggregate statistics for a track (e.g. performance by trap and distance).",
             _obj({"track_id": _INT}, ["track_id"]), _track_stats),
        Tool("reference",
             "Reference metadata: regions, race statuses, grade codes and trap colours.",
             _obj({}), _reference),
    ]


def _compact(obj: Any, max_items: int = 15, max_chars: int = 4000) -> str:
    """Trim an API envelope to a token-friendly JSON string for the model."""
    data = obj.get("data") if isinstance(obj, dict) else obj
    meta = obj.get("meta") if isinstance(obj, dict) else None
    if isinstance(data, list):
        total = len(data)
        shown = data[:max_items]
        out: Dict[str, Any] = {"data": shown}
        if total > len(shown):
            out["note"] = "{} more not shown; use filters or 'limit'.".format(total - len(shown))
        if isinstance(meta, dict) and meta.get("next_cursor"):
            out["next_cursor"] = meta["next_cursor"]
    else:
        out = {"data": data}
    s = json.dumps(out, default=str)
    if len(s) > max_chars and isinstance(out.get("data"), list) and out["data"]:
        keep = max(1, int(len(out["data"]) * max_chars / max(len(s), 1)))
        out["data"] = out["data"][:keep]
        out["note"] = "truncated to fit — ask a narrower question or set 'limit'."
        s = json.dumps(out, default=str)
    return s[:max_chars]


class ToolRegistry:
    def __init__(self, tools: List[Tool]):
        self._tools = tools
        self._by_name = {t.name: t for t in tools}

    def schemas(self) -> List[dict]:
        return [{"name": t.name, "description": t.description, "parameters": t.parameters} for t in self._tools]

    def names(self) -> List[str]:
        return list(self._by_name.keys())

    def describe(self) -> List[dict]:
        return [{"name": t.name, "description": t.description} for t in self._tools]

    def execute(self, name: str, arguments: Dict[str, Any], client: Any) -> str:
        tool = self._by_name.get(name)
        if tool is None:
            return json.dumps({"error": "unknown tool '{}'".format(name)})
        args = arguments if isinstance(arguments, dict) else {}
        try:
            result = tool.fn(client, **args)
        except TypeError as exc:
            return json.dumps({"error": "bad arguments for {}: {}".format(name, exc)})
        except Exception as exc:  # includes the SDK's HTTP/API errors — surface, don't crash the loop
            status = getattr(exc, "status", None)
            payload = {"error": "{}{}".format((str(status) + " ") if status else "", str(exc))}
            if status == 403:
                payload["hint"] = ("Sandbox keys only expose ~the last month of data on a few tracks "
                                   "(romford, nottingham, sandown-park-au). Try a sandbox track or a recent date.")
            return json.dumps(payload)
        return _compact(result)


def default_registry() -> ToolRegistry:
    return ToolRegistry(default_tools())
