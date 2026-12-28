"""
Tool registry for greyhound-insights.

Each tool wraps a GreyhoundAPI SDK endpoint with an LLM-facing JSON schema. The
agent picks tools; the registry executes them against the API and returns compact
JSON. Errors, a plan refusal included, are returned as data the model can reason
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
    max_items: int = 25
    """The most rows of a list that reach the model. No tool here asks for more than 25, but for the tracks."""


def _obj(props: Dict[str, Any], required=None) -> Dict[str, Any]:
    return {"type": "object", "properties": props, "required": required or [], "additionalProperties": False}


_STR = {"type": "string"}
_INT = {"type": "integer"}


# ---- executors: each takes the SDK client + validated kwargs ----------------
def _list_races(client, region=None, date=None, status=None, limit=20):
    p: Dict[str, Any] = {"limit": min(int(limit or 20), 25)}
    if region: p["region"] = region
    if date: p["date_from"] = p["date_to"] = date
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
    answer = client.tracks(**p)
    # Every track, with only what tells them apart: the model has to see them all to find one by its name.
    rows = [{k: t.get(k) for k in ("track_id", "name", "region", "distances")} for t in answer.get("data") or []]
    return {**answer, "data": rows}


def _get_track(client, track_id):
    return client.track(track_id)


def _track_races(client, track_id, status=None, date=None, limit=20):
    p: Dict[str, Any] = {"limit": min(int(limit or 20), 25)}
    if status: p["status"] = status
    if date: p["date_from"] = p["date_to"] = date
    return client.track_races(track_id, **p)


def _track_stats(client, track_id):
    return client.track_stats(track_id)


def _reference(client):
    return client.reference()


def default_tools() -> List[Tool]:
    return [
        Tool("list_races",
             "List races, optionally filtered by region (GB, AU or IE), date (YYYY-MM-DD) or status (scheduled, complete). Returns race_id, track, grade, distance and status.",
             _obj({"region": {**_STR, "description": "GB, AU or IE"},
                   "date": {**_STR, "description": "YYYY-MM-DD"},
                   "status": {**_STR, "description": "scheduled | complete | off | results_pending"},
                   "limit": {**_INT, "description": "max rows (default 20)"}}), _list_races),
        Tool("get_race",
             "Full detail for one race: every runner (trap, dog, trainer, price), grade, distance, and the finishing order if the race is complete.",
             _obj({"race_id": {**_INT, "description": "the race_id"}}, ["race_id"]), _get_race),
        Tool("latest_results",
             "The most recent completed races with their results. Good for 'recent winners' questions.",
             _obj({"region": {**_STR, "description": "GB, AU or IE"},
                   "limit": {**_INT, "description": "max rows (default 20)"}}), _latest_results),
        Tool("find_dog",
             "Find a dog by name. Returns candidate dogs with their dog_id: call this before get_dog or dog_form.",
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
             "Find a trainer by name. Returns candidates with trainer_id: call this before trainer_results.",
             _obj({"name": _STR, "limit": _INT}, ["name"]), _find_trainer),
        Tool("trainer_results",
             "A trainer's recent runners and results (their dogs' recent finishing positions).",
             _obj({"trainer_id": _INT, "limit": _INT}, ["trainer_id"]), _trainer_results),
        Tool("list_tracks",
             "All tracks that have raced lately, with track_id, name, region and distances. Use to resolve a track name to a track_id.",
             _obj({"region": {**_STR, "description": "GB, AU or IE"}}), _list_tracks, max_items=500),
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


def _lean(value: Any) -> Any:
    """The same data without its empty fields, which cost the model tokens and say nothing."""
    if isinstance(value, dict):
        return {k: v for k, v in ((k, _lean(v)) for k, v in value.items()) if v not in (None, "", [], {})}
    if isinstance(value, list):
        return [_lean(v) for v in value]
    return value


def _dump(value: Any) -> str:
    return json.dumps(value, default=str, separators=(",", ":"))


def _compact(obj: Any, max_items: int = 25, max_chars: int = 16000) -> str:
    """Trim an API answer to what a model can use. What comes out is always whole JSON."""
    data = _lean(obj.get("data") if isinstance(obj, dict) else obj)
    meta = obj.get("meta") if isinstance(obj, dict) else None
    out: Dict[str, Any] = {"data": data}
    if isinstance(data, list):
        if len(data) > max_items:
            out["data"] = data[:max_items]
            out["note"] = "{} more not shown. Ask a narrower question for the rest.".format(len(data) - max_items)
        if isinstance(meta, dict) and meta.get("next_cursor"):
            out["next_cursor"] = meta["next_cursor"]
        while len(_dump(out)) > max_chars and len(out["data"]) > 1:
            out["data"] = out["data"][:len(out["data"]) // 2]
            out["note"] = "Shortened to {} rows. Ask a narrower question for the rest.".format(len(out["data"]))
    elif isinstance(data, dict):
        gone: List[str] = []
        while len(_dump(out)) > max_chars and len(data) > 1:
            # The largest part goes first, so the short facts are kept.
            largest = max(data, key=lambda k: len(_dump(data[k])))
            data = {k: v for k, v in data.items() if k != largest}
            gone.append(largest)
            out = {"data": data, "note": "Too long to show: {}.".format(", ".join(gone))}
    text = _dump(out)
    return text if len(text) <= max_chars * 2 else _dump({"error": "The answer is too long to use. Ask a narrower question."})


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
        except Exception as exc:  # includes the SDK's HTTP/API errors, surface, don't crash the loop
            status = getattr(exc, "status", None)
            payload = {"error": "{}{}".format((str(status) + " ") if status else "", str(exc))}
            if status == 403:
                payload["hint"] = ("A free key reads yesterday's racing. Today, older days and some "
                                   "endpoints need a paid plan. Try yesterday's date, or say what is missing.")
            return json.dumps(payload)
        return _compact(result, tool.max_items)


def default_registry() -> ToolRegistry:
    return ToolRegistry(default_tools())
