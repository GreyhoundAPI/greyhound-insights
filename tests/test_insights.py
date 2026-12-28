"""
Offline tests for greyhound-insights: no network, no LLM, no SDK required.

The agent loop is exercised with a scripted CallableProvider and a FakeClient
that returns canned GreyhoundAPI-shaped envelopes.
"""
import json
import unittest

from greyhound_insights import tools

from greyhound_insights import (
    GreyhoundInsights,
    CallableProvider,
    Turn,
    ToolCall,
    default_registry,
)


class FakeClient:
    """Minimal stand-in for the greyhoundapi SDK."""

    def search_trainers(self, name=None, limit=None):
        return {"data": [{"trainer_id": 7, "name": "P Test", "slug": "p-test"}], "meta": {}}

    def trainer_results(self, trainer_id, limit=None):
        return {"data": [
            {"race_id": 1, "dog_name": "Alpha", "position": 1, "track": "Romford"},
            {"race_id": 2, "dog_name": "Beta", "position": 3, "track": "Romford"},
        ], "meta": {}}

    def races(self, **params):
        return {"data": [{"race_id": i, "track": "Romford", "grade": "A1"} for i in range(40)], "meta": {}}

    def tracks(self, region=None):
        return {"data": [{"track_id": i, "name": "Track %d" % i, "slug": "t%d" % i, "region": region, "timezone": "Europe/London",
                          "active": True, "distances": [265, 480], "grades": ["A1"] * 40, "coordinates": {"lat": 1, "lng": 2}} for i in range(60)], "meta": {}}

    def track_stats(self, track_id):
        raise RuntimeError("boom")  # exercise the error path


class PlanError(Exception):
    def __init__(self, msg, status):
        super().__init__(msg)
        self.status = status


class RegistryTests(unittest.TestCase):
    def test_schemas_shape(self):
        schemas = default_registry().schemas()
        self.assertTrue(any(s["name"] == "trainer_results" for s in schemas))
        for s in schemas:
            self.assertIn("name", s)
            self.assertIn("description", s)
            self.assertEqual(s["parameters"]["type"], "object")

    def test_execute_returns_compact_json(self):
        out = default_registry().execute("trainer_results", {"trainer_id": 7}, FakeClient())
        obj = json.loads(out)
        self.assertEqual(obj["data"][0]["position"], 1)

    def test_execute_caps_long_lists(self):
        out = default_registry().execute("list_races", {"limit": 100}, FakeClient())
        obj = json.loads(out)
        self.assertEqual(len(obj["data"]), 25)
        self.assertIn("note", obj)

    def test_every_track_reaches_the_model(self):
        obj = json.loads(default_registry().execute("list_tracks", {"region": "GB"}, FakeClient()))
        self.assertEqual(len(obj["data"]), 60)
        self.assertNotIn("note", obj)
        self.assertEqual(obj["data"][59], {"track_id": 59, "name": "Track 59", "region": "GB", "distances": [265, 480]})

    def test_the_tools_know_ireland(self):
        said = json.dumps(default_registry().schemas())
        self.assertIn("GB, AU or IE", said)
        self.assertNotIn("GB or AU", said)

    def test_errors_are_data_not_exceptions(self):
        out = default_registry().execute("track_stats", {"track_id": 1}, FakeClient())
        self.assertIn("error", json.loads(out))

    def test_403_says_what_a_free_key_reads(self):
        class C:
            def track_stats(self, track_id):
                raise PlanError("upgrade_required", 403)
        obj = json.loads(default_registry().execute("track_stats", {"track_id": 9}, C()))
        self.assertIn("error", obj)
        self.assertIn("hint", obj)
        self.assertIn("yesterday", obj["hint"].lower())

    def test_unknown_tool(self):
        self.assertIn("error", json.loads(default_registry().execute("nope", {}, FakeClient())))


class LoopTests(unittest.TestCase):
    def test_agent_calls_tools_then_answers(self):
        calls = {"n": 0}

        def script(system, messages, tools):
            calls["n"] += 1
            if calls["n"] == 1:
                return Turn(tool_calls=[ToolCall("c1", "find_trainer", {"name": "Test"})])
            if calls["n"] == 2:
                return Turn(tool_calls=[ToolCall("c2", "trainer_results", {"trainer_id": 7})])
            return Turn(text="P Test had 1 winner from 2 runners at Romford.")

        gi = GreyhoundInsights(CallableProvider(script), client=FakeClient())
        result = gi.ask("who won for P Test?")
        self.assertIn("winner", result.answer.lower())
        self.assertEqual([s["tool"] for s in result.steps], ["find_trainer", "trainer_results"])
        self.assertTrue(all(s["ok"] for s in result.steps))
        self.assertEqual(result.model, "callable")

    def test_error_step_marked_not_ok_but_loop_continues(self):
        def script(system, messages, tools):
            if any(m["role"] == "tool" for m in messages):
                return Turn(text="Track stats weren't available.")
            return Turn(tool_calls=[ToolCall("e", "track_stats", {"track_id": 1})])

        gi = GreyhoundInsights(CallableProvider(script), client=FakeClient())
        result = gi.ask("trap bias at some track?")
        self.assertEqual(result.steps[0]["tool"], "track_stats")
        self.assertFalse(result.steps[0]["ok"])
        self.assertIn("available", result.answer.lower())

    def test_runs_out_of_steps_forces_final(self):
        def always_tool(system, messages, tools):
            if not tools:  # final forced call has no tools
                return Turn(text="Best answer with the data on hand.")
            return Turn(tool_calls=[ToolCall("x", "reference", {})])

        gi = GreyhoundInsights(CallableProvider(always_tool), client=FakeClient(), max_steps=2)
        result = gi.ask("something open-ended")
        self.assertTrue(result.answer)
        self.assertEqual(len(result.steps), 2)  # two tool rounds before the forced answer


class CompactTests(unittest.TestCase):
    def test_a_long_race_stays_whole(self):
        runners = [{"trap": n, "dog_name": "Dog %d" % n, "empty": None, "notes": "x" * 900} for n in range(1, 7)]
        got = json.loads(tools._compact({"data": {"race_id": 1, "weather": {"text": "y" * 20000}, "runners": runners}}))
        self.assertEqual([r["trap"] for r in got["data"]["runners"]], [1, 2, 3, 4, 5, 6])
        self.assertNotIn("empty", got["data"]["runners"][0])
        self.assertIn("weather", got["note"])

    def test_a_long_list_is_cut_at_a_row(self):
        got = json.loads(tools._compact({"data": [{"n": n, "text": "z" * 4000} for n in range(40)], "meta": {"next_cursor": "c"}}))
        self.assertLess(len(got["data"]), 15)
        self.assertEqual(got["next_cursor"], "c")


class CommandTests(unittest.TestCase):
    def test_the_provider_before_or_after_the_command(self):
        from greyhound_insights import __main__ as cli
        made = []

        def make(name, model):
            made.append((name, model))
            raise cli.InsightsError("far enough")

        before, cli._make_provider = cli._make_provider, make
        try:
            for args in (["--provider", "anthropic", "--model", "m", "ask", "q", "--trace"],
                         ["ask", "q", "--provider", "anthropic", "--model", "m", "--trace"],
                         ["--model", "m", "ask", "q", "--provider", "anthropic"], ["ask", "q"]):
                self.assertEqual(cli.main(args), 1)
        finally:
            cli._make_provider = before
        self.assertEqual(made, [("anthropic", "m")] * 3 + [("openai", None)])


if __name__ == "__main__":
    unittest.main()
