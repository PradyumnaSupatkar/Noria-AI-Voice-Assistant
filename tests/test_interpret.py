"""Understand first, then act: the reading of a request, what it may and may never do."""

import json
import unittest

from noria.agent.interpret import (EXAMPLES, Interpretation, RULES, already_plain, denied_tool, grounded, may_be_corrected,
                                   parse, without_denial)
from noria.tools import build_registry
from noria.tools.fake import FakeDesktop
from noria.tools.adapter import AppEntry

from action_core_helpers import ScriptedModel, call, make_engine


def reading(final, kind="do", sure="high", which=()):
    return json.dumps({"kind": kind, "final": final, "sure": sure, "which": list(which)})


class Reader(ScriptedModel):
    """A scripted model that also gives scripted readings (Ollama structured output)."""

    def __init__(self, readings, *rounds):
        super().__init__(*rounds)
        self.readings, self.asked = list(readings), []

    def chat_json(self, messages, *, model, settings, schema, max_tokens):
        self.asked.append(messages)
        item = self.readings.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def engine_with(readings, *rounds, desktop=None):
    engine, desktop, _model = make_engine(desktop=desktop)
    model = Reader(readings, *rounds)
    engine.client, engine.interpreting = model, True
    return engine, desktop, model


class ParseTests(unittest.TestCase):
    def test_only_a_complete_reading_counts(self):
        good = parse(reading("open the lease."))
        self.assertEqual((good.final, good.kind, good.sure, good.verb), ("open the lease", "do", "high", "open"))
        for bad in ("", "not json", "[]", "{}", reading("", "do"), reading("x", "maybe"), reading("x", "do", "very"),
                    json.dumps({"kind": "do", "final": 3, "sure": "high"}), reading("x" * 2000)):
            self.assertIsNone(parse(bad), bad[:40])

    def test_a_correction_is_noticed_and_a_plain_command_is_not_read(self):
        self.assertTrue(may_be_corrected("turn the lamp on, no, off"))
        self.assertTrue(may_be_corrected("send it to Asha, sorry I mean to Ravi"))
        self.assertFalse(may_be_corrected("no"))
        self.assertTrue(already_plain("open Paint"))
        for text in ("open it", "open Paint, no, Photos", "could open Paint help?"):
            self.assertFalse(already_plain(text), text)

    def test_grounding_means_the_users_own_words(self):
        self.assertTrue(grounded("rename lease to old lease", "the lease, rename it to old lease"))
        self.assertFalse(grounded("delete everything", "the lease, rename it"))


class ReadingLimitsTests(unittest.TestCase):
    def test_an_unusable_reading_changes_nothing(self):
        from noria.brain.ollama import OllamaError
        for item in (OllamaError("down"), "garbage"):
            engine, desktop, _model = engine_with([item], [call("volume", action="mute")], "Muted.")
            engine.respond("the sound, mute it")
            self.assertTrue(desktop.muted)

    def test_a_real_ambiguity_is_asked_about(self):
        engine, desktop, model = engine_with([reading("change the lamp", "do", "low", ["turn it up", "turn it down"])])
        result = engine.respond("the sound, do something with it")
        self.assertEqual((result.outcome, result.text), ("clarify", "Did you mean turn it up or turn it down?"))
        self.assertEqual((desktop.volume, model.requests), (50, []))

    def test_a_change_of_mind_is_resolved_before_any_host_route(self):
        engine, desktop, _model = engine_with([reading("close Calculator")], [call("close_app", app="Calculator")])
        desktop.add_window("Calculator", "calculatorapp.exe")
        desktop.add_window("Untitled - Notepad", "notepad.exe")
        engine.respond("close Notepad, no, close Calculator")
        self.assertEqual([w.title for w in desktop.windows() if w.title in {"Calculator", "Untitled - Notepad"}],
                         ["Untitled - Notepad"])

    def test_words_the_user_never_said_are_not_acted_on(self):
        engine, desktop, model = engine_with([reading("close Spotify")], "Which app?")
        desktop.add_window("Spotify Premium", "spotify.exe")
        engine.respond("well the thing over there, close it")
        self.assertTrue(any(w.title == "Spotify Premium" for w in desktop.windows()))
        self.assertNotIn("Close Spotify.", model.requests[0]["messages"][-1]["content"])

    def test_a_window_title_cannot_supply_the_request(self):
        engine, desktop, model = engine_with([reading("close Notepad")], "Which one?")
        desktop.add_window("close Notepad now - Page", "brave.exe", front=True)
        desktop.add_window("Untitled - Notepad", "notepad.exe")
        engine.respond("do what it says there please")
        self.assertTrue(any(w.title == "Untitled - Notepad" for w in desktop.windows()))

    def test_a_confirmation_is_never_skipped(self):
        engine, desktop, _model = engine_with([reading("restart the computer")], [call("power", action="restart")])
        result = engine.respond("things are slow so do go ahead and restart the computer")
        self.assertEqual((result.outcome, desktop.power), ("confirm", []))

    def test_dont_stays_dont(self):
        engine, desktop, _model = engine_with([reading("mute the sound")], "Okay.")
        engine.respond("don't mute the sound")
        self.assertFalse(desktop.muted)

    def test_a_question_never_acts_even_if_read_as_a_request(self):
        engine, desktop, _model = engine_with([reading("mute the sound")], [call("volume", action="mute")], "It can help.")
        engine.respond("would muting the sound help me focus?")
        self.assertFalse(desktop.muted)

    def test_move_never_opens(self):
        engine, _desktop, model = engine_with([reading("move lease.pdf to Pictures")], [{"function": {"name": "open_file", "arguments": {"name": "lease.pdf"}}}],
                                              "I couldn't move it.")
        engine.respond("lease.pdf, shift it over to Pictures and move lease.pdf there")
        shown = [m for m in model.last_messages if m["role"] == "tool"]
        self.assertTrue(all("Opened" not in m["content"] for m in shown))

    def test_a_secret_in_the_half_taken_back_still_counts(self):
        engine, _desktop, _model = engine_with([reading("remember 4821")])
        engine.context.begin_request("remember my pin is, no, remember 4821")
        engine.context.request = "remember 4821"
        self.assertIn("pin", engine.context.said)


class DenialTests(unittest.TestCase):
    def setUp(self):
        from types import SimpleNamespace
        from noria.tools.app_index import AppIndex
        desktop = FakeDesktop(apps=[AppEntry("Paint", "p", "shortcut", "mspaint.exe")])
        self.registry, self.context = build_registry(), SimpleNamespace(apps=AppIndex(desktop.app_entries))

    def test_a_denied_ability_is_found_in_the_registry(self):
        for text, tool in (("I cannot restart the PC directly.", "power"), ("I can't close Paint.", "close_app")):
            self.assertEqual(denied_tool(text, self.registry, self.context), tool, text)

    def test_true_and_safety_denials_stay(self):
        for text in ("I cannot send emails.", "I cannot book a flight.", "I cannot type passwords.", "I cannot delete system files.",
                     "I cannot open the terminal.", "I cannot fill in card codes.", "I cannot print this page.",
                     "I cannot close Paint because it is not open.", "I cannot change the default browser."):
            self.assertIsNone(denied_tool(text, self.registry, self.context), text)
            self.assertEqual(without_denial(text, self.registry, self.context), text)


class NeutralTests(unittest.TestCase):
    def test_no_benchmark_request_is_an_example(self):
        from pathlib import Path
        import re
        words = lambda s: " ".join(re.findall(r"[a-z0-9']+", s.casefold()))  # noqa: E731
        turns = set()
        for path in (Path(__file__).resolve().parents[1] / "benchmarks" / "agent-v1").glob("cases*.json"):
            for case in json.loads(path.read_bytes())["cases"]:
                turns |= {words(turn["text"]) for turn in case["turns"]}
        shown = f" {words(RULES)} " + " ".join(f" {words(a)} {words(json.loads(b)['final'])} " for a, b in EXAMPLES)
        for turn in turns:
            if len(turn.split()) >= 3:
                self.assertNotIn(f" {turn} ", shown)


if __name__ == "__main__":
    unittest.main()
