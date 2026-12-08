"""With a voice, a plain action that worked gets a soft tick instead of a spoken "Done."; anything that needs words
(a failure, a question, a read-only answer) is still spoken."""

import unittest
from unittest.mock import Mock

from action_core_helpers import call, make_engine
from noria.chat import session
from noria.voice.output import soft_tick


class QuietActionTests(unittest.TestCase):
    def test_a_working_action_is_quiet_and_speaks_nothing(self):
        engine, desktop, _ = make_engine([call("volume", action="mute")], "Muted.")
        spoken = []
        result = engine.respond("mute", on_speech=spoken.append, quiet_actions=True)
        self.assertTrue(result.quiet)
        self.assertEqual(spoken, [])
        self.assertIn("Muted", result.text)  # Still printed.

    def test_without_quiet_actions_the_reply_is_spoken(self):
        engine, _desktop, _ = make_engine([call("volume", action="mute")], "Muted.")
        result = engine.respond("mute")
        self.assertFalse(result.quiet)

    def test_a_plain_answer_is_never_quiet(self):
        engine, _desktop, _ = make_engine("Paris is the capital of France.")
        result = engine.respond("what is the capital of France", quiet_actions=True)
        self.assertFalse(result.quiet)

    def test_session_plays_a_tick_for_a_quiet_result(self):
        engine, _desktop, _ = make_engine([call("volume", action="mute")], "Muted.")
        speaker = Mock()
        session._respond_agent(engine, "mute", diagnostics=False, speaker=speaker, wait_for_speech=False)
        speaker.play_tick.assert_called_once()
        speaker.feed.assert_not_called()

    def test_tick_is_short_and_soft(self):
        samples = soft_tick(24000)
        self.assertLess(len(samples) / 24000, .25)
        self.assertLessEqual(float(abs(samples).max()), .2)


if __name__ == "__main__":
    unittest.main()
