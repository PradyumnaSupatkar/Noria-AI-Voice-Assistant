"""Text and voice chat load the model in the background, so the first request does not wait for it."""

from threading import Event
import unittest
from unittest.mock import Mock, patch

from noria.brain.ollama import GenerationSettings
from noria.chat import session


def start(client, agent):
    settings = GenerationSettings()
    with patch.object(session, "_start", return_value=(client, settings)), \
            patch.object(session, "_start_agent", return_value=agent):
        return session._start_session(model="m", timeout=1, max_turns=2, max_chars=100, settings=None,
                                      keep_alive="5m", llm_threads=None, lookup=True, memory=True), settings


class PreloadTests(unittest.TestCase):
    def test_model_is_preloaded_once_the_engine_is_ready(self):
        loaded = Event()
        client = Mock()
        client.preload.side_effect = lambda *_a: loaded.set()
        agent, settings = start(client, object())
        self.assertIsNotNone(agent)
        self.assertTrue(loaded.wait(2))
        client.preload.assert_called_once_with("m", settings)

    def test_no_preload_without_an_engine(self):
        client = Mock()
        agent, _ = start(client, None)
        self.assertIsNone(agent)
        client.preload.assert_not_called()

    def test_a_failed_preload_is_silent(self):
        done = Event()

        def fail(*_a):
            done.set()
            raise OSError("not running")

        client = Mock()
        client.preload.side_effect = fail
        agent, _ = start(client, object())
        self.assertTrue(done.wait(2))
        self.assertIsNotNone(agent)


if __name__ == "__main__":
    unittest.main()
