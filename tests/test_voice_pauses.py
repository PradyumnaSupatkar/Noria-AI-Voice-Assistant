"""Pauses between spoken chunks follow the punctuation that ended the previous chunk."""

from time import sleep
import unittest

import numpy as np

from noria.voice.output import (
    EDGE_KEEP_LEAD_SECONDS, EDGE_KEEP_TAIL_SECONDS, SpeechOutput, trim_edges, with_pause,
)
from noria.voice.player import FakePlayer
from noria.voice.text import (
    CLAUSE_PAUSE_SECONDS, JOIN_PAUSE_SECONDS, SENTENCE_PAUSE_SECONDS, pause_after,
)

RATE = 1000


class PauseAfterTests(unittest.TestCase):
    def test_pause_follows_final_punctuation(self):
        for text in ("Done.", "Really?", "Yes!", "He said \"go.\"", "Wait…"):
            with self.subTest(text=text):
                self.assertEqual(pause_after(text), SENTENCE_PAUSE_SECONDS)
        for text in ("First,", "one thing;", "as follows:", "and then —", "well -"):
            with self.subTest(text=text):
                self.assertEqual(pause_after(text), CLAUSE_PAUSE_SECONDS)
        for text in ("a cut in the middle", "", None):
            with self.subTest(text=text):
                self.assertEqual(pause_after(text), JOIN_PAUSE_SECONDS)

    def test_sentence_pause_is_longer_than_clause_pause(self):
        self.assertGreater(SENTENCE_PAUSE_SECONDS, CLAUSE_PAUSE_SECONDS)
        self.assertGreater(CLAUSE_PAUSE_SECONDS, JOIN_PAUSE_SECONDS)


class ShapeChunkTests(unittest.TestCase):
    def test_edge_silence_is_trimmed_to_a_margin_and_pause_prepended(self):
        voice = np.concatenate((np.zeros(300), np.full(100, .5), np.zeros(300))).astype(np.float32)
        shaped = with_pause(trim_edges(voice, RATE), RATE, .2)
        lead, tail = int(EDGE_KEEP_LEAD_SECONDS * RATE), int(EDGE_KEEP_TAIL_SECONDS * RATE)
        self.assertEqual(len(shaped), 200 + lead + 100 + tail)
        self.assertFalse(shaped[:200 + lead].any())
        self.assertTrue((shaped[200 + lead:200 + lead + 100] == .5).all())

    def test_silent_audio_is_not_trimmed(self):
        silent = np.zeros(50, np.float32)
        self.assertEqual(len(trim_edges(silent, RATE)), 50)


class RecordingEngine:
    sample_rate = RATE

    def synthesize(self, text):
        return np.full(10, .5, np.float32)


class RecordingPlayer(FakePlayer):
    def __init__(self):
        super().__init__()
        self.clips = []

    def play(self, samples, sample_rate, *, cancelled=None):
        self.clips.append(np.asarray(samples))
        super().play(samples, sample_rate, cancelled=cancelled)
        sleep(len(samples) / sample_rate)  # play in real time, like a device


class PipelinePauseTests(unittest.TestCase):
    def test_pause_goes_before_the_next_chunk_and_not_after_the_last(self):
        player = RecordingPlayer()
        speaker = SpeechOutput(RecordingEngine(), player, warn=lambda _m: None)
        self.addCleanup(speaker.close)
        speaker.feed("Okay. Python is popular for data work and scripting, it has a huge library ecosystem.")
        speaker.finish_turn()
        self.assertTrue(speaker.wait(5))
        silences = [int((clip == 0).sum()) for clip in player.clips]
        self.assertEqual(silences[0], 0)                                   # reply starts at once
        # Less the few milliseconds between one clip ending and the next starting.
        self.assertAlmostEqual(silences[1], SENTENCE_PAUSE_SECONDS * RATE, delta=30)  # after "Okay."
        self.assertAlmostEqual(silences[2], CLAUSE_PAUSE_SECONDS * RATE, delta=30)    # after "scripting,"
        self.assertEqual(len(player.clips[-1]), silences[-1] + 10)         # nothing after the last chunk

    def test_time_spent_waiting_for_a_chunk_counts_toward_its_pause(self):
        class Slow(RecordingEngine):
            def synthesize(self, text):
                if text != "Okay.":
                    sleep(.25)  # the device sits idle 0.25 s after "Okay."
                return super().synthesize(text)

        player = RecordingPlayer()
        speaker = SpeechOutput(Slow(), player, warn=lambda _m: None)
        self.addCleanup(speaker.close)
        speaker.feed("Okay. Then the second one.")
        speaker.finish_turn()
        self.assertTrue(speaker.wait(5))
        added = int((player.clips[1] == 0).sum())
        self.assertLess(added, (SENTENCE_PAUSE_SECONDS - .15) * RATE)

    def test_each_turn_starts_without_a_pause(self):
        player = RecordingPlayer()
        speaker = SpeechOutput(RecordingEngine(), player, warn=lambda _m: None)
        self.addCleanup(speaker.close)
        for reply in ("First reply.", "Second reply."):
            speaker.feed(reply)
            speaker.finish_turn()
            self.assertTrue(speaker.wait(5))
        self.assertEqual([int((clip == 0).sum()) for clip in player.clips], [0, 0])


if __name__ == "__main__":
    unittest.main()
