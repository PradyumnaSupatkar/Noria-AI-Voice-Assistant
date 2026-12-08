"""Hands-free spoken replies: wake during playback, Ctrl+C, follow-up window.

Uses FakeEngine/FakePlayer and scripted microphone frames; no audio device,
wake model, Whisper or Ollama.
"""

from collections import deque
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from time import perf_counter, sleep
import unittest
from unittest.mock import Mock, patch

import numpy as np

from noria import cli, handsfree
from noria.audio.streaming import FRAME_SAMPLES
from noria.brain.ollama import DEFAULT_CHAT_MODEL, ChatEvent, ModelInfo
from noria.speech.recognizer import Transcript
from noria.voice.engines import FakeEngine
from noria.voice.output import SpeechOutput
from noria.voice.player import FakePlayer

from offline_engine import isolate

WAKE, COMMAND, DURING_PLAYBACK, TAIL = .9, .1, .33, .2


def frame(value=0.0):
    return np.full(FRAME_SAMPLES, value, dtype=np.float32)


def utterance(value=COMMAND):
    return [*[frame(value) for _ in range(10)], *[frame() for _ in range(4)]]


def wake_turn():
    return [frame(WAKE), *utterance()]


class Detector:
    def feed(self, samples):
        return Mock(keyword="HEY_NORIA") if float(np.mean(samples)) > .8 else None

    def reset(self):
        pass


class Vad:
    def probability(self, samples):
        return .95 if float(np.mean(samples)) > .05 else .01

    def reset(self):
        pass


class Microphone:
    """Scripted frames; a callable item runs (e.g. releasing playback) and yields no frame."""
    def __init__(self, items):
        self.items = deque(items)
        self.device_info = None
        self.paused = False

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        pass

    def read_frame(self, **_options):
        while True:
            if not self.items:
                raise KeyboardInterrupt
            item = self.items.popleft()
            if isinstance(item, BaseException):
                raise item
            if not callable(item):
                return item
            item()

    def pause(self):
        self.paused = True

    def resume(self):
        self.paused = False


def until(predicate, timeout=3.0):
    """The scripted microphone never blocks like a real one; let workers catch up."""
    deadline = perf_counter() + timeout
    while not predicate():
        if perf_counter() > deadline:
            raise AssertionError("condition not reached")
        sleep(.002)


def heard(pcm):
    """Distinct synthetic levels present in a recognised recording."""
    values = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768
    return {round(float(value), 2) for value in np.unique(values)}


class HandsfreeVoiceTests(unittest.TestCase):
    def setUp(self):
        for target in ("socket.create_connection", "socket.socket.connect", "socket.getaddrinfo", "subprocess.Popen"):
            manager = patch(target, side_effect=AssertionError("Hands-free voice tests must stay offline."))
            manager.start()
            self.addCleanup(manager.stop)
        self.recognizer = Mock()
        self.client = Mock()
        self.client.check_model.return_value = ModelInfo(DEFAULT_CHAT_MODEL, "test", "qwen3", "non_thinking")
        self.replies = deque()
        self.client.stream_chat.side_effect = lambda *_a, **_k: iter(
            [ChatEvent(self.replies.popleft() if self.replies else "Okay."), ChatEvent(done=True)])
        console = Mock()
        console.poll.return_value = None
        patches = {
            "noria.handsfree.SherpaWakeDetector": Detector(), "noria.handsfree.StreamingVad": Vad(),
            "noria.handsfree.OfflineRecognizer": self.recognizer, "noria.handsfree.ConsoleCommands": console,
            "noria.chat.session.OllamaClient": self.client,
        }
        for target, value in patches.items():
            manager = patch(target, return_value=value)
            manager.start()
            self.addCleanup(manager.stop)
        self.desktop = isolate(self)

    def make_speaker(self, *, gate=True):
        self.engine, self.player = FakeEngine(), FakePlayer(gate=gate)
        self.speaker = SpeechOutput(self.engine, self.player, warn=lambda _m: None)
        self.addCleanup(self.speaker.close)
        return self.speaker

    def release_playback(self):
        def release():
            self.player.release()
            self.assertTrue(self.speaker.wait(3))
        return release

    def invoke(self, items, texts, *, speaker=None, **options):
        self.microphone = Microphone(items)
        texts = iter(texts)
        self.recognizer.transcribe.side_effect = lambda *_a, **_k: Transcript(next(texts), "en", .99, .32, -10, -20, 0, -.1, .01, 1)
        defaults = dict(end_silence=.128, initial_timeout=.512, max_utterance=1.024, pre_roll=.064,
                        wake_cooldown=0, speak=speaker is not None, conversation=0, wake_chime=False)
        defaults.update(options)
        output, errors = StringIO(), StringIO()
        with patch("noria.handsfree.MicrophoneStream", return_value=self.microphone), \
                patch("noria.chat._open_speaker", return_value=speaker), \
                redirect_stdout(output), redirect_stderr(errors):
            status = handsfree.run_handsfree(**defaults)
        return status, output.getvalue(), errors.getvalue()

    def recordings(self):
        return [call.args[0] for call in self.recognizer.transcribe.call_args_list]

    # ---- wake during playback ------------------------------------------
    def test_wake_during_playback_stops_it_and_captures_without_playback_audio(self):
        speaker = self.make_speaker()
        self.replies.extend(["First sentence. Second sentence. Third.", "Done."])
        items = [*wake_turn(), lambda: self.assertTrue(self.player.playing.wait(3)),
                 *[frame(DURING_PLAYBACK) for _ in range(6)], *wake_turn(),
                 lambda: until(lambda: len(self.player.played) == 2)]
        status, output, errors = self.invoke(items, ["Hey Noria, tell me.", "Hey Noria, stop that."], speaker=speaker)
        self.assertEqual((status, errors), (0, ""))
        self.assertEqual(self.recognizer.transcribe.call_count, 2)
        self.assertIn("Speech stopped.", output)
        self.assertGreaterEqual(self.player.stops, 1)
        first, second = self.recordings()
        self.assertIn(WAKE, heard(first))           # Normal turns keep wake pre-roll.
        self.assertEqual(len(second), 14 * FRAME_SAMPLES * 2)
        self.assertNotIn(DURING_PLAYBACK, heard(second))
        self.assertNotIn(WAKE, heard(second))
        # Only the first sentence ever reached the device before the wake; then the new reply.
        self.assertEqual(self.player.played, [(len("First sentence.") * 4, 16000), (len("Done.") * 4, 16000)])

    def test_speech_during_playback_alone_never_reaches_whisper(self):
        speaker = self.make_speaker()
        self.replies.append("Here is a long answer. With more. And more. And more.")
        items = [*wake_turn(), *[frame(DURING_PLAYBACK) for _ in range(60)]]
        status, _output, _errors = self.invoke(items, ["Hey Noria, explain."], speaker=speaker)
        self.assertEqual(status, 0)
        self.recognizer.transcribe.assert_called_once()

    # ---- Ctrl+C --------------------------------------------------------
    def test_ctrl_c_while_speaking_stops_speech_and_keeps_listening(self):
        speaker = self.make_speaker()
        self.replies.extend(["A fairly long spoken reply. It continues.", "Second answer."])
        items = [*wake_turn(), frame(), KeyboardInterrupt(), *wake_turn()]
        status, output, errors = self.invoke(items, ["Hey Noria, talk.", "Hey Noria, again."], speaker=speaker)
        self.assertEqual((status, errors), (0, ""))
        self.assertIn("Speech stopped.", output)
        self.assertEqual(self.recognizer.transcribe.call_count, 2)
        self.assertEqual(output.count("Hands-free chat ended."), 1)  # Only the final idle Ctrl+C exits.

    def test_ctrl_c_while_idle_and_silent_still_exits(self):
        speaker = self.make_speaker(gate=False)
        self.replies.append("Short.")
        items = [*wake_turn(), lambda: self.speaker.wait(3), KeyboardInterrupt(), *wake_turn()]
        status, output, _errors = self.invoke(items, ["Hey Noria, hi.", "unused"], speaker=speaker)
        self.assertEqual(status, 0)
        self.assertIn("Hands-free chat ended.", output)
        self.recognizer.transcribe.assert_called_once()

    # ---- follow-up window ----------------------------------------------
    def test_follow_up_opens_only_after_playback_ends_plus_tail(self):
        speaker = self.make_speaker()
        self.replies.extend(["Would you like the details?", "Here they are."])
        items = [*wake_turn(),
                 *[frame(DURING_PLAYBACK) for _ in range(30)],      # Still speaking: wake-only.
                 self.release_playback(),
                 *[frame(TAIL) for _ in range(handsfree.FOLLOW_UP_TAIL_FRAMES)],
                 *utterance()]                                       # Answer without the wake word.
        status, output, errors = self.invoke(items, ["Hey Noria, tell me about F1.", "The engines, please."],
                                             speaker=speaker, diagnostics=True)
        self.assertEqual((status, errors), (0, ""))
        self.assertIn("Listening for your answer...", output)
        self.assertIn("Speech output: first audio", output)
        self.assertEqual(self.recognizer.transcribe.call_count, 2)
        answer = self.recordings()[1]
        self.assertEqual(heard(answer), {COMMAND, 0.0})
        users = [m["content"] for m in self.client.stream_chat.call_args.args[0] if m["role"] == "user"]
        self.assertEqual(users[-1].split("\n\n[Noria host context", 1)[0], "The engines, please.")

    def test_no_follow_up_after_a_normal_reply(self):
        speaker = self.make_speaker(gate=False)
        self.replies.append("Formula One is a motorsport.")
        items = [*wake_turn(), lambda: self.speaker.wait(3), *[frame() for _ in range(10)], *utterance()]
        status, output, _errors = self.invoke(items, ["Hey Noria, what is F1?"], speaker=speaker)
        self.assertEqual(status, 0)
        self.assertNotIn("Listening for your answer", output)
        self.recognizer.transcribe.assert_called_once()

    def test_text_only_sessions_get_the_follow_up_after_a_question(self):
        self.replies.extend(["Would you like a pun or a riddle?", "Okay."])
        items = [*wake_turn(), *[frame(TAIL) for _ in range(handsfree.FOLLOW_UP_TAIL_FRAMES)], *utterance()]
        status, output, _errors = self.invoke(items, ["Hey Noria, tell me a joke.", "A pun."])
        self.assertEqual(status, 0)
        self.assertIn("Listening for your answer...", output)
        self.assertEqual(self.recognizer.transcribe.call_count, 2)
        self.assertNotIn(TAIL, heard(self.recordings()[1]))

    def test_pending_confirmation_opens_follow_up_and_silence_keeps_it(self):
        def respond(*_a, **_k):
            return iter([ChatEvent(done=True, tool_calls=(
                {"function": {"name": "power", "arguments": {"action": "sleep", "request": "asked"}}},))])
        self.client.stream_chat.side_effect = respond
        items = [*wake_turn(), *[frame() for _ in range(handsfree.FOLLOW_UP_TAIL_FRAMES)],
                 *[frame() for _ in range(40)]]
        status, output, _errors = self.invoke(items, ["Hey Noria, put the computer to sleep."])
        self.assertEqual(status, 0)
        self.assertIn("Put the computer to sleep? Say yes or no.", output)
        self.assertEqual(self.desktop.power, [])  # Silence is not a yes.
        self.assertIn("Listening for your answer...", output)
        self.assertIn("No answer heard.", output)
        self.assertNotIn("Skipped:", output)
        self.recognizer.transcribe.assert_called_once()

    def test_follow_up_window_stays_inside_the_utterance_cap(self):
        frontend = handsfree.HandsfreeFrontend(Detector(), Vad(), handsfree.UtteranceConfig(max_utterance=1.024, initial_timeout=.512))
        frontend.arm_follow_up(3.0)
        events = [frontend.feed(frame(), now=0) for _ in range(40)]
        self.assertEqual([e.status for e in events if e is not None], ["no_speech"])
        self.assertTrue(next(e for e in events if e is not None).follow_up)

    def test_follow_up_zero_disables_the_window(self):
        self.replies.append("Which app should I open?")
        items = [*wake_turn(), *[frame() for _ in range(20)], *utterance()]
        status, output, _errors = self.invoke(items, ["Hey Noria, open something."], follow_up=0)
        self.assertEqual(status, 0)
        self.assertNotIn("Listening for your answer", output)
        self.recognizer.transcribe.assert_called_once()

    # ---- conversation mode ----------------------------------------------
    def test_conversation_takes_the_next_command_without_the_wake_word(self):
        self.replies.extend(["Sure.", "Okay."])
        items = [*wake_turn(), *[frame() for _ in range(handsfree.FOLLOW_UP_TAIL_FRAMES)], *utterance()]
        status, output, _errors = self.invoke(items, ["Hey Noria, tell me a fact.", "Pause."], conversation=30)
        self.assertEqual(status, 0)
        self.assertIn('Still listening; say "goodbye" to go back to the wake word.', output)
        self.assertEqual(self.recognizer.transcribe.call_count, 2)
        self.assertIn("Recognized text: Pause.", output)
        self.assertNotIn("Skipped:", output)

    def test_quiet_frames_inside_the_conversation_keep_it_open(self):
        self.replies.extend(["Sure.", "Okay."])
        # Longer than one capture window (max_utterance 1.024 s): the window is re-armed, not closed.
        items = [*wake_turn(), *[frame() for _ in range(handsfree.FOLLOW_UP_TAIL_FRAMES + 50)], *utterance()]
        status, output, _errors = self.invoke(items, ["Hey Noria, tell me a fact.", "Pause."], conversation=30)
        self.assertEqual(status, 0)
        self.assertNotIn("No command heard", output)
        self.assertIn("Recognized text: Pause.", output)
        self.assertNotIn("Skipped:", output)
        self.assertEqual(self.recognizer.transcribe.call_count, 2)

    def test_goodbye_ends_the_conversation_without_the_engine(self):
        self.replies.extend(["Sure."])
        items = [*wake_turn(), *[frame() for _ in range(handsfree.FOLLOW_UP_TAIL_FRAMES)], *utterance(),
                 *[frame() for _ in range(handsfree.FOLLOW_UP_TAIL_FRAMES + 10)], *utterance()]
        status, output, _errors = self.invoke(items, ["Hey Noria, tell me a fact.", "Bye Noria."], conversation=30)
        self.assertEqual(status, 0)
        self.assertIn("Noria: Goodbye.", output)
        self.assertEqual(self.client.stream_chat.call_count, 1)  # "Bye Noria" never reached the model.
        self.assertEqual(self.recognizer.transcribe.call_count, 2)  # The last utterance had no wake word.

    def test_goodbye_phrases(self):
        for text in ("Goodbye.", "bye Noria", "Good bye", "okay, bye for now", "Thank you, goodbye!", "Bye-bye."):
            with self.subTest(text=text):
                self.assertTrue(handsfree.is_goodbye(text))
        for text in ("say goodbye to my friend", "open goodbye.txt", "goodbye world song", "", "by now"):
            with self.subTest(text=text):
                self.assertFalse(handsfree.is_goodbye(text))

    def test_invalid_conversation_is_a_setup_error(self):
        status, _output, errors = self.invoke([], [], conversation=2)
        self.assertEqual(status, 1)
        self.assertIn("conversation", errors)

    def test_invalid_follow_up_is_a_setup_error(self):
        status, _output, errors = self.invoke([], [], follow_up=.2)
        self.assertEqual(status, 1)
        self.assertIn("follow-up", errors)


class FollowUpCliTests(unittest.TestCase):
    def options(self, arguments):
        with patch("noria.cli.run_handsfree", return_value=0) as run, \
                redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            self.assertEqual(cli.main(["handsfree", *arguments]), 0)
        return run.call_args.kwargs

    def test_default_matches_constant_and_value_forwards(self):
        self.assertEqual(self.options([])["follow_up"], handsfree.FOLLOW_UP_SECONDS)
        self.assertEqual(self.options(["--follow-up", "0"])["follow_up"], 0)
        self.assertEqual(self.options(["--follow-up", "4.5"])["follow_up"], 4.5)

    def test_conversation_default_matches_constant_and_value_forwards(self):
        self.assertEqual(self.options([])["conversation"], handsfree.CONVERSATION_SECONDS)
        self.assertEqual(self.options(["--conversation", "0"])["conversation"], 0)
        self.assertEqual(self.options(["--conversation", "60"])["conversation"], 60)
        for value in ("2", "301", "nan"):
            with self.subTest(value=value), redirect_stdout(StringIO()), redirect_stderr(StringIO()),                     self.assertRaises(SystemExit):
                cli.main(["handsfree", "--conversation", value])

    def test_invalid_values_rejected(self):
        for value in (".2", "11", "nan", "-1"):
            with self.subTest(value=value), patch("noria.cli.run_handsfree") as run, \
                    redirect_stdout(StringIO()), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                cli.main(["handsfree", "--follow-up", value])
            run.assert_not_called()

    def test_follow_up_is_handsfree_only(self):
        with redirect_stdout(StringIO()), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            cli.main(["voice-chat", "--follow-up", "3"])


if __name__ == "__main__":
    unittest.main()
