"""The two-stage wake: the sound shape of a phrase, learned spellings, the detector and its settings. Fakes stand in for
the models, except in the one test that plays local Kokoro speech to the real ones (skipped when they are missing)."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import re
import unittest
from unittest.mock import Mock, patch

import numpy as np

from noria.paths import MODELS_DIR
from noria.wake import calibrate, keyword, learn, settings, verify
from noria.wake.keyword import FRAME_SAMPLES, WakeEvent

ROOT = Path(__file__).resolve().parents[1]
KWS = MODELS_DIR / "sherpa-kws-en-int8"
CONFUSABLE = ("Hey Siri", "Hey Nora", "Hey Nadia", "Hey, are you ready?", "No audio.", "Hey, no audio.", "Hey Maria.",
              "Hey Mario", "Hey Norah, are you there", "Hey, not you.", "Hey Claudia", "Hey Norway", "Hey Norma", "Noria",
              "Is there no audio?", "You know, yeah.", "No idea.", "")


class SoundShapeTests(unittest.TestCase):
    def test_the_phrase_and_near_hearings_match(self):
        for text in ("Hey Noria", "Hey, Naria.", "Hey Nauria", "Hei Norja", "Hey Nodia.", "Hey Norya", "Hey Norea",
                     "Hi Noria", "Heynoria", "Hey Noria, open Chrome", "Hey Norian", "Heynorias"):
            self.assertTrue(verify.matches(text, "Hey Noria"), text)

    def test_confusable_phrases_do_not(self):
        for text in (*CONFUSABLE, *learn.CONFUSABLES):
            self.assertFalse(verify.matches(text, "Hey Noria"), text)

    def test_one_extra_sound_at_the_end_is_the_only_difference_allowed(self):
        for phrase, same, other in (("Hey Noria", "Hey Norian", ("Hey Nodian", "Hey Noriana", "Heyn Noria")),
                                    ("Hey Aqua", "Hey Aquas", ("Hey Aquast",)), ("Jarvis", "Jarvist", ("Jarvists",))):
            self.assertTrue(verify.matches(same, phrase), same)
            for text in other:
                self.assertFalse(verify.matches(text, phrase), text)

    def test_any_other_phrase_works_the_same_way(self):
        for phrase, same, other in (("Hey Aqua", ("hey akwa", "Hey, Aqua!"), ("hey Alco", "hey equal", "Hey Noria")),
                                    ("Jarvis", ("Jarvis, stop",), ("service", "Travis", "Jars")),
                                    ("Hey Nora", ("Hey Norah", "hey nora"), ("Hey Noria", "Hey Siri"))):
            for text in same:
                self.assertTrue(verify.matches(text, phrase), (phrase, text))
            for text in other:
                self.assertFalse(verify.matches(text, phrase), (phrase, text))


class FakeVad:
    """A frame is speech when it is not silent."""

    def reset(self):
        pass

    def probability(self, frame):
        return float(np.max(np.abs(frame)) > .01)


def sound(seconds, level=.2, seed=0):
    return (np.random.default_rng(seed).uniform(-level, level, int(seconds * 16000))).astype(np.float32)


def quiet(seconds):
    return np.zeros(int(seconds * 16000), dtype=np.float32)


class DetectorTests(unittest.TestCase):
    def make(self, heard="Hey Noria", cutoff=1.0, hit_at=None, away=.5):
        feeds = []

        def feed(_frame):
            feeds.append(1)
            return WakeEvent("Hey Noria", 1.2, (.2,)) if hit_at is not None and len(feeds) == hit_at else None
        key = Mock(phrase="Hey Noria")
        key.feed.side_effect = feed
        self.recognizer = Mock()
        self.recognizer.transcribe.return_value = SimpleNamespace(text=heard)
        self.checks = []
        detector = verify.TwoStageWake(key, FakeVad(), self.recognizer, [np.zeros((10, 13))], cutoff, self.checks.append)
        mock = patch.object(verify, "distance", return_value=away)
        mock.start()
        self.addCleanup(mock.stop)
        return detector

    def test_short_speech_between_pauses_wakes_without_a_keyword_hit(self):
        detector = self.make()
        self.assertEqual(calibrate.wakes(detector, np.concatenate([quiet(.5), sound(.8), quiet(.6)])), 1)
        self.assertEqual([check.trigger for check in self.checks], ["speech"])

    def test_long_speech_and_clicks_are_not_checked(self):
        detector = self.make()
        self.assertEqual(calibrate.wakes(detector, np.concatenate([quiet(.5), sound(2.5), quiet(.6)])), 0)
        self.assertEqual(calibrate.wakes(detector, np.concatenate([quiet(.5), sound(.1), quiet(.6)])), 0)
        self.assertEqual(self.checks, [])

    def test_a_keyword_hit_inside_long_speech_is_checked(self):
        detector = self.make(hit_at=60)
        self.assertEqual(calibrate.wakes(detector, np.concatenate([quiet(.5), sound(3), quiet(.2)])), 1)
        self.assertEqual(self.checks[0].trigger, "keyword")

    def test_both_the_voice_and_the_words_must_match(self):
        audio = np.concatenate([quiet(.5), sound(.8), quiet(.6)])
        self.assertEqual(calibrate.wakes(self.make(heard="Hey Nora"), audio), 0)
        self.assertEqual(calibrate.wakes(self.make(away=1.5), audio), 0)
        self.recognizer.transcribe.assert_not_called()   # Another voice or sound never reaches the recogniser.

    def test_it_drops_into_the_hands_free_frontend(self):
        from noria.audio.vad import UtteranceConfig
        from noria.handsfree import HandsfreeFrontend
        frontend = HandsfreeFrontend(self.make(), FakeVad(), UtteranceConfig(pre_roll=0), cooldown=0)
        audio = np.concatenate([quiet(.5), sound(.8), quiet(.6)])
        statuses = [event.status for start in range(0, len(audio) - FRAME_SAMPLES, FRAME_SAMPLES)
                    if (event := frontend.feed(audio[start:start + FRAME_SAMPLES], now=start / 16000)) is not None]
        self.assertEqual(statuses[:1], ["wake"])


class TemplateTests(unittest.TestCase):
    def test_cut_off_round_trip_and_a_bad_file(self):
        items = [np.random.default_rng(i).normal(size=(40, 13)).astype(np.float32) for i in range(5)]
        self.assertAlmostEqual(verify.cut_off(items), max(verify.leave_one_out(items)) * 1.35)
        with TemporaryDirectory() as folder:
            path = verify.save_templates(Path(folder) / "t.npz", items)
            loaded = verify.load_templates(path)
            self.assertTrue(all(np.array_equal(a, b) for a, b in zip(items, loaded)) and len(loaded) == 5)
            path.write_bytes(b"not a template file")
            self.assertEqual(verify.load_templates(path), [])
            self.assertEqual(verify.load_templates(Path(folder) / "missing.npz"), [])

    def test_a_window_shorter_than_half_a_template_is_scored(self):
        rng = np.random.default_rng(2)
        template = rng.normal(size=(100, 13))
        for size in (1, 5, 48, 49, 50):
            self.assertTrue(np.isfinite(verify.dtw(template, rng.normal(size=(size, 13)))), size)
        self.assertTrue(np.isfinite(verify.cut_off([template, rng.normal(size=(20, 13)), rng.normal(size=(30, 13))])))

    def test_the_fast_warping_is_the_plain_one(self):
        rng = np.random.default_rng(1)
        a, b = rng.normal(size=(12, 13)), rng.normal(size=(20, 13))
        cost = np.sqrt(((a[:, None] - b[None]) ** 2).sum(-1))
        table = np.full((13, 21), np.inf)
        table[0, 0] = 0
        for i in range(12):
            for j in range(20):
                table[i + 1, j + 1] = cost[i, j] + min(table[i, j], table[i, j + 1], table[i + 1, j])
        plain = (table[12, 1:] / (12 + np.arange(1, 21)))[5:].min()
        self.assertAlmostEqual(verify.dtw(a, b), float(plain), places=6)


class LearningTests(unittest.TestCase):
    def test_spellings_come_from_what_the_model_hears(self):
        heard = iter([(" HE", "Y", " NA", "U", "DI", "O"), (" HE", "Y", " NO", "RI", "A"), (" HE", "Y"),
                      (" HE", "Y", " NA", "U", "DI", "O")])
        model = Mock()
        model.is_ready.return_value = False
        model.tokens.side_effect = lambda _stream: next(heard)
        with patch.object(learn.wake_phrase, "tokens", return_value=("▁HE", "Y", "▁NO", "RI", "A")):
            out = learn.spellings([quiet(.1)] * 4, "model", "Hey Noria", model=model)
        self.assertEqual(out, ["▁HE Y ▁NA U DI O"])   # Not the default, not a short one, not twice.

    def test_a_spelling_that_fires_on_a_confusable_is_dropped(self):
        with patch.object(learn, "make_spotter"), patch.object(learn.wake_phrase, "keyword_lines", return_value=["x"]), \
                patch.object(learn, "fires", side_effect=lambda _s, line, _a: "DI O" in line):
            keep, dropped = learn.without_confusables(["▁HE Y ▁NA U DI O", "▁HE Y ▁NO D IA"], [quiet(.1)], "m", "Hey Noria",
                                                      threshold=.25, score=1.0, trailing_blanks=1)
            self.assertEqual((keep, dropped), (["▁HE Y ▁NO D IA"], ["▁HE Y ▁NA U DI O"]))
            # No local voice to check with: none is used.
            self.assertEqual(learn.without_confusables(["▁HE Y ▁NO D IA"], [], "m", "Hey Noria", threshold=.25, score=1.0,
                                                       trailing_blanks=1), ([], ["▁HE Y ▁NO D IA"]))

    def test_learned_spellings_are_saved_loaded_and_given_to_the_keyword_model(self):
        saved = settings.WakeSettings(learned=["▁HE Y ▁NO D IA"], voice_cutoff=1.9, calibrated="2026-12-02T22:00:00")
        with TemporaryDirectory() as folder:
            path = settings.save(saved, Path(folder) / "wake.json")
            self.assertEqual(settings.load(path), saved)
            model = Path(folder)
            (model / "tokens.txt").write_text("".join(f"{p} {i}\n" for i, p in enumerate(
                ("▁HE", "Y", "▁NO", "RI", "A", "D", "IA"))), encoding="utf-8")
            lines = []
            with patch.object(keyword, "validate_model", return_value=model), \
                    patch.object(keyword, "make_spotter", side_effect=lambda _p, f, **_k: lines.append(
                        Path(f).read_text(encoding="utf-8")) or Mock()), \
                    patch.object(keyword.wake_phrase, "keyword_lines", return_value=["▁HE Y ▁NO RI A @HEY_NORIA"]):
                keyword.SherpaWakeDetector(learned=saved.learned)
        self.assertEqual(lines[0].splitlines(), ["▁HE Y ▁NO RI A @HEY_NORIA", "▁HE Y ▁NO D IA @HEY_NORIA"])


class ScoreTests(unittest.TestCase):
    def test_the_score_is_on_held_back_takes_talk_and_room(self):
        detector = SimpleNamespace()
        with patch.object(calibrate, "wakes", side_effect=[1, 0, 1, 1, 0, 0]):
            result = calibrate.score(lambda _on_check: detector, [quiet(1)] * 4, quiet(120), quiet(30), quiet(3))
        self.assertEqual((result.hits, result.held_back, result.talk_wakes, result.room_wakes), (3, 4, 0, 0))
        self.assertTrue(result.good)
        self.assertEqual((result.talk_seconds, result.room_seconds), (120, 30))
        self.assertFalse(calibrate.Score(4, 4, 1, 120, 0, 30).good)
        self.assertFalse(calibrate.Score(2, 4, 0, 120, 0, 30).good)

    def test_check_prints_all_three(self):
        current = settings.WakeSettings(calibrated="2026-12-02T22:00:00", voice_cutoff=1.9,
                                        result={"score": {"hits": 4, "held_back": 4, "talk_wakes": 0, "talk_seconds": 120.0,
                                                          "room_wakes": 0, "room_seconds": 30.0, "check_seconds": [.5]}})
        with patch("builtins.print") as shown:
            self.assertEqual(calibrate.check(current), 0)
        text = "\n".join(call.args[0] for call in shown.call_args_list)
        for part in ("Held-back takes: 4/4", "normal talk: 0 false wakes in 120 s", "Room noise: 0 false wakes in 30 s"):
            self.assertIn(part, text)
        with patch("builtins.print"):
            self.assertEqual(calibrate.check(settings.WakeSettings()), 1)


class LiveLogTests(unittest.TestCase):
    def run_live(self, folder, *, keep):
        audio = np.concatenate([quiet(.5), sound(.8), quiet(1.2)])

        class Recorder:
            microphone = SimpleNamespace(device_info=SimpleNamespace(name="Mic"))

            def __init__(self, _device):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *_exc):
                pass

            def record(self, _seconds, *, on_frame=None, **_options):
                for start in range(0, len(audio) - FRAME_SAMPLES, FRAME_SAMPLES):
                    on_frame(audio[start:start + FRAME_SAMPLES], start / 16000)
                return audio, None
        recognizer = Mock()
        recognizer.transcribe.return_value = SimpleNamespace(text="Hey Noria")
        key = Mock(phrase="Hey Noria")
        key.feed.return_value = None
        distances = iter([.5, 1.9, 1.9])
        console = SimpleNamespace(wait=lambda _text: None, ask=lambda *_a: "", interactive=False)
        settings.save(settings.WakeSettings(voice_cutoff=1.0, calibrated="2026-12-02T22:00:00"), folder / "wake.json")
        with patch.object(settings, "noria_dir", return_value=folder), patch.object(calibrate, "_Recorder", Recorder), \
                patch.object(calibrate, "_Console", return_value=console), patch.object(calibrate, "validate_model"), \
                patch.object(calibrate, "load_parts", return_value=(FakeVad(), recognizer)), \
                patch.object(verify, "load_templates", return_value=[np.zeros((10, 13))]), \
                patch.object(keyword, "SherpaWakeDetector", return_value=key), patch.object(calibrate, "stage1_spotter"), \
                patch.object(calibrate, "stage1_keywords", return_value=[("default", "x")]), \
                patch.object(learn, "fires", return_value=True), \
                patch.object(verify, "distance", side_effect=lambda *_a: next(distances)), patch("builtins.print"):
            calibrate.live_check(attempts=2, background=1.0, keep=keep)
        return recognizer

    def test_every_attempt_is_traced_and_the_result_saved(self):
        import json
        for keep in (False, True):
            with self.subTest(keep=keep), TemporaryDirectory() as temp:
                folder = Path(temp)
                self.run_live(folder, keep=keep)
                log, = (folder / "wake-live").glob("*/attempts.jsonl")
                first, second, last = (json.loads(line) for line in log.read_text(encoding="utf-8").splitlines())
                self.assertEqual((first["woke"], first["stage1"], first["cutoff"]), (True, ["default"], 1.0))
                check, = first["checks"]
                self.assertEqual((check["trigger"], check["distance"], check["voice_pass"], check["transcript"],
                                  check["shape_pass"]), ("speech", .5, True, "Hey Noria", True))
                self.assertLess(check["window"][0], first["speech"][0])
                self.assertGreater(check["window"][1], first["speech"][1])
                # A voice failure still shows what was heard.
                self.assertEqual((second["woke"], second["checks"][0]["voice_pass"], second["checks"][0]["transcript"]),
                                 (False, False, "Hey Noria"))
                self.assertEqual((last["result"]["detected"], last["result"]["attempts"]), (1, 2))
                self.assertEqual(settings.load(folder / "wake.json").result["live"]["detected"], 1)
                self.assertEqual(len(list(log.parent.glob("*.wav"))), 2 if keep else 0)


class RepositoryTests(unittest.TestCase):
    def test_no_recordings_are_tracked_and_wav_files_are_ignored(self):
        index = ROOT / ".git" / "index"   # Read directly: the offline run starts no processes.
        if not index.is_file():
            self.skipTest("not a git checkout")
        tracked = index.read_bytes()
        self.assertIn(b"src/noria/wake/keyword.py", tracked)
        # Paths in the index end with a NUL. Only bundled, licensed sounds (the wake chime) may be tracked.
        paths = re.findall(rb"([\w./ -]+\.(?:wav|npz))\x00", tracked)
        self.assertEqual([p for p in paths if b"src/noria/wake/assets/" not in p], [])
        self.assertNotIn(b".npz", tracked)
        self.assertIn("*.wav", (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines())

    def test_recordings_and_templates_live_beside_the_settings(self):
        self.assertEqual(settings.templates_path().parent, settings.settings_path().parent)


def models_installed():
    try:
        from noria.speech.parakeet import verify as parakeet_files
        from noria.voice.engines import KokoroEngine  # noqa: F401
        parakeet_files(hashes=False)
        return (KWS / "bpe.model").is_file() and (MODELS_DIR / "tts-kokoro").is_dir()
    except Exception:  # noqa: BLE001 - any missing part means the test is skipped
        return False


@unittest.skipUnless(models_installed(), "local speech models not installed")
class KokoroTests(unittest.TestCase):
    def test_a_spoken_hey_noria_wakes_and_confusable_phrases_do_not(self):
        from noria.audio.vad import StreamingVad
        from noria.speech.parakeet import ParakeetRecognizer
        from noria.voice.engines import KokoroEngine
        from noria.wake.keyword import SherpaWakeDetector

        engines = {}

        def speak(text, voice, speed=1.0):
            if (voice, speed) not in engines:
                engines[voice, speed] = KokoroEngine(voice=voice, speed=speed)
            engine = engines[voice, speed]
            audio = np.asarray(engine.synthesize(text), dtype=np.float32)
            count = int(len(audio) * 16000 / engine.sample_rate)
            audio = np.interp(np.arange(count) * engine.sample_rate / 16000, np.arange(len(audio)), audio) * .5
            return np.concatenate([quiet(.6), audio.astype(np.float32), quiet(.8)])
        vad = StreamingVad()
        takes = [speak("Hey Noria.", "af_heart", speed) for speed in (.8, .9, 1.0, 1.1, 1.2)]
        templates = [verify.features(verify.speech_window(take, vad).speech_samples) for take in takes]
        detector = verify.TwoStageWake(SherpaWakeDetector(), vad, ParakeetRecognizer(), templates, verify.cut_off(templates))
        self.assertEqual(calibrate.wakes(detector, speak("Hey Noria.", "af_heart", .95)), 1)
        for text in ("Hey Siri.", "Hey Nora.", "Hey Nadia.", "Hey, are you ready?", "No audio."):
            self.assertEqual(calibrate.wakes(detector, speak(text, "af_heart")), 0, text)


if __name__ == "__main__":
    unittest.main()
