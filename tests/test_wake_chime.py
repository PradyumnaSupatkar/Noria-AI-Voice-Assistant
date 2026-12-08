from hashlib import sha256
from types import SimpleNamespace
from threading import Event, Thread
from unittest.mock import Mock

import numpy as np

from noria.audio.vad import UtteranceConfig
from noria.cli import _parser
from noria.handsfree import HandsfreeFrontend
from noria.voice.player import FakePlayer, SoundDevicePlayer
from noria.wake.chime import ASSET, WakeChime


def test_original_asset_and_cli_defaults():
    assert sha256(ASSET.read_bytes()).hexdigest() == "24a8120adba875f6efc8ebf75a378af47e93148a57a39d2bb622d1740959817e"
    parser = _parser()
    assert parser.parse_args(["handsfree"]).wake_chime
    assert not parser.parse_args(["handsfree", "--no-wake-chime"]).wake_chime


def test_player_preserves_stereo_and_uses_the_selected_output_device():
    opened = Event()
    stream = Mock()
    stream.start.side_effect = opened.set
    factory = Mock(return_value=stream)
    player = SoundDevicePlayer(device=7, stream_factory=factory, latency="low")
    samples = np.array([[.1, -.2], [.3, -.4]], dtype=np.float32)
    worker = Thread(target=player.play, args=(samples, 44100), daemon=True)
    worker.start()
    try:
        assert opened.wait(2)
        options = factory.call_args.kwargs
        assert (options["device"], options["channels"], options["samplerate"]) == (7, 2, 44100)
        output = np.zeros_like(samples)
        options["callback"](output, len(samples), None, None)
        worker.join(2)
        assert not worker.is_alive()
        np.testing.assert_array_equal(output, samples)
    finally:
        player.stop()


def setup_frontend(chime):
    detector = Mock(phrase="Hey Noria")
    detector.feed.return_value = SimpleNamespace(keyword="Hey Noria")
    vad = Mock()
    vad.probability.side_effect = lambda frame: float(np.linalg.norm(frame) > .05)
    config = UtteranceConfig(end_silence=.128, min_speech=.128, initial_timeout=.512, pre_roll=.032)
    return HandsfreeFrontend(detector, vad, config, chime=chime), detector


def test_disabled_and_ptt_never_acknowledge():
    chime = Mock()
    chime.remove_echo.side_effect = lambda frame: frame
    frontend, _ = setup_frontend(chime)
    frontend.start_capture()
    frontend.acknowledge_wake()
    chime.play_once.assert_not_called()
    frontend, _ = setup_frontend(None)
    assert frontend.feed(np.zeros(512, np.float32), now=0).status == "wake"
    frontend.acknowledge_wake()
    assert frontend.active


def test_capture_keeps_first_speech_frame_and_stereo_plays_once_while_capture_is_active():
    player = FakePlayer(gate=True)
    chime = WakeChime(player=player)
    frontend, detector = setup_frontend(chime)
    voice = np.random.default_rng(42).normal(0, .01, (5, 512)).astype(np.float32)
    quiet = np.zeros(512, np.float32)
    assert frontend.feed(quiet, now=0).status == "wake"
    assert frontend.active and not player.played
    frontend.acknowledge_wake()
    try:
        assert player.playing.wait(2)
        frontend.acknowledge_wake()
        assert player.played == [(44100, 44100)]
        reference = chime._audio[2]
        echo = reference[:5 * 512].reshape(5, 512, 2) @ np.array([.65, .25], dtype=np.float32)
        for n, frame in enumerate(voice + echo):
            assert frontend.feed(frame, now=.032 * (n + 1)) is None
        for n in range(5):
            event = frontend.feed(quiet, now=.192 + .032 * n)
            if event is not None:
                break
        assert event.status == "complete"
        assert player.playing.is_set()
        captured = event.samples[512:512 * 6].reshape(5, 512)
        assert np.corrcoef(voice.ravel(), captured.ravel())[0, 1] > .99
        assert detector.feed.call_count == 1
    finally:
        chime.cancel()
        chime._worker.join(2)


def test_chime_only_does_not_become_a_command_or_another_wake():
    player = FakePlayer(gate=True)
    chime = WakeChime(player=player)
    frontend, detector = setup_frontend(chime)
    quiet = np.zeros(512, np.float32)
    frontend.feed(quiet, now=0)
    frontend.acknowledge_wake()
    try:
        assert player.playing.wait(2)
        samples = chime._audio[2] @ np.array([.35, .55], dtype=np.float32)
        delayed = np.pad(samples, (83, 512))
        event = None
        for offset in range(0, len(delayed) - 511, 512):
            event = frontend.feed(delayed[offset:offset + 512], now=(offset + 512) / 16000)
            if event is not None:
                break
        assert event.status == "no_speech"
        assert frontend.feed(quiet, now=4) is None
        assert detector.feed.call_count == 1
    finally:
        chime.cancel()
        chime._worker.join(2)


def test_output_failure_leaves_the_current_turn_usable():
    failed = Event()
    player = Mock()

    def fail(*_args, **_kwargs):
        failed.set()
        raise OSError("output unavailable")

    player.play.side_effect = fail
    chime = WakeChime(player=player)
    frontend, _ = setup_frontend(chime)
    quiet = np.zeros(512, np.float32)
    frontend.feed(quiet, now=0)
    frontend.acknowledge_wake()
    assert failed.wait(2)
    for n in range(5):
        assert frontend.feed(np.full(512, .125, np.float32), now=.032 * (n + 1)) is None
    for n in range(5):
        event = frontend.feed(quiet, now=.192 + .032 * n)
        if event is not None:
            break
    assert event.status == "complete"
