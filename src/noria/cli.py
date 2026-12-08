"""Local microphone diagnostics, explicit model setup, and offline recognition."""

import argparse
import sys
from collections.abc import Sequence
from math import isfinite
from pathlib import Path

from noria import __version__
from noria.chat import run_text_chat, run_voice_chat
from noria.audio.backend import AudioError
from noria.audio.devices import list_devices
from noria.audio.diagnostics import analyze_audio
from noria.audio.levels import AudioLevels
from noria.audio.recording import RECORD_SECONDS, Recording, record_test
from noria.brain.ollama import (
    DEFAULT_CHAT_MODEL, DEFAULT_CONTEXT_SIZE, DEFAULT_KEEP_ALIVE, DEFAULT_TEMPERATURE, GenerationSettings,
    parse_keep_alive,
)
from noria.speech.comparison import compare_recording, load_models
from noria.speech.models import DEFAULT_MODEL, MODEL_DIRS, MODEL_SOURCES, SpeechError, resolve_model_dir, setup_model
from noria.speech.recognizer import OfflineRecognizer, Transcript
from noria.speech.vocabulary import DEFAULT_HOTWORDS, normalize_hotwords


def _configure_output() -> None:
    """Preserve Unicode responses in Windows consoles and redirected output."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8")
            except (OSError, ValueError, TypeError):
                # Embedded/test streams may expose an unsupported hook. Do not
                # replace them, change stdin, or alter the model's answer text.
                pass


def _positive_integer(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def _device_index(value: str) -> int:
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be a nonnegative device ID")
    return number


def _gain_db(value: str) -> float:
    gain = float(value)
    if not isfinite(gain) or not -30 <= gain <= 30:
        raise argparse.ArgumentTypeError("must be a finite gain between -30 and +30 dB")
    return gain


def _timeout_seconds(value: str) -> float:
    timeout = float(value)
    if not isfinite(timeout) or not 0 < timeout <= 600:
        raise argparse.ArgumentTypeError("must be finite, positive, and at most 600 seconds")
    return timeout


def _finite_range(minimum: float, maximum: float, *, include_minimum: bool = True):
    """Build finite scalar validators without starting an audio/model backend."""
    def parse(value: str) -> float:
        number = float(value)
        lower_bound = number >= minimum if include_minimum else number > minimum
        if not isfinite(number) or not lower_bound or number > maximum:
            comparison = "at least" if include_minimum else "greater than"
            raise argparse.ArgumentTypeError(
                f"must be finite, {comparison} {minimum:g}, and at most {maximum:g}"
            )
        return number
    return parse


# Mirrors noria.handsfree.HANDSFREE_KEEP_ALIVE (tested); not imported so parsing stays lightweight.
HANDSFREE_KEEP_ALIVE = "30m"


def _push_to_talk(value: str) -> str | None:
    if value.strip().casefold() in {"off", "none", "no"}:
        return None
    if value.strip().casefold() == "auto":
        return "auto"
    from noria.audio.hotkey import parse_hotkey
    try:
        parse_hotkey(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    return value.strip().casefold()


def _follow_up_seconds(value: str) -> float:
    seconds = float(value)
    if not isfinite(seconds) or not (seconds == 0 or .5 <= seconds <= 10):
        raise argparse.ArgumentTypeError("must be 0 (off) or finite between 0.5 and 10 seconds")
    return seconds


def _conversation_seconds(value: str) -> float:
    seconds = float(value)
    if not isfinite(seconds) or not (seconds == 0 or 5 <= seconds <= 300):
        raise argparse.ArgumentTypeError("must be 0 (one command per wake word) or finite between 5 and 300 seconds")
    return seconds


def run_handsfree(**options) -> int:
    """Load wake dependencies only for the explicitly selected hands-free mode."""
    from noria.handsfree import run_handsfree as run
    return run(**options)


def run_level_probe(**options) -> int:
    """Load the read-only stage diagnostic without any inference model."""
    from noria.audio.level_probe import run_level_probe as run
    return run(**options)


def setup_voice(engine: str, voice: str | None = None, *, download: bool = False,
                model_dir: Path | None = None, archive: Path | None = None) -> list[Path]:
    """Verify or explicitly install pinned text-to-speech voices."""
    from noria.voice.setup import setup_voice as setup
    return setup(engine, voice, download=download, model_dir=model_dir, archive=archive)


def setup_wake_model(model_dir: Path | None = None, *, download: bool = False) -> Path:
    """Keep optional wake-model setup separate from all existing commands."""
    from noria.wake.models import setup_model as setup
    return setup(model_dir=model_dir, download=download)


def calibrate_wake(args) -> int:
    """``noria calibrate-wake``: record, learn and save; or --show, --reset, --check, --live, --from."""
    from noria.wake import calibrate, settings
    from noria.wake.models import WakeError
    try:
        if args.show:
            calibrate.show(settings.load())
            return 0
        if args.reset:
            for path in (settings.settings_path(), settings.templates_path()):
                path.unlink(missing_ok=True)
            print("Wake calibration forgotten; hands-free mode uses the built-in defaults.")
            return 0
        if args.check:
            return calibrate.check(settings.load())
        if args.live:
            return calibrate.live_check(device=args.device, attempts=args.attempts, background=args.check_seconds,
                                        model_dir=args.wake_model_dir, keep=args.keep)
        return calibrate.calibrate(device=args.device, phrase=args.phrase, takes=args.takes,
                                   talk=args.talk_seconds, room=args.room_seconds, model_dir=args.wake_model_dir,
                                   source=args.source, keep=True if args.keep else None)
    except (WakeError, AudioError) as exc:
        print(f"Wake calibration error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nCalibration cancelled; nothing was changed and no recordings were kept.", file=sys.stderr)
        return 130


def _keep_alive(value: str) -> str:
    try:
        return parse_keep_alive(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _chat_options(parser: argparse.ArgumentParser, *, keep_alive: str = DEFAULT_KEEP_ALIVE) -> None:
    parser.add_argument("--engine", choices=("new",), default="new",
                        help="action engine; 'new' is the only engine (the legacy engine was removed) and this "
                             "flag is kept as a no-op for existing scripts")
    parser.add_argument("--no-memory", action="store_true",
                        help="no local memory this session (nothing remembered, recalled or applied)")
    parser.add_argument("--interpret", choices=("on", "off"), default="on",
                        help="understand each request first, then act; default: on")
    parser.add_argument("--confident", choices=("on", "off"), default="on",
                        help="act only when sure, else ask (needs --interpret on); default: on")
    parser.add_argument("--no-lookup", action="store_true",
                        help="never send look-up queries to Wikipedia (answers from the model only)")
    parser.add_argument("--allow-text-entry", action="append", choices=("notepad",), default=[],
                        help=argparse.SUPPRESS)  # Legacy text entry was removed; accepted and ignored.
    parser.add_argument("--model", default=DEFAULT_CHAT_MODEL, help=f"installed Ollama model tag; default: {DEFAULT_CHAT_MODEL}")
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE, help=f"sampling temperature, 0 to 2; default: {DEFAULT_TEMPERATURE}")
    parser.add_argument("--thinking", choices=("auto", "on", "off"), default="auto", help="supported Ollama thinking control; auto preserves the model-appropriate default")
    parser.add_argument("--seed", type=int, help="optional Ollama sampling seed; repeatability can still vary by runtime")
    parser.add_argument("--top-p", type=float, help="optional nucleus sampling probability, 0 to 1; omit to retain the model default")
    parser.add_argument("--top-k", type=int, help="optional sampling candidate count, 0 to 1000")
    parser.add_argument("--presence-penalty", type=float, help="optional presence penalty, -2 to 2")
    parser.add_argument("--repeat-penalty", type=float, help="optional repetition penalty, 0 to 4")
    parser.add_argument("--max-tokens", type=_positive_integer, default=1024, help="generation token budget, including hidden thinking; default: 1024")
    parser.add_argument("--context-size", type=_positive_integer, default=DEFAULT_CONTEXT_SIZE, help=f"Ollama context tokens; default: {DEFAULT_CONTEXT_SIZE}")
    parser.add_argument("--max-turns", type=_positive_integer, default=8, help="maximum completed conversation pairs; default: 8")
    parser.add_argument("--history-chars", type=_positive_integer, default=12000, help="conversation character budget including system prompt; default: 12000")
    parser.add_argument("--timeout", type=_timeout_seconds, default=120.0, help="local request timeout in seconds; default: 120")
    parser.add_argument("--diagnostics", action="store_true", help="show response and voice-stage latency measurements")
    parser.add_argument("--llm-threads", type=_llm_threads, default="auto", metavar="N|auto",
                        help=f"CPU threads Ollama may use; auto: {SPEAKING_LLM_THREADS} while speech output is on, "
                             "otherwise Ollama's default")
    parser.add_argument("--gpu-layers", type=_gpu_layers, default="all", metavar="auto|all|N",
                        help="model layers Ollama keeps on the GPU: all (default; the whole model), auto (Ollama "
                             "decides), or a number; also NORIA_GPU_LAYERS")
    parser.add_argument("--keep-alive", type=_keep_alive, default=keep_alive, metavar="DURATION",
                        help=f"how long Ollama keeps the model loaded after each request, e.g. 5m, 30m, 1h, or 0; default: {keep_alive}")


# From benchmarks/speech-pipeline-v1: while Noria speaks, limiting Ollama to 4 CPU
# threads leaves Kokoro room and starts speech ~0.3 s sooner (Qwen ~9% slower).
# Text-only sessions keep Ollama's own default.
SPEAKING_LLM_THREADS = 4


def _gpu_layers(value: str) -> str:
    from noria.brain.ollama import gpu_layers_value
    try:
        gpu_layers_value(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be auto, all, or a number from 0 to 999") from exc
    return value.strip().casefold()


def _llm_threads(value: str) -> int | str:
    if value == "auto":
        return value
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be auto or an integer from 1 to 64") from exc
    if not 1 <= number <= 64:
        raise argparse.ArgumentTypeError("must be auto or an integer from 1 to 64")
    return number


def _tts_threads(value: str) -> int:
    number = int(value)
    if not 1 <= number <= 8:
        raise argparse.ArgumentTypeError("must be an integer from 1 to 8")
    return number


def _voice_options(parser: argparse.ArgumentParser, *, speak_default: bool) -> None:
    """Spoken-reply (text-to-speech) options shared by chat, voice-chat and handsfree."""
    from noria.voice.engines import DEFAULT_ENGINE, ENGINE_NAMES
    speaking = parser.add_mutually_exclusive_group()
    speaking.add_argument("--speak", action="store_true", dest="speak",
                          help="speak replies aloud" + (" (default)" if speak_default else ""))
    speaking.add_argument("--no-speak", action="store_false", dest="speak",
                          help="text replies only" + ("" if speak_default else " (default)"))
    parser.set_defaults(speak=speak_default)
    parser.add_argument("--tts-engine", choices=ENGINE_NAMES, default=DEFAULT_ENGINE,
                        help=f"local text-to-speech engine; default: {DEFAULT_ENGINE}")
    parser.add_argument("--voice", metavar="NAME",
                        help="voice name; default for kokoro: af_heart (Heart); male option: am_puck (Puck)")
    parser.add_argument("--tts-threads", type=_tts_threads, metavar="N",
                        help="CPU threads for speech synthesis, 1 to 8; default: 4")
    parser.add_argument("--voice-model-dir", type=Path, metavar="PATH", help="local voice model directory instead of the default")
    parser.add_argument("--speech-rate", type=_finite_range(.5, 2), default=1.0, metavar="RATE",
                        help="speaking speed, 0.5 to 2; default: 1")


DEFAULT_ASR = "parakeet"  # benchmarks/asr-v1: most accurate and about 6x faster than Whisper Small.
DEFAULT_LANGUAGE = "en"  # Noria is English-only; Whisper's language detection doubles its time.


def _speech_options(parser: argparse.ArgumentParser) -> None:
    speech = parser.add_mutually_exclusive_group()
    parser.add_argument("--asr", choices=("parakeet", "whisper"), default=DEFAULT_ASR,
                        help="speech recogniser: parakeet (default; Parakeet TDT 0.6B v3) or whisper")
    speech.add_argument("--speech-model", choices=tuple(MODEL_DIRS),
                        help=f"local Whisper model (with --asr whisper); default: {DEFAULT_MODEL}")
    speech.add_argument("--speech-model-dir", type=Path, metavar="PATH", help="complete local Whisper directory instead of a named model")
    parser.add_argument("--device", type=_device_index, metavar="ID", help="microphone ID; default: current Windows input")
    parser.add_argument("--sample-rate", type=_positive_integer, metavar="HZ", help="override capture rate before resampling")
    parser.add_argument("--gain-db", type=_gain_db, default=0.0, metavar="DB", help="recognition gain; default: 0 (no automatic gain)")
    parser.add_argument("--language", metavar="CODE", default=DEFAULT_LANGUAGE,
                        help="spoken language code for Whisper; default: en (Noria is English-only); "
                             "'auto' detects it (about twice as slow)")
    hints = parser.add_mutually_exclusive_group()
    hints.add_argument("--hints", action="store_true", dest="hints", help="enable optional speech vocabulary hints")
    hints.add_argument("--no-hints", action="store_false", dest="hints", help="disable speech hints (default)")
    parser.set_defaults(hints=False)
    parser.add_argument("--hotwords", metavar="TEXT", help="custom speech vocabulary; requires --hints")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Noria: local text, push-to-record, and hands-free voice conversations.")
    parser.add_argument("--version", action="version", version=f"Noria {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)
    devices = commands.add_parser("devices", help="list microphone devices without recording")
    devices.add_argument("--all", action="store_true", help="include output-only devices")
    mic = commands.add_parser("mic-test", help="record five seconds in memory and display levels")
    mic.add_argument("--device", type=_device_index, metavar="ID", help="input ID from 'noria devices'")
    mic.add_argument("--sample-rate", type=_positive_integer, metavar="HZ", help="override the device's native default rate")
    mic.add_argument("--diagnostics", action="store_true", help="show source levels and energy activity")
    probe = commands.add_parser("mic-levels", help="measure native-to-wake signal levels in memory; no models or gain changes")
    probe.add_argument("--device", type=_device_index, metavar="ID", help="input ID; default: current Windows input")
    probe.add_argument("--sample-rate", type=_positive_integer, metavar="HZ", help="override capture rate before real resampling")
    probe.add_argument("--seconds", type=_finite_range(1, 30), default=8.0, help="bounded diagnostic duration, 1 to 30 seconds; default: 8")
    probe.add_argument("--quiet-seconds", type=_finite_range(0, 10), default=2.0, help="initial quiet baseline, shorter than capture; default: 2")
    probe.add_argument("--stereo", action="store_true", help="separate two-channel probe for channel/cancellation checks; production stays mono")
    probe.add_argument("--compare-backends", action="store_true", help="sequential MME/WASAPI samples only when exact Windows endpoint IDs match")
    probe.add_argument("--check-wake", action="store_true", help="count local Hey Noria detections without transcription, Qwen, or app actions")
    probe.add_argument("--wake-score", type=_finite_range(0, 10, include_minimum=False), default=1.0, help="wake-check keyword boost; default: 1")
    probe.add_argument("--wake-threshold", type=_finite_range(0, 1, include_minimum=False), default=.25, help="wake-check threshold; default: 0.25")
    transcribe = commands.add_parser("transcribe", help="record five seconds and recognize speech entirely offline")
    transcribe.add_argument("--device", type=_device_index, metavar="ID", help="input ID from 'noria devices'")
    transcribe.add_argument("--sample-rate", type=_positive_integer, metavar="HZ", help="override the microphone rate before resampling")
    transcribe.add_argument("--diagnostics", action="store_true", help="show source levels, energy activity, and VAD duration")
    transcribe.add_argument("--gain-db", type=_gain_db, default=0.0, metavar="DB", help="optional recognition-only gain, -30 to +30 dB; default 0")
    transcribe.add_argument("--language", metavar="CODE", default=DEFAULT_LANGUAGE,
                            help="spoken language code for Whisper; default: en; 'auto' detects it")
    transcribe.add_argument("--asr", choices=("parakeet", "whisper"), default=DEFAULT_ASR,
                            help="speech recogniser: parakeet (default) or whisper")
    selection = transcribe.add_mutually_exclusive_group()
    selection.add_argument("--model", choices=tuple(MODEL_DIRS), help=f"locally installed speech model; default: {DEFAULT_MODEL}")
    selection.add_argument("--model-dir", type=Path, metavar="PATH", help="complete local CTranslate2 Whisper model directory")
    hints = transcribe.add_mutually_exclusive_group()
    hints.add_argument("--hints", action="store_true", dest="hints", help="enable vocabulary context; transcripts are never replaced")
    hints.add_argument("--no-hints", action="store_false", dest="hints", help="disable vocabulary hints (default)")
    transcribe.set_defaults(hints=False)
    transcribe.add_argument("--hotwords", metavar="TEXT", help="custom vocabulary instead of defaults; requires --hints")
    compare = commands.add_parser("compare", help="record once and compare Small without and with vocabulary hints")
    comparison_selection = compare.add_mutually_exclusive_group()
    comparison_selection.add_argument("--model", choices=tuple(MODEL_DIRS), help=f"compare this local model's hint settings; default: {DEFAULT_MODEL}")
    comparison_selection.add_argument("--include-small", action="store_true", help="compare both Base and Small on the same audio (legacy four-pass mode)")
    compare.add_argument("--device", type=_device_index, metavar="ID", help="input ID; default: Windows default input")
    compare.add_argument("--sample-rate", type=_positive_integer, metavar="HZ", help="override capture rate before resampling")
    compare.add_argument("--diagnostics", action="store_true", help="show source and recognition diagnostics")
    compare.add_argument("--gain-db", type=_gain_db, default=0.0, metavar="DB", help="recognition gain; default: 0 (no automatic gain)")
    compare.add_argument("--language", metavar="CODE", default=DEFAULT_LANGUAGE,
                         help="spoken language code; default: en; 'auto' detects it")
    compare.add_argument("--hotwords", metavar="TEXT", help="custom context for hinted passes instead of the default vocabulary")
    setup = commands.add_parser("setup-model", help="verify a local Whisper model; download only with --download")
    setup.add_argument("--model", choices=(*MODEL_SOURCES, "parakeet"), default="base",
                       help="model to verify or install: Whisper base (about 148 MB), small (about 486 MB), or "
                            "parakeet (Parakeet TDT 0.6B v3 int8, about 671 MB; the default recogniser); default: base")
    setup.add_argument("--model-dir", type=Path, metavar="PATH", help="directory to verify or install into; default: the model's own directory")
    setup.add_argument("--download", action="store_true", help="explicitly permit the one-time pinned model download if files are missing")
    calibrate = commands.add_parser(
        "calibrate-wake", help="teach Noria how you say the wake phrase (about 8 minutes; all local)")
    calibrate.add_argument("--device", type=_device_index, metavar="ID", help="input ID; default: ask (Enter = Windows default)")
    calibrate.add_argument("--phrase", metavar="TEXT", help='the wake phrase to calibrate (and use from now on); default: the current one, "Hey Noria"')
    calibrate.add_argument("--takes", type=int, choices=range(8, 17), default=10, metavar="N", help="recordings of the phrase, 8 to 16 (6 are learned from, the rest held back for the score); default: 10")
    calibrate.add_argument("--talk-seconds", type=_finite_range(15, 600), default=120.0, metavar="S", help="your normal talk, to check false wakes; default: 120")
    calibrate.add_argument("--room-seconds", type=_finite_range(10, 120), default=30.0, metavar="S", help="room noise, to check false wakes; default: 30")
    calibrate.add_argument("--keep", action="store_true", help="keep the recordings (16 kHz WAV, this PC only) without asking; with --live, the audio of each attempt")
    calibrate.add_argument("--from", dest="source", type=Path, metavar="DIR", help="learn from recordings kept earlier instead of recording")
    calibrate.add_argument("--check", action="store_true", help="print the saved score: held-back takes, false wakes in your talk, false wakes in room noise")
    calibrate.add_argument("--live", action="store_true", help="live check of the saved settings: 10 wake attempts (each traced and logged in wake-live), then 2 minutes of background")
    calibrate.add_argument("--attempts", type=int, choices=range(1, 31), default=10, metavar="N", help="wake attempts for --live; default: 10")
    calibrate.add_argument("--check-seconds", type=_finite_range(10, 1800), default=120.0, metavar="S", help="background for --live; default: 120")
    calibrate.add_argument("--show", action="store_true", help="show the saved wake settings and results")
    calibrate.add_argument("--reset", action="store_true", help="forget the calibration (back to the built-in defaults)")
    calibrate.add_argument("--wake-model-dir", type=Path, metavar="PATH", help="complete local sherpa keyword-spotting directory")
    wake_setup = commands.add_parser("setup-wake", help="verify local wake-phrase assets; download only with --download")
    wake_setup.add_argument("--model-dir", type=Path, metavar="PATH", help="local sherpa keyword-spotting model directory")
    wake_setup.add_argument("--download", action="store_true", help="explicitly permit downloading the configured wake assets")
    voice_setup = commands.add_parser("setup-voice", help="verify local text-to-speech voices; download only with --download")
    voice_setup.add_argument("--engine", required=True, choices=("kokoro",),
                             help="voice engine to verify or install (Kokoro is the only one)")
    voice_setup.add_argument("--model-dir", type=Path, metavar="PATH", help="install or verify a single voice in this directory instead of the default")
    voice_setup.add_argument("--download", action="store_true", help="explicitly permit downloading the pinned voice archive(s) from the sherpa-onnx release")
    voice_setup.add_argument("--from-archive", type=Path, metavar="FILE", help="install from an already downloaded copy of the pinned archive (size and SHA-256 are checked); no network")
    browser_setup = commands.add_parser(
        "setup-browser", help="register the Noria browser bridge's native host for Brave or Chrome (per user, no admin)")
    browser_setup.add_argument("--browser", required=True, choices=("brave", "chrome"), help="browser to set up")
    browser_setup.add_argument("--uninstall", action="store_true", help="remove the registration for that browser")
    browser_setup.add_argument("--check", action="store_true",
                               help="report the registry key, host manifest, host script, Noria pipe and when the "
                                    "extension last started the host; changes nothing")
    memory = commands.add_parser("memory", help="list or forget what Noria remembers (encrypted, this PC only)")
    memory_actions = memory.add_subparsers(dest="memory_action", required=True)
    memory_actions.add_parser("list", help="show every remembered fact and preference with its id")
    forget = memory_actions.add_parser("forget", help="forget one remembered item by its id (see list)")
    forget.add_argument("id")
    clear = memory_actions.add_parser("clear", help="forget everything Noria remembers")
    clear.add_argument("--yes", action="store_true", help="do not ask for confirmation")
    chat = commands.add_parser("chat", help="interactive text chat with the local Ollama service")
    _chat_options(chat)
    _voice_options(chat, speak_default=False)
    voice = commands.add_parser("voice-chat", help="press Enter for each speech-to-text chat turn; add --speak for spoken replies")
    _chat_options(voice)
    _speech_options(voice)
    _voice_options(voice, speak_default=False)
    handsfree = commands.add_parser("handsfree", help='listen locally for "Hey Noria", then capture speech until silence')
    _chat_options(handsfree, keep_alive=HANDSFREE_KEEP_ALIVE)
    _speech_options(handsfree)
    _voice_options(handsfree, speak_default=True)
    handsfree.add_argument("--wake-chime", action=argparse.BooleanOptionalAction, default=True,
                           help="play an acknowledgement after wake when audio output is enabled (default)")
    handsfree.add_argument("--wake-model-dir", type=Path, metavar="PATH", help="complete local sherpa keyword-spotting directory")
    handsfree.add_argument("--wake-phrase", metavar="TEXT", help='what to say to wake Noria; default: the calibrated phrase, else "Hey Noria"')
    handsfree.add_argument("--wake-threshold", type=_finite_range(0, 1), help="keyword detection threshold, 0 to 1; default: from 'noria calibrate-wake', else 0.25")
    handsfree.add_argument("--wake-score", type=_finite_range(0, 10, include_minimum=False), help="keyword boost, greater than 0 to 10; default: from 'noria calibrate-wake', else 1")
    handsfree.add_argument("--wake-cooldown", type=_finite_range(0, 30), default=2.0, metavar="SECONDS", help="minimum interval between wake activations; default: 2")
    handsfree.add_argument("--end-silence", type=_finite_range(.1, 3), default=.8, metavar="SECONDS", help="sustained silence before ending a turn; default: 0.8")
    handsfree.add_argument("--initial-timeout", type=_finite_range(.5, 15), default=5.0, metavar="SECONDS", help="wait for speech after wake; default: 5")
    handsfree.add_argument("--max-utterance", type=_finite_range(1, 30), default=15.0, metavar="SECONDS", help="discard speech exceeding this duration; default: 15")
    handsfree.add_argument("--pre-roll", type=_finite_range(0, 2), default=0.0, metavar="SECONDS", help="audio kept from before the wake detection; default: 0 (it is mostly the wake phrase, "
                                "which Parakeet hears as a word such as 'Well')")
    handsfree.add_argument("--vad-threshold", type=_finite_range(.01, 1), default=.5, help="speech activity threshold, 0.01 to 1; default: 0.5")
    # Mirrors noria.handsfree.FOLLOW_UP_SECONDS (tested); not imported so parsing stays lightweight.
    handsfree.add_argument("--follow-up", type=_follow_up_seconds, default=3.0, metavar="SECONDS",
                           help="after Noria asks a question, listen this long for an answer without the wake word; 0 disables; default: 3 "
                                "(a yes/no confirmation always gets at least 8)")
    # Mirrors noria.handsfree.CONVERSATION_SECONDS (tested).
    handsfree.add_argument("--conversation", type=_conversation_seconds, default=30.0, metavar="SECONDS",
                           help='after a command, keep taking commands without the wake word until you say "goodbye" '
                                "or are quiet this long; 0 means one command per wake word; default: 30")
    handsfree.add_argument("--push-to-talk", type=_push_to_talk, default="auto", metavar="KEYS|auto|off",
                           help="global hotkey that starts listening like the wake word; auto (default) uses the first "
                                "free one of ctrl+alt+space, ctrl+alt+q, ctrl+alt+f9; off disables")
    return parser


def _format_levels(levels: AudioLevels) -> str:
    return (
        f"Peak {levels.peak:6.1%} ({levels.peak_dbfs:6.1f} dBFS) | "
        f"RMS {levels.rms:6.1%} ({levels.rms_dbfs:6.1f} dBFS)"
    )


def _show_progress(elapsed: float, levels: AudioLevels) -> None:
    message = f"{elapsed:3.1f}/{RECORD_SECONDS}s | {_format_levels(levels)}"
    if sys.stdout.isatty():
        print(f"\r{message}", end="", flush=True)


def _report_capture(result: Recording) -> None:
    if sys.stdout.isatty():
        print()
    if result.device_info is not None:
        device = result.device_info
        name = " ".join(device.name.split())
        print(f"Input {device.index}: {name} ({device.host_api}).")
    print(f"Captured {result.duration:.1f}s, {result.frames} mono int16 samples at {result.sample_rate} Hz.")
    print(_format_levels(result.levels))
    if result.levels.peak == 0:
        print("Warning: no signal detected. Check mute, input level, and selected microphone.")
    if result.levels.clipped_samples:
        print(f"Warning: {result.levels.clipped_samples} samples reached full scale; lower microphone gain.")
    if result.overflow_count:
        print(f"Warning: input overflow in {result.overflow_count} blocks; some audio was lost. Close busy apps and retry.")


def _report_diagnostics(result: Recording) -> None:
    diagnostic = analyze_audio(result.pcm, result.sample_rate)
    print("Source diagnostics (before gain/resampling; 20 ms energy heuristic, not speech VAD):")
    print(
        f"  Quiet-frame RMS (p20): {diagnostic.quiet_frame_rms_dbfs:.1f} dBFS | "
        f"Louder-frame RMS (p90): {diagnostic.p90_frame_rms_dbfs:.1f} dBFS"
    )
    print(
        f"  Energy-active audio: {diagnostic.active_fraction:.1%} | "
        f"Active-frame RMS: {diagnostic.active_rms_dbfs:.1f} dBFS | "
        f"Gate: {diagnostic.activity_threshold_dbfs:.1f} dBFS"
    )
    print(f"  Source samples at full scale: {diagnostic.levels.clipped_samples}")
    if diagnostic.p90_frame_rms_dbfs < -45:
        print("  Input is quiet. Compare microphone IDs and Windows input gain while speaking across the five seconds.")
    if not diagnostic.active_fraction:
        print("  No audio crossed the energy gate; quiet speech can still be present.")


def _report_transcript(transcript: Transcript, *, diagnostics: bool, gain_db: float) -> None:
    if diagnostics:
        print(
            f"Whisper input: 16000 Hz mono, gain {gain_db:+g} dB | "
            f"Peak {transcript.input_peak_dbfs:.1f} dBFS | RMS {transcript.input_rms_dbfs:.1f} dBFS"
        )
        print(f"VAD-retained audio (including padding): {transcript.speech_seconds:.2f}s")
        if transcript.language:
            print(f"Language: {transcript.language} (model probability {transcript.language_probability:.1%})")
    if transcript.saturated_samples:
        print(f"Warning: {transcript.saturated_samples} recognition-input samples reached full scale; reduce --gain-db or microphone gain.")
    if transcript.text:
        print(f"Recognized text: {transcript.text}")
    else:
        print("No speech recognized. Check the selected microphone and try --diagnostics or --language en.")


def memory_command(args, store=None) -> int:
    """noria memory list | forget <id> | clear [--yes]."""
    from noria.memory.store import MemoryError_, MemoryStore
    try:
        store = store if store is not None else MemoryStore()
        if args.memory_action == "list":
            entries = store.entries()
            if not entries:
                print("Noria remembers nothing.")
            for entry in entries:
                print(f"{entry.id}  {entry.text}")
            print(f"Stored encrypted for this Windows user in {store.path}")
            return 0
        if args.memory_action == "forget":
            entry = store.forget(args.id)
            if entry is None:
                print(f"No remembered item has the id {args.id}.", file=sys.stderr)
                return 1
            print(f"Forgot {entry.id}: {entry.text}")
            return 0
        if not args.yes:
            try:
                answer = input("Forget everything Noria remembers? Type yes to confirm: ")
            except EOFError:
                answer = ""
            if answer.strip().casefold() != "yes":
                print("Nothing was forgotten.")
                return 1
        print(f"Forgot {store.clear()} remembered items.")
        return 0
    except (MemoryError_, OSError) as exc:
        print(f"Memory error: {exc}", file=sys.stderr)
        return 1


_CAPTURE_COMMANDS = frozenset({"handsfree", "voice-chat", "calibrate-wake", "mic-levels",
                               "mic-test", "transcribe", "compare"})
_NOT_ACQUIRED = object()
_capture_handle = _NOT_ACQUIRED


def _uses_capture(args):
    if args.command != "calibrate-wake":
        return args.command in _CAPTURE_COMMANDS
    return not (args.show or args.reset or args.check or (args.source and not args.live))


def main(argv: Sequence[str] | None = None) -> int:
    global _capture_handle
    _configure_output()
    parser = _parser()
    args = parser.parse_args(argv)
    # Once: %LOCALAPPDATA%\Aqua (the old name) is copied and verified before anything reads the data folder.
    from noria.migrate import run_once
    run_once(lambda message: print(message, file=sys.stderr))
    hotwords = DEFAULT_HOTWORDS
    if args.command in ("transcribe", "compare", "voice-chat", "handsfree") and args.hotwords is not None:
        if args.command in ("transcribe", "voice-chat", "handsfree") and not args.hints:
            parser.error("--hotwords requires --hints; omit custom hotwords when hints are disabled")
        try:
            hotwords = normalize_hotwords(args.hotwords)
        except ValueError as exc:
            parser.error(str(exc))
    if args.command in ("transcribe", "compare", "voice-chat", "handsfree"):
        if args.language.casefold() == "auto":
            args.language = None  # Whisper detects the language (about twice as slow).
    if args.command in ("transcribe", "voice-chat", "handsfree") and args.asr == "parakeet":
        whisper_only = [flag for flag, used in (
            ("--speech-model", getattr(args, "speech_model", None)), ("--speech-model-dir", getattr(args, "speech_model_dir", None)),
            ("--model", getattr(args, "model", None) if args.command == "transcribe" else None),
            ("--model-dir", getattr(args, "model_dir", None) if args.command == "transcribe" else None),
            ("--hints", args.hints), ("--hotwords", args.hotwords)) if used]
        if whisper_only:
            parser.error(f"{', '.join(whisper_only)} apply to Whisper only; add --asr whisper "
                         "(Parakeet uses no hotwords: they lowered its accuracy)")
    if args.command == "memory":
        return memory_command(args)
    if _uses_capture(args) and _capture_handle is _NOT_ACQUIRED:
        from noria.audio.lease import CaptureBusy, CaptureUnavailable, acquire
        try:
            _capture_handle = acquire()
        except (CaptureBusy, CaptureUnavailable) as exc:
            print(str(exc), file=sys.stderr)
            return 1
    try:
        if args.command == "mic-levels":
            if not args.check_wake and (args.wake_score != 1.0 or args.wake_threshold != .25):
                parser.error("--wake-score and --wake-threshold require --check-wake for mic-levels")
            options = {}
            if args.compare_backends:
                options["compare_backends"] = True
            if args.check_wake:
                options.update(check_wake=True, wake_score=args.wake_score, wake_threshold=args.wake_threshold)
            return run_level_probe(
                device=args.device, sample_rate=args.sample_rate,
                seconds=args.seconds, quiet_seconds=args.quiet_seconds, stereo=args.stereo,
                **options,
            )
        if args.command in ("chat", "voice-chat", "handsfree"):
            try:
                settings = GenerationSettings(
                    temperature=args.temperature, num_predict=args.max_tokens, num_ctx=args.context_size,
                    thinking=args.thinking, seed=args.seed,
                    top_p=args.top_p, top_k=args.top_k,
                    presence_penalty=args.presence_penalty, repeat_penalty=args.repeat_penalty,
                )
            except ValueError as exc:
                parser.error(str(exc))
            from noria.brain.ollama import set_gpu_layers
            if args.gpu_layers != "all":
                set_gpu_layers(args.gpu_layers)
            common = {
                "model": args.model, "settings": settings, "timeout": args.timeout,
                "max_turns": args.max_turns, "max_chars": args.history_chars,
                "diagnostics": args.diagnostics,
                "speak": args.speak, "tts_engine": args.tts_engine, "voice": args.voice,
                "voice_model_dir": args.voice_model_dir, "speech_rate": args.speech_rate,
                "tts_threads": args.tts_threads,
                "llm_threads": (args.llm_threads if args.llm_threads != "auto"
                                else SPEAKING_LLM_THREADS if args.speak and args.tts_engine != "none" else None),
                "keep_alive": args.keep_alive,
            }
            if args.allow_text_entry:
                print("Note: --allow-text-entry is no longer needed and is ignored; the action engine types "
                      "text with its own confirmations.", file=sys.stderr)
            if args.no_lookup:
                common["lookup"] = False
            if args.no_memory:
                common["memory"] = False
            if args.interpret == "off":
                common["interpret"] = False
            if args.confident == "off":
                common["confident"] = False
            if args.command == "chat":
                return run_text_chat(**common)
            speech_path = (resolve_model_dir(args.speech_model, args.speech_model_dir)
                           if args.asr == "whisper" else None)
            speech_options = dict(
                **common, speech_model_dir=speech_path, device=args.device, asr=args.asr,
                sample_rate=args.sample_rate, gain_db=args.gain_db, language=args.language,
                hotwords=hotwords if args.hints else None,
            )
            if args.command == "voice-chat":
                return run_voice_chat(**speech_options)
            return run_handsfree(
                **speech_options, wake_model_dir=args.wake_model_dir,
                wake_chime=args.wake_chime,
                wake_threshold=args.wake_threshold, wake_score=args.wake_score,
                wake_phrase=args.wake_phrase, wake_calibration=True,
                wake_cooldown=args.wake_cooldown, end_silence=args.end_silence,
                initial_timeout=args.initial_timeout, max_utterance=args.max_utterance,
                pre_roll=args.pre_roll, vad_threshold=args.vad_threshold,
                follow_up=args.follow_up, conversation=args.conversation, push_to_talk=args.push_to_talk, preload=True,
            )
        if args.command == "setup-browser":
            from noria.browser.setup import run as setup_browser
            return setup_browser(args.browser, remove=args.uninstall, check_only=args.check)
        if args.command == "setup-voice":
            from noria.voice.engines import VoiceError
            from noria.voice.setup import notices
            try:
                for note in notices(args.engine):
                    print(f"Licence: {note}")
                paths = setup_voice(args.engine, download=args.download, model_dir=args.model_dir,
                                    archive=args.from_archive)
            except VoiceError as exc:
                print(f"Voice setup error: {exc}", file=sys.stderr)
                return 1
            for path in paths:
                print(f"Offline voice ready: {path}")
            return 0
        if args.command == "calibrate-wake":
            return calibrate_wake(args)
        if args.command == "setup-wake":
            from noria.wake.models import WakeError
            try:
                path = setup_wake_model(args.model_dir, download=args.download)
            except WakeError as exc:
                print(f"Wake setup error: {exc}", file=sys.stderr)
                return 1
            print(f"Offline Hey Noria wake assets ready: {path}")  # The model spells any wake phrase.
            return 0
        if args.command == "setup-model" and args.model == "parakeet":
            from noria.speech import parakeet
            target = args.model_dir if args.model_dir is not None else parakeet.PARAKEET_DIR
            if args.download:
                print(f"Setting up Parakeet TDT 0.6B v3 int8 at {target} (about {parakeet.APPROXIMATE_MB} MB if "
                      f"missing) from {parakeet.REPO} at revision {parakeet.REVISION[:12]}; every file is "
                      "checked against its pinned SHA-256.")
            path = parakeet.setup(target, download=args.download)
            print(f"Offline Parakeet model ready: {path} (NVIDIA, CC-BY-4.0: {parakeet.MODEL_PAGE})")
            return 0
        if args.command == "setup-model":
            model_dir = args.model_dir if args.model_dir is not None else MODEL_DIRS[args.model]
            if args.download:
                size = MODEL_SOURCES[args.model].approximate_mb
                print(f"Setting up the approved multilingual {args.model} model at {model_dir} (approximately {size} MB if missing).")
            path = setup_model(model_dir, download=args.download, model=args.model)
            print(f"Offline {args.model} model ready: {path}")
            return 0
        if args.command == "devices":
            devices = list_devices(include_output=args.all)
            if not devices:
                print("No audio inputs found. Connect a microphone and check Windows audio settings.", file=sys.stderr)
                return 1
            for device in devices:
                marker = "*" if device.is_default_input else " "
                name = " ".join(device.name.split())
                print(
                    f"{marker} {device.index:3} | {name} | {device.host_api} | "
                    f"in: {device.input_channels}, out: {device.output_channels} | "
                    f"{device.default_sample_rate:g} Hz"
                )
            print("* = default input; IDs may change after devices are reconnected.")
            return 0
        recognizer = None
        comparison_models = []
        if args.command == "transcribe":
            # Validate and load before capturing, so setup failures never open
            # the microphone or discard a sentence while waiting for a model.
            if args.asr == "parakeet":
                from noria.speech.parakeet import PARAKEET_DIR, ParakeetRecognizer
                print(f"Loading the local Parakeet speech model from {PARAKEET_DIR} (CPU INT8; offline).")
                recognizer = ParakeetRecognizer()
            else:
                model_dir = resolve_model_dir(args.model, args.model_dir)
                print(f"Loading the local speech model from {model_dir} (CPU INT8; offline).")
                recognizer = OfflineRecognizer(model_dir)
            if args.hints:
                print("Vocabulary hints enabled as recognition context.")
        elif args.command == "compare":
            if args.include_small:
                paths = {"base": MODEL_DIRS["base"], "small": MODEL_DIRS["small"]}
            else:
                selected = args.model or DEFAULT_MODEL
                paths = {selected: resolve_model_dir(args.model)}
            print("Preparing local comparison models (CPU INT8; offline).")
            comparison_models = load_models(paths)
            for model in comparison_models:
                print(f"Model {model.name}: loading {model.load_seconds:.3f}s | {model.model_dir}")
        print(f"Recording {RECORD_SECONDS} seconds locally. Speak into the microphone. Ctrl+C cancels.")
        result = record_test(device=args.device, sample_rate=args.sample_rate, on_progress=_show_progress)
        _report_capture(result)
        if args.diagnostics:
            _report_diagnostics(result)
        if recognizer is not None:
            options = {"gain_db": args.gain_db, "language": args.language}
            if args.hints:
                options["hotwords"] = hotwords
            transcript = recognizer.transcribe(result.pcm, result.sample_rate, **options)
            _report_transcript(transcript, diagnostics=args.diagnostics, gain_db=args.gain_db)
        if comparison_models:
            passes = compare_recording(
                result, comparison_models, hotwords=hotwords, language=args.language, gain_db=args.gain_db
            )
            for comparison in passes:
                state = "with hints" if comparison.hints_enabled else "without hints"
                print(f"\n{comparison.model_name.title()} {state}:")
                _report_transcript(comparison.transcript, diagnostics=args.diagnostics, gain_db=args.gain_db)
                print(
                    f"Transcription: {comparison.transcription_seconds:.3f}s | "
                    f"Captured audio: {comparison.audio_seconds:.3f}s | "
                    f"RTF: {comparison.real_time_factor:.3f}"
                )
            print("All passes used the same in-memory capture. Each model was loaded once.")
            print("Transcription time includes resampling and VAD; later passes can benefit from caches.")
        print("Audio was kept in process memory only; no recording was saved.")
        return 0
    except AudioError as exc:
        if sys.stdout.isatty():
            print()
        print(f"Audio error: {exc}", file=sys.stderr)
        return 1
    except SpeechError as exc:
        print(f"Speech setup/recognition error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nMicrophone test cancelled; the microphone was released and no recording was saved.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
