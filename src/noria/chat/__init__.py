"""Interactive coordination for local text and push-to-record voice chat.

Every input mode uses the action engine (noria.agent): a tool registry with risk tiers, host
confirmations and verified tool results. Speech capture stays separate from the engine.

This package holds the two front ends that ``noria chat`` and ``noria voice-chat`` run; the
pieces they share with hands-free live in:

- ``session``: Ollama and the action engine for one session, and rendering each turn
- ``speech``: recogniser choice and loading, transcription, transcript preparation
- ``diagnostics``: everything ``--diagnostics`` prints
- ``commands``: the slash commands
"""

from pathlib import Path
import sys
from time import perf_counter

from noria.audio.backend import AudioError
from noria.audio.recording import RECORD_SECONDS, record_test
from noria.brain.ollama import DEFAULT_CHAT_MODEL, DEFAULT_KEEP_ALIVE, GenerationSettings
from noria.speech.models import SpeechError
from noria.speech.parakeet import ParakeetRecognizer
from noria.speech.recognizer import OfflineRecognizer
from noria.speech.reliability import transcript_rejection_reason

from .commands import _control_command, _help, memory_slash
from .diagnostics import (
    _generation_rate, _report_server_metrics, _report_session_settings, _speech_diagnostics, memory_diagnostics,
)
from .session import (
    ENGINES, _check_engine, _close_speaker, _open_speaker, _respond_agent, _respond_turn, _start, _start_agent,
    _start_session,
)
from .speech import (
    ASR_CHOICES, DEFAULT_ASR, _transcribe_recording, load_recognizer, prepare_spoken, prepare_typed, recognizer_name,
)


class _Announcer:
    """Text chat waits in input(), so timers, alarms, reminders and countdown warnings are announced from a
    background thread: printed (and spoken) between turns, never while one runs."""

    def __init__(self, agent, speaker, interval: float = .5):
        import threading
        self.agent, self.speaker, self.interval = agent, speaker, interval
        self.idle = threading.Event()
        self.idle.set()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="noria-announcer", daemon=True)

    def start(self) -> "_Announcer":
        if hasattr(self.agent, "countdown_announcement"):
            self._thread.start()
        return self

    def _run(self) -> None:
        while not self._stop.wait(self.interval):
            if not self.idle.is_set():
                continue
            try:
                message = self.agent.countdown_announcement()
            except Exception:  # noqa: BLE001 - an announcement must never end the chat
                continue
            if not message:
                continue
            print(f"\nNoria: {message}\nYou: ", end="", flush=True)
            if self.speaker is not None:
                try:
                    self.speaker.feed(message)
                    self.speaker.finish_turn()
                except Exception:  # noqa: BLE001
                    pass

    def stop(self) -> None:
        self._stop.set()


def run_text_chat(
    *,
    model: str = DEFAULT_CHAT_MODEL,
    settings: GenerationSettings | None = None,
    timeout: float = 120.0,
    max_turns: int = 8,
    max_chars: int = 12000,
    diagnostics: bool = False,
    speak: bool = False,
    tts_engine: str = "kokoro",
    voice: str | None = None,
    voice_model_dir: Path | None = None,
    speech_rate: float = 1.0,
    keep_alive: str = DEFAULT_KEEP_ALIVE,
    tts_threads: int | None = None,
    llm_threads: int | None = None,
    engine: str = "new",
    lookup: bool = True,
    memory: bool = True,
    interpret: bool = True,
    confident: bool = True,
) -> int:
    """Run multiple local text turns until a command, EOF, or prompt Ctrl+C."""
    _check_engine(engine)
    speaker = None
    agent = None
    try:
        agent = _start_session(model=model, timeout=timeout, max_turns=max_turns, max_chars=max_chars,
                               settings=settings, keep_alive=keep_alive, llm_threads=llm_threads,
                               lookup=lookup, memory=memory, **({} if interpret else {"interpret": False}),
                               **({} if confident else {"confident": False}))
        if agent is None:
            return 1
        speaker = _open_speaker(speak=speak, tts_engine=tts_engine, voice=voice,
                                voice_model_dir=voice_model_dir, speech_rate=speech_rate,
                                tts_threads=tts_threads)
        _help(voice=False)
        announcer = _Announcer(agent, speaker).start()
        while True:
            try:
                text = input("You: ").strip()
            except (EOFError, KeyboardInterrupt):
                agent.cancel_pending()
                print("\nChat ended.")
                return 0
            memory_line = memory_slash(text)
            if memory_line is not None:
                _respond_turn(agent, memory_line, diagnostics=diagnostics, speaker=speaker)
                continue
            command = _control_command(text, agent, voice=False)
            if command == "quit":
                return 0
            if command == "continue" or not text:
                continue
            announcer.idle.clear()
            try:
                _respond_turn(agent, prepare_typed(text, diagnostics=diagnostics), diagnostics=diagnostics,
                              speaker=speaker)
            finally:
                announcer.idle.set()
    except KeyboardInterrupt:
        print("\nChat ended.")
        return 0
    finally:
        if "announcer" in locals():
            announcer.stop()
        _close_speaker(speaker)


def run_voice_chat(
    *,
    model: str = DEFAULT_CHAT_MODEL,
    settings: GenerationSettings | None = None,
    timeout: float = 120.0,
    max_turns: int = 8,
    max_chars: int = 12000,
    speech_model_dir: Path | None = None,
    device: int | None = None,
    sample_rate: int | None = None,
    gain_db: float = 0.0,
    language: str | None = "en",
    hotwords: str | None = None,
    diagnostics: bool = False,
    asr: str = "whisper",  # The CLI passes --asr (default parakeet); direct callers keep Whisper.
    speak: bool = False,
    tts_engine: str = "kokoro",
    voice: str | None = None,
    voice_model_dir: Path | None = None,
    speech_rate: float = 1.0,
    keep_alive: str = DEFAULT_KEEP_ALIVE,
    tts_threads: int | None = None,
    llm_threads: int | None = None,
    engine: str = "new",
    lookup: bool = True,
    memory: bool = True,
    interpret: bool = True,
    confident: bool = True,
) -> int:
    """Load speech once, then capture and recognize each deliberate Enter turn."""
    _check_engine(engine)
    speaker = None
    try:
        agent = _start_session(model=model, timeout=timeout, max_turns=max_turns, max_chars=max_chars,
                               settings=settings, keep_alive=keep_alive, llm_threads=llm_threads,
                               lookup=lookup, memory=memory, **({} if interpret else {"interpret": False}),
                               **({} if confident else {"confident": False}))
        if agent is None:
            return 1
        started = perf_counter()
        try:
            recognizer = load_recognizer(asr, speech_model_dir, whisper=OfflineRecognizer, parakeet=ParakeetRecognizer)
        except SpeechError as exc:
            print(f"Speech setup error: {exc}", file=sys.stderr)
            return 1
        load_seconds = perf_counter() - started
        if diagnostics:
            print(f"Speech model loading: {load_seconds:.3f}s ({recognizer_name(recognizer)}; once per session; "
                  "CPU INT8)")
        speaker = _open_speaker(speak=speak, tts_engine=tts_engine, voice=voice,
                                voice_model_dir=voice_model_dir, speech_rate=speech_rate,
                                tts_threads=tts_threads)
        _help(voice=True)
        while True:
            try:
                text = input("Press Enter to record (/help, /clear, /quit): ").strip()
            except (EOFError, KeyboardInterrupt):
                agent.cancel_pending()
                print("\nVoice chat ended.")
                return 0
            command = _control_command(text, agent, voice=True)
            if command == "quit":
                return 0
            if command == "continue":
                continue

            if text:
                agent.cancel_pending()
                print("Press Enter to record, or type /help, /clear, or /quit.")
                continue
            if speaker is not None:
                speaker.stop()  # Never record Noria's own voice.
            try:
                print(f"Recording {RECORD_SECONDS} seconds. Speak now. Ctrl+C cancels this turn.", flush=True)
                capture_started = perf_counter()
                recording = record_test(device=device, sample_rate=sample_rate)
                capture_seconds = perf_counter() - capture_started
                transcript = _transcribe_recording(
                    recognizer, recording, capture_seconds=capture_seconds,
                    gain_db=gain_db, language=language, hotwords=hotwords,
                    diagnostics=diagnostics,
                )
                reason = transcript_rejection_reason(recording, transcript)
                if reason is not None:
                    agent.cancel_pending()
                    print(f"Skipped: {reason}")
                    continue
            except (AudioError, SpeechError) as exc:
                agent.cancel_pending()
                print(f"Voice turn error: {exc}", file=sys.stderr)
                continue
            except KeyboardInterrupt:
                agent.cancel_pending()
                print("\nVoice turn cancelled; no message was sent.")
                continue

            spoken = prepare_spoken(transcript.text, agent, diagnostics=diagnostics)
            _respond_turn(agent, spoken, diagnostics=diagnostics, speaker=speaker)

    except KeyboardInterrupt:
        print("\nVoice chat ended.")
        return 0
    finally:
        _close_speaker(speaker)


# What hands-free, the CLI and the tests use from noria.chat (unchanged by the split into modules).
__all__ = [
    "ASR_CHOICES", "DEFAULT_ASR", "ENGINES", "load_recognizer", "memory_diagnostics", "memory_slash", "prepare_spoken",
    "prepare_typed", "recognizer_name", "run_text_chat", "run_voice_chat",
    "_check_engine", "_close_speaker", "_control_command", "_generation_rate", "_help", "_open_speaker",
    "_report_server_metrics", "_report_session_settings", "_respond_agent", "_respond_turn", "_speech_diagnostics",
    "_start", "_start_agent", "_start_session", "_transcribe_recording",
]
