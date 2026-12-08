"""Wake-gated, bounded audio turns feeding Noria's existing voice/chat path."""

from collections import deque
from dataclasses import dataclass, replace
from math import ceil, isfinite
from pathlib import Path
import re
import sys
import time
from time import perf_counter

from noria import chat
from noria.audio.backend import AudioError
from noria.audio.console import ConsoleCommands
from noria.audio.levels import measure_levels
from noria.audio.recording import Recording
from noria.audio.streaming import FRAME_SAMPLES, SAMPLE_RATE, MicrophoneFailure, MicrophoneStream
from noria.audio.vad import StreamingVad, UtteranceCollector, UtteranceConfig
from noria.brain.ollama import DEFAULT_CHAT_MODEL, GenerationSettings
from noria.speech.models import SpeechError
from noria.speech.parakeet import ParakeetRecognizer
from noria.speech.recognizer import OfflineRecognizer
from noria.speech.reliability import transcript_rejection_reason
from noria.wake.keyword import WAKE_PHRASE, SherpaWakeDetector
from noria.wake.phrase import leading_pattern
from noria.wake.settings import WakeSettings
from noria.wake.models import WakeError

# After Noria asks a question, listen this long for an answer without the wake
# word. The window opens only once playback has fully finished plus a short
# tail, counted in microphone frames so Noria never hears its own last syllable.
FOLLOW_UP_SECONDS = 3.0
# Conversation mode: after a command, keep listening without the wake word until the user says goodbye or is
# quiet this long; 0 means one command per wake word.
CONVERSATION_SECONDS = 30.0
GOODBYE_REPLY = "Goodbye."
# The conversation is listened to in slices of at most this much silence (re-armed until it ends), so a command
# that starts late in a slice still fits inside the capture cap (max_utterance) instead of being cut off.
CONVERSATION_SLICE_SECONDS = 5.0
# A confirmation ("Delete Thesis Abstract? Yes or no.") gets longer: people think before agreeing to an action,
# and a lost answer means asking again (live: "no answer detected" for a spoken yes).
CONFIRM_ANSWER_SECONDS = 8.0
# A short command ("pause", "close Brave") ends after this much silence; longer speech keeps end_silence.
SHORT_END_SILENCE = .45
# A gap of up to this much lost audio inside a capture keeps the capture (a few PortAudio blocks during CPU
# load); a longer one discards it, since words may be missing.
SMALL_GAP_SECONDS = .25
FOLLOW_UP_TAIL_SECONDS = .25
FOLLOW_UP_TAIL_FRAMES = ceil(FOLLOW_UP_TAIL_SECONDS * SAMPLE_RATE / FRAME_SAMPLES)
# Spoken commands arrive minutes apart; keep the model loaded between them.
HANDSFREE_KEEP_ALIVE = "30m"
# Microphone recovery: reopen the input after a failure; give up after REOPEN_LIMIT failures
# within REOPEN_WINDOW_SECONDS.
REOPEN_LIMIT = 3
REOPEN_WINDOW_SECONDS = 60.0
REOPEN_PAUSE_SECONDS = .5
GAP_TEXT = {"input_overflow": "input overflow: the audio callback ran late, likely CPU load",
            "queue_full": "the audio queue was full: Noria fell more than 2 s behind"}


def _status(microphone) -> str:
    status = getattr(microphone, "last_status", "")
    return f"; PortAudio: {status}" if isinstance(status, str) and status else ""


def _where(speaking: bool, capturing: bool) -> str:
    if capturing:
        return "during a capture"
    return "while Noria was speaking" if speaking else "while listening for the wake word"


def command_text(text: str, phrases=(WAKE_PHRASE,)) -> str:
    """Remove only a leading wake phrase ("Hey Noria," or "Noria,"), never interpret an action."""
    return leading_pattern(phrases).sub("", text.strip(), count=1).strip()


@dataclass(frozen=True, slots=True)
class FrontendEvent:
    status: str
    samples: object | None = None
    speech_seconds: float = 0.0
    duration: float = 0.0
    detector_seconds: float = 0.0
    follow_up: bool = False
    end_silence: float = 0.0


class HandsfreeFrontend:
    """Only acoustic wake events can arm the post-wake speech collector.

    The one exception is arm_follow_up(), which the session calls only after
    Noria's spoken reply has completely finished: after a question, or while a
    conversation (commands without the wake word, until "goodbye") is open.
    """

    def __init__(self, detector, vad, config: UtteranceConfig, *, cooldown: float = 2.0, chime=None):
        if isinstance(cooldown, bool) or not isinstance(cooldown, (int, float)) or not isfinite(cooldown) or not 0 <= cooldown <= 30:
            raise ValueError("Wake cooldown must be finite and between 0 and 30 seconds.")
        self.detector, self.vad, self.config = detector, vad, config
        self.cooldown = cooldown
        self._next_wake = float("-inf")
        self._pre_roll = deque(maxlen=ceil(config.pre_roll * SAMPLE_RATE / FRAME_SAMPLES))
        self.collector = None
        self.follow_up = False
        self.chime = chime
        self._wake_pending = False

    @property
    def active(self) -> bool:
        return self.collector is not None

    def reset(self) -> None:
        self._wake_pending = False
        self.collector = None
        self.follow_up = False
        self._pre_roll.clear()
        self.detector.reset()
        self.vad.reset()

    def arm_follow_up(self, seconds: float) -> None:
        """Collect an answer without the wake word, with no earlier audio as context."""
        import numpy as np

        # Keep the window inside the utterance cap, so silence ends as
        # "no_speech" (consent kept) rather than "too_long" (turn discarded).
        window = max(.5, min(seconds, self.config.max_utterance - .1))
        self.collector = UtteranceCollector(replace(self.config, initial_timeout=window))
        self.collector.begin(np.empty(0, dtype=np.float32))
        self.follow_up = True
        self._pre_roll.clear()
        self.vad.reset()

    def start_capture(self, *, keep_context: bool = True) -> None:
        """Start capturing a command now: after the wake word, or on the push-to-talk hotkey."""
        import numpy as np

        self._wake_pending = False
        self.collector = UtteranceCollector(self.config)
        context = (np.concatenate(tuple(self._pre_roll)) if self._pre_roll and keep_context
                   else np.empty(0, dtype=np.float32))
        self.collector.begin(context)
        self.follow_up = False
        self._pre_roll.clear()
        self.vad.reset()

    def acknowledge_wake(self) -> None:
        if self.active and self._wake_pending:
            self._wake_pending = False
            if self.chime is not None:
                self.chime.play_once()

    def feed(self, frame, *, now: float, keep_context: bool = True) -> FrontendEvent | None:
        """``keep_context=False`` (used while Noria is speaking) means a wake
        starts a capture without pre-roll, so no playback audio reaches Whisper."""
        import numpy as np

        if self.chime is not None:
            # A completed or cancelled turn may leave the acknowledgement
            # audible briefly. Only an already-armed collector feeds during it.
            if self.collector is None and self.chime.output_active():
                return None
            frame = self.chime.remove_echo(frame)
        if self.collector is not None:
            event = self.collector.push(frame, self.vad.probability(frame))
            if event is None:
                return None
            follow_up, self.collector, self.follow_up = self.follow_up, None, False
            return FrontendEvent(event.status, event.samples, event.speech_seconds, event.duration,
                                 follow_up=follow_up, end_silence=getattr(event, "end_silence", 0.0))
        self._pre_roll.append(frame.copy())
        started = perf_counter()
        detection = self.detector.feed(frame)
        elapsed = perf_counter() - started
        if detection is None or now < self._next_wake:
            return None
        expected = getattr(self.detector, "phrase", WAKE_PHRASE)
        if not isinstance(expected, str) or detection.keyword.replace("_", " ").casefold() != expected.casefold():
            raise WakeError("The wake detector returned an unexpected keyword; no turn was activated.")
        self._next_wake = now + self.cooldown
        self.start_capture(keep_context=keep_context)
        self._wake_pending = True
        return FrontendEvent("wake", detector_seconds=elapsed)


def _recording(samples, device_info) -> Recording:
    import numpy as np

    pcm = np.rint(np.clip(samples, -1, 1) * 32768).clip(-32768, 32767).astype(np.int16).tobytes()
    return Recording(pcm, SAMPLE_RATE, measure_levels(pcm), 0, device_info)


NOT_READY = "Sorry, I'm not ready: my language model isn't available. The screen says what to do."


def _say(speaker, text: str) -> None:
    """Speak a host sentence (hands-free users may not be looking at the screen)."""
    if speaker is not None:
        speaker.stop()
        speaker.feed(text)
        speaker.finish_turn()


def detector_threshold(wake, explicit):
    return wake.threshold if explicit is None else explicit


def _help(phrase: str = WAKE_PHRASE) -> None:
    print(f'Say "{phrase}", followed by a command or question. No Enter is needed.')
    print(f'Try: "{phrase}, what can you do?"')
    print("Type /clear, /help, or /quit then Enter; Ctrl+C stops speech, cancels a capture, or exits while idle.")


def _answer_window(agent, follow_up: float) -> float:
    """How long to listen for an answer: longer while a confirmation is waiting for it."""
    if agent is not None and (getattr(agent, "pending", None) is not None or getattr(agent, "awaiting_phrase", False)):
        return max(follow_up, CONFIRM_ANSWER_SECONDS)
    return follow_up


class _Preload:
    """Ollama, the action engine (with its app index) and the model, made ready in the background at startup,
    so the first command does not pay for loading them (live: ~8 s). The model is loaded with exactly the
    options every request sends (num_gpu included), so Ollama never reloads it."""

    def __init__(self, start) -> None:
        import threading
        self.agent = None
        self.error = ""
        self._thread = threading.Thread(target=self._run, args=(start,), name="noria-preload", daemon=True)
        self._thread.start()

    def _run(self, start) -> None:
        try:
            self.agent = start()
        except Exception as exc:  # noqa: BLE001 - the first command then starts it the normal way
            self.error = f"{type(exc).__name__}: {exc}"

    def take(self, timeout: float = 60.0):
        self._thread.join(timeout)
        agent, self.agent = self.agent, None
        return agent


_GOODBYE = re.compile(r"^\W*(?:(?:ok(?:ay)?|alright|thanks?|thank\s+you)\W+)?(?:good\s*-?\s*bye|bye(?:[\s-]+bye)?)"
                      r"(?:\W+(?:for\s+now|noria|then))*\W*$", re.I)


def is_goodbye(text: str) -> bool:
    """The whole utterance closes the conversation: "goodbye", "bye Noria", "okay bye for now". Never a request
    that only mentions it ("say goodbye to my friend")."""
    return bool(_GOODBYE.match(text or ""))


def _asked_question(result, agent=None) -> bool:
    """A follow-up answer is expected only after a question or pending confirmation."""
    from noria.voice.text import is_question

    if agent is not None and agent.awaiting_answer:
        return True
    text = getattr(result, "text", None)
    return isinstance(text, str) and is_question(text)


def run_handsfree(
    *, model: str = DEFAULT_CHAT_MODEL, settings: GenerationSettings | None = None,
    timeout: float = 120.0, max_turns: int = 8, max_chars: int = 12000,
    speech_model_dir: Path | None = None, device: int | None = None,
    sample_rate: int | None = None, gain_db: float = 0.0, language: str | None = "en",
    hotwords: str | None = None, diagnostics: bool = False, asr: str = "whisper",
    wake_model_dir: Path | None = None, wake_threshold: float | None = None,
    wake_score: float | None = None, wake_cooldown: float = 2.0,
    wake_phrase: str | None = None, wake_calibration: bool = False,
    end_silence: float = .8, initial_timeout: float = 5.0,
    max_utterance: float = 15.0, pre_roll: float = 0.0, vad_threshold: float = .5,
    speak: bool = False, tts_engine: str = "kokoro", voice: str | None = None,
    wake_chime: bool = True,
    voice_model_dir: Path | None = None, speech_rate: float = 1.0,
    follow_up: float = FOLLOW_UP_SECONDS,
    conversation: float = CONVERSATION_SECONDS,
    keep_alive: str = HANDSFREE_KEEP_ALIVE,
    push_to_talk: str | None = None,
    preload: bool = False,
    short_end_silence: float | None = SHORT_END_SILENCE,
    tts_threads: int | None = None,
    llm_threads: int | None = None,
    engine: str = "new",
    lookup: bool = True,
    memory: bool = True,
    interpret: bool = True,
    confident: bool = True,
) -> int:
    """Load detectors once, use one mic, and never send idle audio to Qwen. After `noria calibrate-wake`, a short window
    that sounds like the user's wake phrase (about 2 s) is checked by the local speech recogniser; nothing else idle is.

    While a reply is being spoken, the microphone feeds only the wake
    detector. A wake stops playback and starts a capture without pre-roll, so
    audio heard during playback never reaches Whisper.
    """
    chat._check_engine(engine)
    speaker = None
    chime = None
    extra = {**({} if interpret else {"interpret": False}), **({} if confident else {"confident": False})}
    agent = None  # The action engine, created with the Ollama client on the first awakened command.

    def clear_consent() -> None:
        if agent is not None:
            agent.cancel_pending()
    try:
        if isinstance(follow_up, bool) or not isinstance(follow_up, (int, float)) or not isfinite(follow_up) \
                or not (follow_up == 0 or .5 <= follow_up <= 10):
            raise ValueError("The follow-up window must be 0 (off) or between 0.5 and 10 seconds.")
        if isinstance(conversation, bool) or not isinstance(conversation, (int, float)) or not isfinite(conversation) \
                or not (conversation == 0 or 5 <= conversation <= 300):
            raise ValueError("The conversation window must be 0 (one command per wake word) or between 5 and 300 seconds.")
        config = UtteranceConfig(
            end_silence=end_silence, initial_timeout=initial_timeout,
            max_utterance=max_utterance, pre_roll=pre_roll, speech_threshold=vad_threshold,
            short_end_silence=None if short_end_silence is None else min(short_end_silence, end_silence),
        )
        generation = settings if settings is not None else GenerationSettings()
        # The wake phrase and what `noria calibrate-wake` chose for this user (the CLI loads it); explicit options win.
        wake = WakeSettings()
        if wake_calibration:
            from noria.wake import settings as wake_settings
            wake = wake_settings.load()
        phrase = " ".join((wake_phrase or wake.phrase).split()) or WAKE_PHRASE
        own = phrase.casefold() == wake.phrase.casefold()
        variants = wake.variants if own else []
        templates = []
        if own and wake.voice_cutoff:
            from noria.wake import settings as wake_settings, verify
            templates = verify.load_templates(wake_settings.templates_path())
        detector = SherpaWakeDetector(
            wake_model_dir, threshold=wake.threshold if wake_threshold is None else wake_threshold,
            score=wake.score if wake_score is None else wake_score, phrase=phrase, variants=variants,
            trailing_blanks=wake.trailing_blanks, **({"learned": wake.learned} if templates and wake.learned else {}))
        phrase = getattr(detector, "phrase", phrase)
        phrases = [phrase, *variants]
        from noria.voice.text import set_wake_phrases
        set_wake_phrases(phrases)
        listening = f'Listening for "{phrase}"...'
        if wake_calibration:
            if wake.calibrated:
                print(f'Wake phrase: "{phrase}" (calibrated {wake.calibrated[:10]}; threshold {detector_threshold(wake, wake_threshold):g}, '
                      f'boost {wake.score if wake_score is None else wake_score:g}'
                      + (f"; also {', '.join(repr(v) for v in variants)}" if variants else "") + ").")
            else:
                print(f'Wake phrase: "{phrase}" (not calibrated; run "noria calibrate-wake" to tune it to your voice).')
            if device is None and wake.device_name:
                from noria.audio.devices import list_devices
                device = next((item.index for item in list_devices() if item.name == wake.device_name), None)
        frontend = HandsfreeFrontend(detector, StreamingVad(), config, cooldown=wake_cooldown)
        started = perf_counter()
        recognizer = chat.load_recognizer(asr, speech_model_dir, whisper=OfflineRecognizer,
                                          parakeet=ParakeetRecognizer)
        if diagnostics:
            print(f"Speech model loading: {perf_counter() - started:.3f}s ({chat.recognizer_name(recognizer)}; "
                  "once per session; CPU INT8)")
        if templates:
            frontend.detector = verify.TwoStageWake(
                detector, StreamingVad(), recognizer, templates, wake.voice_cutoff,
                (lambda check: print(f"Wake check ({check.trigger}): {'wake' if check.woke else 'no'}; voice distance "
                                     f"{check.distance:.2f} of {wake.voice_cutoff:.2f}; {check.seconds:.2f}s", flush=True))
                if diagnostics else None)
        elif wake.voice_cutoff and own:
            print("The saved voice templates are missing or unreadable; the keyword alone wakes Noria. "
                  "Run 'noria calibrate-wake' again.")
        speaker = chat._open_speaker(speak=speak, tts_engine=tts_engine, voice=voice,
                                     voice_model_dir=voice_model_dir, speech_rate=speech_rate,
                                     tts_threads=tts_threads)
        if wake_chime and speak and tts_engine != "none":
            from noria.wake.chime import WakeChime

            chime = WakeChime(device=getattr(getattr(speaker, "player", None), "device", None))
            frontend.chime = chime
        commands = ConsoleCommands()

        def start_agent():
            session = chat._start(model=model, timeout=timeout, settings=generation, keep_alive=keep_alive,
                                  llm_threads=llm_threads)
            if session is None:
                return None
            client, settings_used = session
            made = chat._start_agent(client, model=model, settings=settings_used, max_turns=max_turns,
                                     max_chars=max_chars, lookup=lookup, **({} if memory else {"memory": False}), **extra)
            if made is not None and hasattr(client, "preload"):
                client.preload(model, settings_used)  # Load the model now, with the options every request uses.
            return made

        # The model and the engine load in the background while Noria listens for the wake word (only Noria's own
        # setup is sent to the local Ollama; no audio or text leaves the microphone loop until a command).
        warmup = _Preload(start_agent) if preload else None
        hotkey = None
        if push_to_talk:
            from noria.audio.hotkey import start_push_to_talk
            hotkey, note = start_push_to_talk(push_to_talk)
            print(note, file=sys.stderr if hotkey is None else sys.stdout, flush=True)
        turn = {}                   # Latency parts of the current turn (--diagnostics).
        wake_started = 0.0
        vad_started = False
        follow_up_due = False       # Noria asked a question; open the window after playback.
        tail_frames = 0             # Frames still to skip after playback before opening it.
        report_speech = False       # Print speech timings once playback ends (--diagnostics).
        asked = False               # The window about to open answers a question (not just a conversation).
        conversing_until = 0.0      # Conversation mode: commands need no wake word until then (0: not conversing).
        extend_conversation = False # A command just finished: the conversation runs `conversation` s past its reply.

        def end_conversation() -> None:
            nonlocal conversing_until, extend_conversation
            conversing_until, extend_conversation = 0.0, False

        def speaking() -> bool:
            return speaker is not None and speaker.is_speaking

        def silence(reason: str) -> None:
            nonlocal follow_up_due, report_speech
            follow_up_due = report_speech = False
            if speaker is not None and speaker.is_speaking:
                speaker.stop()
                print(reason, flush=True)

        reopened = False
        failures: deque = deque()  # Times of microphone failures in the last minute.
        while True:
            try:
                with MicrophoneStream(device=device, sample_rate=sample_rate) as microphone:
                    if not reopened:
                        _help(phrase)
                    print(listening, flush=True)
                    while True:
                        try:
                            control = commands.poll()
                            if control is not None:
                                clear_consent()
                                end_conversation()
                                silence("Speech stopped.")
                                if chime is not None:
                                    chime.cancel()
                                microphone.pause()
                                frontend.reset()
                                if control == "/help":
                                    _help(phrase)
                                    command = "continue"
                                else:
                                    command = chat._control_command(control, agent, voice=False)
                                if command == "quit":
                                    return 0
                                if command is None:
                                    print("Use /clear, /help, or /quit; spoken turns require the wake phrase.")
                                microphone.resume()
                                print(listening, flush=True)
                                continue
                            if hotkey is not None and hotkey.pressed() and not frontend.active:
                                # Push-to-talk: exactly like the wake word, without it.
                                silence("Speech stopped.")
                                follow_up_due = False
                                frontend.start_capture(keep_context=False)
                                wake_started, vad_started = perf_counter(), False
                                print(f"Push-to-talk ({hotkey.label}).\nListening...", flush=True)
                                continue
                            frame = microphone.read_frame(timeout=.1)
                            gap = take_gap() if (take_gap := getattr(microphone, "take_gap", None)) else None
                            if gap is not None:
                                # Audio was lost (the input callback ran late, or the queue was full). A small
                                # loss inside a capture is kept (the late block itself is good); a larger one,
                                # or a full queue, discards it, since words may be missing.
                                where = _where(speaking(), frontend.active)
                                lost = getattr(microphone, "take_gap_seconds", lambda: None)()
                                amount = f"about {lost * 1000:.0f} ms" if lost is not None else "an unknown amount"
                                small = gap == "input_overflow" and (lost is None or lost <= SMALL_GAP_SECONDS)
                                if frontend.active and not small:
                                    print(f"Audio was lost ({GAP_TEXT[gap]}; {amount}{_status(microphone)}) {where}; "
                                          "this turn was discarded. Please say it again.", file=sys.stderr, flush=True)
                                    frontend.reset()
                                    continue
                                if frontend.active or diagnostics:
                                    print(f"Microphone: {GAP_TEXT[gap]}; {amount} of audio lost {where}"
                                          f"{'; the capture continues' if frontend.active else ''}.", flush=True)
                                if not frontend.active:
                                    frontend.reset()
                                    continue
                            if frame is None:
                                continue
                            playing = speaking()
                            if report_speech and not playing:
                                report_speech = False
                                chat._speech_diagnostics(speaker, wait=False)
                            if agent is not None and not playing and not frontend.active:
                                reminder = agent.countdown_announcement()
                                if reminder is not None:
                                    # Spoken restart/shutdown countdown; the answer window then hears "cancel".
                                    print(f"Noria: {reminder}", flush=True)
                                    if speaker is not None:
                                        speaker.feed(reminder)
                                        speaker.finish_turn()
                                    if follow_up:
                                        follow_up_due, tail_frames, asked = True, FOLLOW_UP_TAIL_FRAMES, True
                                    continue
                            if frame is None:
                                continue
                            if follow_up_due and not playing and not frontend.active:
                                if tail_frames > 0:
                                    tail_frames -= 1
                                else:
                                    follow_up_due = False
                                    now = perf_counter()
                                    question = asked
                                    if extend_conversation:
                                        if not conversing_until:
                                            print('Still listening; say "goodbye" to go back to the wake word.', flush=True)
                                        conversing_until, extend_conversation = now + conversation, False
                                    window = _answer_window(agent, follow_up) if question else 0.0
                                    if conversing_until - now >= .5:
                                        slice_ = min(conversing_until - now, CONVERSATION_SLICE_SECONDS, max_utterance / 3)
                                        window = max(window, slice_, .5)
                                    if window < .5:
                                        end_conversation()
                                        print(listening, flush=True)
                                    else:
                                        frontend.arm_follow_up(window)
                                        wake_started, vad_started = now, False
                                        if question:
                                            print("Listening for your answer...", flush=True)
                                        if diagnostics:
                                            print(f"Answer window: {window:g}s", flush=True)
                            event = frontend.feed(frame, now=perf_counter(), keep_context=not playing)
                        except KeyboardInterrupt:
                            if speaking() and not frontend.active:
                                # Ctrl+C while Noria talks silences it; pending consent is untouched.
                                silence("\nSpeech stopped.")
                                print(listening, flush=True)
                                continue
                            clear_consent()
                            end_conversation()
                            follow_up_due = False
                            if not frontend.active:
                                print("\nHands-free chat ended.")
                                return 0
                            print("\nVoice turn cancelled; no message was sent.")
                            if chime is not None:
                                chime.cancel()
                            microphone.pause()
                            frontend.reset()
                            microphone.resume()
                            print(listening, flush=True)
                            continue
                        if event is None:
                            if diagnostics and frontend.active and not vad_started and frontend.collector.speech_seconds >= config.min_speech:
                                vad_started = True
                                print(f"VAD: speech started; {perf_counter() - wake_started:.3f}s after wake detection")
                            continue
                        if event.status == "wake":
                            silence("Speech stopped.")
                            frontend.acknowledge_wake()
                            wake_started = perf_counter()
                            vad_started = False
                            print("Wake word detected.\nListening...", flush=True)
                            if diagnostics:
                                print(f"Wake detector: {event.detector_seconds:.4f}s on triggering frame; CPU; cooldown {wake_cooldown:g}s")
                                print(f"Push-to-talk: {hotkey.label if hotkey is not None else 'off'}")
                            continue
                        if event.follow_up and event.status == "no_speech":
                            if agent is not None and getattr(agent, "awaiting_phrase", False) is True:
                                # Silence at step 2 of a delete/uninstall confirmation cancels it.
                                note = agent.pending_cancel_note()
                                agent.cancel_pending()
                                print(f"No answer heard. Noria: {note}", flush=True)
                                if speaker is not None:
                                    speaker.feed(note)
                                    speaker.finish_turn()
                                print(listening, flush=True)
                                continue
                            if perf_counter() < conversing_until - .5:
                                # Still inside the conversation: keep listening without the wake word.
                                follow_up_due, tail_frames, asked = True, 0, False
                                continue
                            # Silence after a question is not a cancelled turn; consent stays as it was.
                            heard = "No command heard; back to the wake word. " if conversing_until else "No answer heard. "
                            end_conversation()
                            print(heard + listening, flush=True)
                            continue
                        capture_seconds = perf_counter() - wake_started
                        microphone.pause()  # Never queue speech or detect wakes during processing.
                        try:
                            if diagnostics:
                                print(f"VAD: {event.status}; capture {event.duration:.3f}s; voiced after wake {event.speech_seconds:.3f}s; silence limit {end_silence:g}s")
                            if event.status != "complete":
                                clear_consent()
                                reason = "no meaningful speech after wake" if event.status == "no_speech" else "maximum utterance length reached; entire turn discarded"
                                print(f"Skipped: {reason}.")
                                continue
                            print("Speech ended.", flush=True)
                            recording = _recording(event.samples, microphone.device_info)
                            asr_started = perf_counter()
                            transcript = chat._transcribe_recording(
                                recognizer, recording, capture_seconds=capture_seconds,
                                gain_db=gain_db, language=language, hotwords=hotwords,
                                diagnostics=diagnostics, text_transform=lambda text: command_text(text, phrases),
                            )
                            turn = {"end_of_speech": event.end_silence, "asr": perf_counter() - asr_started}
                            reason = transcript_rejection_reason(recording, transcript)
                            if reason is not None:
                                clear_consent()
                                print(f"Skipped: {reason}.")
                                continue
                            if is_goodbye(transcript.text):
                                # Closes the conversation: nothing goes to the engine, and anything awaiting a yes
                                # is dropped. Back to the wake word.
                                clear_consent()
                                end_conversation()
                                follow_up_due = False
                                print(f"Noria: {GOODBYE_REPLY}", flush=True)
                                _say(speaker, GOODBYE_REPLY)
                                continue
                            if agent is None and warmup is not None:
                                agent, warmup = warmup.take(), None  # Ready in the background since startup.
                            if agent is None:
                                session = chat._start(model=model, timeout=timeout, settings=generation,
                                                      keep_alive=keep_alive, llm_threads=llm_threads)
                                if session is None:
                                    _say(speaker, NOT_READY)  # _start printed what to do.
                                    continue
                                client, generation = session
                                agent = chat._start_agent(client, model=model, settings=generation,
                                                          max_turns=max_turns, max_chars=max_chars, lookup=lookup,
                                                          **({} if memory else {"memory": False}), **extra)
                                if agent is None:
                                    return 1
                            spoken = chat.prepare_spoken(transcript.text, agent, diagnostics=diagnostics)
                            result = chat._respond_agent(agent, spoken, diagnostics=diagnostics,
                                                         speaker=speaker, wait_for_speech=False)
                            turn["engine"] = getattr(agent, "last_engine_seconds", 0.0)
                            if diagnostics:
                                to_action = turn["end_of_speech"] + turn["asr"] + turn["engine"]
                                print(f"Turn: end of speech {turn['end_of_speech']:.2f}s + ASR {turn['asr']:.2f}s + "
                                      f"engine {turn['engine']:.3f}s = {to_action:.2f}s from end of speech to action")
                            # Playback may continue; the loop resumes wake-only listening meanwhile.
                            report_speech = diagnostics and speaker is not None
                            asked = bool(follow_up) and _asked_question(result, agent)
                            if conversation:
                                extend_conversation = True
                            if asked or conversation:
                                follow_up_due, tail_frames = True, FOLLOW_UP_TAIL_FRAMES
                        except (SpeechError, KeyboardInterrupt) as exc:
                            clear_consent()
                            end_conversation()
                            follow_up_due = False
                            silence("Speech stopped.")
                            message = "Voice turn cancelled" if isinstance(exc, KeyboardInterrupt) else f"Voice turn error: {exc}"
                            print(f"\n{message}; no new action was authorized.", file=sys.stderr)
                        finally:
                            if diagnostics:
                                print(f"Total interaction since wake detection: {perf_counter() - wake_started:.3f}s")
                            frontend.reset()
                            microphone.resume()
                            if conversing_until and not follow_up_due:
                                # A skipped or failed capture inside a conversation: keep listening without the wake word.
                                follow_up_due, tail_frames, asked = True, FOLLOW_UP_TAIL_FRAMES, False
                            if not follow_up_due:
                                print(listening, flush=True)
            except MicrophoneFailure as exc:
                # The input stream failed (no audio for 2 s, device stopped, bad blocks). Discard
                # whatever was being captured, reopen the input and keep listening.
                where = _where(speaking(), frontend.active)
                now = perf_counter()
                failures.append(now)
                if chime is not None:
                    chime.cancel()
                while failures and now - failures[0] > REOPEN_WINDOW_SECONDS:
                    failures.popleft()
                frontend.reset()
                end_conversation()
                follow_up_due = False
                print(f"Microphone problem ({exc.kind}) {where}: {exc}", file=sys.stderr, flush=True)
                if len(failures) >= REOPEN_LIMIT:
                    clear_consent()
                    print(f"Hands-free error: the microphone failed {len(failures)} times within a minute. "
                          "Check the input device and restart hands-free mode.", file=sys.stderr)
                    return 1
                print("Reopening the microphone; any speech in progress was discarded.", flush=True)
                reopened = True
                time.sleep(REOPEN_PAUSE_SECONDS)
    except (WakeError, AudioError, SpeechError, ValueError) as exc:
        clear_consent()
        print(f"Hands-free error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        clear_consent()
        print("\nHands-free chat ended.")
        return 0
    finally:
        if chime is not None:
            chime.cancel()
        chat._close_speaker(speaker)
        if "hotkey" in locals() and hotkey is not None:
            hotkey.close()

