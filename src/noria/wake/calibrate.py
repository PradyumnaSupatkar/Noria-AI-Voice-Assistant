"""``noria calibrate-wake``: learn how this user says the wake phrase, and score the result honestly.

1. The microphone: choose the input, check its level (too quiet, clipping, noisy) and the audio path (native rate ->
   16 kHz mono float for the wake detector and VAD -> 16 kHz int16 for speech recognition, with no gain).
2. Record the wake phrase 10 times, 2 minutes of the user talking normally (without the phrase), and 30 s of the room.
3. The first 6 takes teach the detector (see learn.py): spellings for stage 1, voice templates for stage 2. The other 4
   are held back: they, the talk and the room are then played to the finished detector, so the score is on sound it
   never learned from.

The result is saved for this user (%LOCALAPPDATA%\\Noria\\wake.json and wake-templates.npz). Recordings stay in memory
and are gone when calibration ends, unless the user chooses to keep them (16 kHz WAV files in their own
%LOCALAPPDATA%\\Noria\\wake-recordings folder, which ``--from`` can learn from again). Nothing is sent anywhere.
``--check`` prints the three scores; ``--live`` is a live check on the microphone, with a trace of every attempt kept in
%LOCALAPPDATA%\\Noria\\wake-live (text only; the audio too with ``--keep``).
"""

from dataclasses import asdict, dataclass
from datetime import datetime
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time
import wave

from . import phrase as wake_phrase
from . import settings as wake_settings
from .models import WakeError, validate_model

SAMPLE_RATE = 16000
FRAME = 512
TAKE_SECONDS = 3.5
LEARN_TAKES = 6              # The rest of the takes are held back for the score.
TALK_SECONDS = 120.0
ROOM_SECONDS = 30.0
HINTS = ("naturally", "naturally, a little quieter", "naturally, a little louder", "quickly",
         "slowly", "quietly", "from a bit further away", "naturally, from where you usually sit")
QUIET_DBFS = -42.0           # Louder 20 ms frames of speech below this: too quiet for reliable wakes.
LOW_PEAK_DBFS = -24.0        # The wake phrase said normally peaks below this: the Windows input volume is low
                             # (live: 13 % gave very quiet takes and most missed wakes; about 85 % is normal).
CLIP_DBFS = -1.0
LOW_VOLUME = ("Your microphone volume looks low (Windows input volume). Raise it in Settings > System > Sound > "
              "Input, then try again.")
SOUND_SETTINGS = "ms-settings:sound"


def low_volume(peak_dbfs: float, speech_dbfs: float) -> bool:
    """The phrase, said at a normal volume, peaks too low: the input volume, not the voice, is the problem."""
    return peak_dbfs < LOW_PEAK_DBFS or speech_dbfs < QUIET_DBFS


def offer_sound_settings(console) -> None:
    """Offer to open Settings > System > Sound (its Input section holds the microphone volume)."""
    print(f"  {LOW_VOLUME}")
    if console.ask("  Open that Settings page now? [Y/n] ").casefold() in {"", "y", "yes"} and console.interactive:
        try:
            os.startfile(SOUND_SETTINGS)  # noqa: S606 - a fixed Windows Settings URI
            print("  Opened Settings > System > Sound. Raise the input volume under Input, then come back here.")
        except (AttributeError, OSError):
            print("  Could not open Settings; open Settings > System > Sound > Input yourself.")


def _db(value: float) -> float:
    return 20 * math.log10(value) if value > 0 else -120.0


@dataclass(frozen=True)
class Score:
    """The finished detector on sound it did not learn from."""
    hits: int
    held_back: int
    talk_wakes: int
    talk_seconds: float
    room_wakes: int
    room_seconds: float
    check_seconds: tuple[float, ...] = ()    # Each stage-2 check in which the recogniser ran.

    @property
    def good(self) -> bool:
        return self.held_back > 0 and self.hits >= math.ceil(self.held_back * .75) and not self.talk_wakes and not self.room_wakes


def make_detector(current: wake_settings.WakeSettings, templates, vad, recognizer, *, model_dir=None, on_check=None):
    from .keyword import SherpaWakeDetector
    from .verify import TwoStageWake
    keyword = SherpaWakeDetector(model_dir, threshold=current.threshold, score=current.score, phrase=current.phrase,
                                 variants=current.variants, learned=current.learned, trailing_blanks=current.trailing_blanks)
    return TwoStageWake(keyword, vad, recognizer, templates, current.voice_cutoff, on_check)


def wakes(detector, audio) -> int:
    """How often the detector wakes on a recording."""
    detector.reset()
    return sum(detector.feed(audio[start:start + FRAME]) is not None
               for start in range(0, len(audio) - FRAME + 1, FRAME))


def score(make, held_back, talk, room, lead) -> Score:
    """``make(on_check)`` gives the detector; ``lead`` is quiet room sound put around each take."""
    checks = []
    detector = make(checks.append)
    hits = sum(wakes(detector, pad(take, lead)) > 0 for take in held_back)
    talk_wakes, room_wakes = wakes(detector, talk), wakes(detector, room)
    return Score(hits, len(held_back), talk_wakes, len(talk) / SAMPLE_RATE, room_wakes, len(room) / SAMPLE_RATE,
                 tuple(round(check.seconds, 3) for check in checks if check.asked))


def print_score(result: Score) -> None:
    print(f"  Held-back takes: {result.hits}/{result.held_back} woke Noria.")
    print(f"  Your normal talk: {result.talk_wakes} false wakes in {result.talk_seconds:.0f} s.")
    print(f"  Room noise: {result.room_wakes} false wakes in {result.room_seconds:.0f} s.")
    if result.check_seconds:
        times = sorted(result.check_seconds)
        print(f"  Check time (stage 2): {times[len(times) // 2]:.2f} s typical, {times[-1]:.2f} s slowest.")


# --- Recordings ----------------------------------------------------------------------------------------------------

def pad(take, room):
    """A take with half a second of the room before and a second after, so the detector sees a natural start and
    has the trailing silence it needs to report the phrase."""
    import numpy as np
    room = np.asarray(room, dtype=np.float32)
    if room.size < SAMPLE_RATE * 1.5:
        room = np.zeros(int(SAMPLE_RATE * 1.5), dtype=np.float32) if room.size == 0 else np.resize(room, int(SAMPLE_RATE * 1.5))
    return np.concatenate([room[:SAMPLE_RATE // 2], np.asarray(take, dtype=np.float32), room[SAMPLE_RATE // 2:int(SAMPLE_RATE * 1.5)]])


def write_wav(path: Path, samples) -> None:
    import numpy as np
    pcm = np.rint(np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes()
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(SAMPLE_RATE)
        out.writeframes(pcm)


def read_wav(path: Path):
    import numpy as np
    with wave.open(str(path), "rb") as source:
        if source.getnchannels() != 1 or source.getsampwidth() != 2 or source.getframerate() != SAMPLE_RATE:
            raise WakeError(f"{path.name} is not 16 kHz 16-bit mono.")
        return np.frombuffer(source.readframes(source.getnframes()), dtype="<i2").astype(np.float32) / 32768


def save_recordings(folder: Path, lead, takes, talk, room) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    write_wav(folder / "room.wav", lead)
    for number, take in enumerate(takes, 1):
        write_wav(folder / f"take-{number:02d}.wav", take)
    write_wav(folder / "talk.wav", talk)
    write_wav(folder / "room-noise.wav", room)
    return folder


def load_recordings(folder: Path):
    """(a little room sound, the takes, the talk, the room noise). A folder from before has background.wav as its talk."""
    import numpy as np
    folder = Path(folder)
    takes = [read_wav(path) for path in sorted(folder.glob("take-*.wav"))]
    talk = next((folder / name for name in ("talk.wav", "background.wav") if (folder / name).is_file()), None)
    if not takes or talk is None:
        raise WakeError(f"{folder} has no take-NN.wav and talk.wav recordings from calibrate-wake.")
    nothing = np.zeros(0, dtype=np.float32)
    lead = read_wav(folder / "room.wav") if (folder / "room.wav").is_file() else nothing
    room = read_wav(folder / "room-noise.wav") if (folder / "room-noise.wav").is_file() else lead
    return lead, takes, read_wav(talk), room


# --- The microphone ------------------------------------------------------------------------------------------------

class _Console:
    """Prompts: Enter to go on when a person is at the keyboard; otherwise short timed pauses."""

    def __init__(self) -> None:
        self.interactive = sys.stdin is not None and sys.stdin.isatty()

    def wait(self, text: str) -> None:
        if self.interactive:
            input(f"{text} Press Enter, then speak. ")
        else:
            print(text, flush=True)
            time.sleep(1.5)

    def ask(self, text: str, default: str = "") -> str:
        if not self.interactive:
            return default
        try:
            return input(text).strip()
        except EOFError:
            return default


def _frame_rms(samples, size: int = 320):
    import numpy as np
    usable = len(samples) // size * size
    if not usable:
        return np.zeros(1)
    return np.sqrt(np.mean(np.square(samples[:usable].reshape(-1, size), dtype=np.float64), axis=1))


class _Recorder:
    """One open microphone; native int16 blocks are kept beside the 16 kHz frames to check the audio path."""

    def __init__(self, device, checkpoint=lambda: None) -> None:
        from noria.audio.streaming import MicrophoneStream
        self._native: list = []
        self._keep_native = False
        self._checkpoint = checkpoint
        self.microphone = MicrophoneStream(device=device, on_native_audio=self._observe)

    def _observe(self, pcm: bytes, _rate: int) -> None:
        if self._keep_native:
            self._native.append(pcm)

    def __enter__(self):
        self.microphone.__enter__()
        self.microphone.pause()
        return self

    def __exit__(self, *exc) -> None:
        self.microphone.__exit__(*exc)

    def record(self, seconds: float, *, native: bool = False, on_frame=None):
        """``seconds`` of 16 kHz mono float32 (the exact frames the wake detector and VAD receive)."""
        import numpy as np
        self._native, self._keep_native = [], native
        self.microphone.resume()
        frames, wanted, lost = [], int(seconds * SAMPLE_RATE), 0.0
        try:
            while len(frames) * FRAME < wanted:
                self._checkpoint()
                frame = self.microphone.read_frame(timeout=.2)
                if self.microphone.take_gap() is not None:
                    lost += self.microphone.take_gap_seconds() or .02
                if frame is not None:
                    frames.append(frame)
                    if on_frame is not None:
                        on_frame(frame, len(frames) * FRAME / SAMPLE_RATE)
        finally:
            self.microphone.pause()
            self._keep_native = False
        if lost:
            print(f"  (about {lost * 1000:.0f} ms of audio was lost by the microphone driver during this recording)")
        audio = np.concatenate(frames) if frames else np.zeros(0, dtype=np.float32)
        native_pcm = np.frombuffer(b"".join(self._native), dtype=np.int16) if native else None
        return audio, native_pcm


def choose_device(console: _Console, device: int | None, saved_name: str = "") -> int | None:
    from noria.audio.devices import list_devices
    inputs = list_devices()
    default = next((item for item in inputs if item.is_default_input), None)
    shown = [item for item in inputs if default is None or item.host_api == default.host_api]
    if device is None and saved_name:
        device = next((item.index for item in shown if item.name == saved_name), None)
    print("Microphones:")
    for item in shown:
        marks = [mark for mark, on in (("Windows default", item.is_default_input), ("calibrated", item.name == saved_name)) if on]
        print(f"  {item.index:>2}: {' '.join(item.name.split())}" + (f"  ({', '.join(marks)})" if marks else ""))
    current = device if device is not None else (default.index if default else None)
    answer = console.ask(f"Microphone number [Enter = {current}]: ")
    if answer:
        try:
            chosen = int(answer)
        except ValueError:
            chosen = None
        if chosen is None or chosen not in {item.index for item in inputs}:
            print(f"No microphone {answer!r}; using {current}.")
        else:
            current = chosen
    return current


def level_check(recorder: _Recorder, console: _Console, phrase: str) -> dict:
    """Room noise, speech level and clipping, and the audio path compared stage by stage."""
    import numpy as np
    console.wait("Level check, part 1: stay quiet for 3 seconds.")
    room, room_native = recorder.record(3.0, native=True)
    console.wait(f'Level check, part 2: say "{phrase}, what time is it?" at your normal volume.')
    speech, native = recorder.record(4.0, native=True)
    rate = recorder.microphone.native_sample_rate
    room_rms = float(np.sqrt(np.mean(np.square(room[SAMPLE_RATE // 2:], dtype=np.float64)))) if room.size else 0.0
    loud = float(np.percentile(_frame_rms(speech), 90))
    peak = float(np.max(np.abs(native))) / 32768 if native is not None and native.size else 0.0
    clipped = int(np.sum(np.abs(native.astype(np.int32)) >= 32767)) if native is not None and native.size else 0
    # The audio path: native int16 -> 16 kHz float (wake, VAD) -> 16 kHz int16 (speech recognition, gain 0 dB).
    native_float = native.astype(np.float32) / 32768 if native is not None and native.size else np.zeros(1)
    level_native = _db(float(np.sqrt(np.mean(np.square(native_float, dtype=np.float64)))))
    level_16k = _db(float(np.sqrt(np.mean(np.square(speech, dtype=np.float64)))))
    asr = np.rint(np.clip(speech, -1, 1) * 32768).clip(-32768, 32767).astype(np.int16).astype(np.float32) / 32768
    level_asr = _db(float(np.sqrt(np.mean(np.square(asr, dtype=np.float64)))))
    expected = 4.0 * rate
    report = {
        "device": " ".join(recorder.microphone.device_info.name.split()), "native_rate": rate,
        "room_dbfs": round(_db(room_rms), 1), "speech_dbfs": round(_db(loud), 1), "peak_dbfs": round(_db(peak), 1),
        "clipped": clipped, "snr_db": round(_db(loud) - _db(room_rms), 1),
        "native_to_16k_db": round(level_16k - level_native, 2), "16k_to_asr_db": round(level_asr - level_16k, 2),
        "native_seconds": round((native.size if native is not None else 0) / rate, 3) if rate else 0,
        "rate_ok": native is not None and abs(native.size - expected) <= .03 * expected,
        "frames_ok": abs(speech.size - 4.0 * SAMPLE_RATE) < FRAME,
    }
    warnings = []
    report["low_volume"] = low_volume(report["peak_dbfs"], report["speech_dbfs"])
    if report["low_volume"]:
        warnings.append(f"The phrase peaked at only {report['peak_dbfs']:.0f} dBFS "
                        f"(louder frames {report['speech_dbfs']:.0f} dBFS).")
    if clipped or report["peak_dbfs"] > CLIP_DBFS:
        warnings.append(f"The microphone is clipping ({clipped} samples at full scale): lower its level in Windows "
                        "Sound settings.")
    if report["snr_db"] < 15:
        warnings.append(f"The room is noisy compared with your voice ({report['snr_db']:.0f} dB apart).")
    if abs(report["native_to_16k_db"]) > 1 or abs(report["16k_to_asr_db"]) > .5 or not report["rate_ok"] or not report["frames_ok"]:
        warnings.append("The audio path changed the level or the rate unexpectedly (see the numbers above).")
    report["warnings"] = warnings
    report["room"] = room
    print(f"  Microphone: {report['device']} at {rate} Hz, mono.")
    print(f"  Room {report['room_dbfs']:.0f} dBFS; your voice {report['speech_dbfs']:.0f} dBFS "
          f"(peak {report['peak_dbfs']:.1f} dBFS, {clipped} clipped samples); {report['snr_db']:.0f} dB apart.")
    print(f"  Audio path: {rate} Hz int16 -> 16 kHz mono float (wake detector, VAD) {report['native_to_16k_db']:+.2f} dB "
          f"-> 16 kHz int16 (speech recognition, no gain) {report['16k_to_asr_db']:+.2f} dB; "
          f"{report['native_seconds']:.2f} s of native audio for 4.00 s "
          f"({'rate OK' if report['rate_ok'] and report['frames_ok'] else 'RATE MISMATCH'}).")
    for warning in warnings:
        print(f"  Warning: {warning}")
    if report["low_volume"]:
        offer_sound_settings(console)
    if not warnings:
        print("  Level OK.")
    return report


def record_takes(recorder: _Recorder, console: _Console, phrase: str, count: int, room_dbfs: float):
    import numpy as np
    takes, number = [], 0
    while len(takes) < count:
        number += 1
        hint = HINTS[len(takes) % len(HINTS)]
        console.wait(f'Take {len(takes) + 1} of {count}: say "{phrase}" {hint}.')
        print("  Now...", flush=True)
        take, _ = recorder.record(TAKE_SECONDS)
        loud = _db(float(np.max(_frame_rms(take)))) if take.size else -120.0
        if loud < max(room_dbfs + 10, -55) and number - len(takes) <= 2:
            print(f"  I didn't hear the phrase in that one ({loud:.0f} dBFS at its loudest); let's do it again.")
            continue
        print(f"  Got it ({loud:.0f} dBFS at its loudest).")
        takes.append(take)
    return takes


def record_long(recorder: _Recorder, console: _Console, text: str, seconds: float):
    """A long recording with the time left shown every 10 seconds."""
    console.wait(text)
    marks = set()

    def tick(_frame, elapsed):
        left = int(seconds - elapsed)
        if left % 10 == 0 and left not in marks and left > 0:
            marks.add(left)
            print(f"  {left} s left...", flush=True)
            if hasattr(console, "status"):
                console.status(f"Recording now. {left} seconds left.")
    audio, _ = recorder.record(seconds, on_frame=tick)
    print("  Done.")
    return audio


# --- The command ---------------------------------------------------------------------------------------------------

def saved_score(current: wake_settings.WakeSettings) -> Score | None:
    data = current.result.get("score") if isinstance(current.result, dict) else None
    try:
        return Score(**{**data, "check_seconds": tuple(data.get("check_seconds", ()))}) if data else None
    except (TypeError, AttributeError):
        return None


def show(current: wake_settings.WakeSettings) -> None:
    print(f'Wake phrase: "{current.phrase}"')
    if not current.calibrated:
        print("Not calibrated: the keyword alone wakes Noria (threshold 0.25, boost 1). "
              "Run 'noria calibrate-wake' to teach it your voice.")
        return
    print(f"Calibrated {current.calibrated[:16].replace('T', ' ')}"
          + (f" with {current.device_name}" if current.device_name else "")
          + f": threshold {current.threshold:g}, boost {current.score:g}, {len(current.learned)} learned spellings, "
          f"voice cut-off {current.voice_cutoff:.2f}.")
    for spelling in current.learned:
        print(f"  learned: {spelling}")
    result = saved_score(current)
    if result is not None:
        print("Score when calibrated:")
        print_score(result)
    live = current.result.get("live")
    if live:
        print(f"Live check {live.get('when', '')[:16].replace('T', ' ')}: {live['detected']}/{live['attempts']} wakes; "
              f"{live['false_wakes']} false wakes in {live['background_seconds'] / 60:.0f} min of background.")


def check(current: wake_settings.WakeSettings) -> int:
    """The three scores (held-back takes, the user's talk, the room), as calibration measured them."""
    result = saved_score(current)
    if result is None:
        print("There is no score yet: run 'noria calibrate-wake' first.")
        return 1
    print(f"Calibrated {current.calibrated[:16].replace('T', ' ')}. Score on sound it did not learn from:")
    print_score(result)
    return 0 if result.good else 1


def load_parts(vad_graph=None):
    """The VAD and the speech recogniser that calibration and the live check use."""
    from noria.audio.vad import StreamingVad
    from noria.speech.models import SpeechError
    from noria.speech.parakeet import ParakeetRecognizer
    try:
        if vad_graph is None:
            return StreamingVad(), ParakeetRecognizer()
        return StreamingVad(graph=vad_graph), ParakeetRecognizer(vad_graph=vad_graph)
    except SpeechError as exc:
        raise WakeError(f"The wake check needs the local speech model: {exc}") from exc


def calibrate(*, device: int | None = None, phrase: str | None = None, takes: int = 10, talk: float = TALK_SECONDS,
              room: float = ROOM_SECONDS, model_dir=None, source: Path | None = None, keep: bool | None = None,
              console=None, vad_graph=None, checkpoint=lambda: None, progress=lambda _message: None) -> int:
    import numpy as np
    from .learn import learn
    from . import verify
    current = wake_settings.load()
    phrase = " ".join(wake_phrase.words(phrase or current.phrase)) or wake_settings.DEFAULT_PHRASE
    path = validate_model(model_dir)
    wake_phrase.tokens(phrase, path)
    vad, recognizer = load_parts() if vad_graph is None else load_parts(vad_graph)
    provided_console = console is not None
    console = console if provided_console else _Console()
    device_name = current.device_name
    level = {}
    if source is not None:
        lead, recorded, spoken, noise = load_recordings(source)
        print(f"Using the recordings in {source}: {len(recorded)} takes, {len(spoken) / SAMPLE_RATE:.0f} s of talk, "
              f"{len(noise) / SAMPLE_RATE:.0f} s of room noise.")
    else:
        print(f'Wake calibration for "{phrase}". About 8 minutes; everything stays on this PC.')
        if not provided_console:
            device = choose_device(console, device, current.device_name)
        with (_Recorder(device, checkpoint) if provided_console else _Recorder(device)) as recorder:
            info = recorder.microphone.device_info
            device_name = info.name
            while True:
                level = level_check(recorder, console, phrase)
                if not level["warnings"]:
                    break
                progress(" ".join(level["warnings"]))
                if level["low_volume"]:
                    # Calibrating on quiet takes would tune the detector to a volume the user is about to change.
                    if console.ask("Check the level again? [Y/n] ").casefold() not in {"", "y", "yes"} or not console.interactive:
                        print("Calibration stopped: the microphone volume is too low. Nothing was changed.")
                        return 1
                    continue
                if console.ask("Check the level again? [y/N] ").casefold() not in {"y", "yes"}:
                    break
            lead = level.pop("room")
            recorded = record_takes(recorder, console, phrase, takes, level["room_dbfs"])
            spoken = record_long(recorder, console, f"Now talk normally for {talk:.0f} seconds (read something aloud, tell a "
                                 f'story), but don\'t say "{phrase}".', talk)
            noise = record_long(recorder, console, f"Now {room:.0f} seconds of the room as it usually sounds; don't talk.", room)
    peaks = sorted(_db(float(np.max(np.abs(take)))) if len(take) else -120.0 for take in recorded)
    if source is None and peaks and peaks[len(peaks) // 2] < LOW_PEAK_DBFS:
        print(f"Most takes peaked below {LOW_PEAK_DBFS:.0f} dBFS (middle take {peaks[len(peaks) // 2]:.0f} dBFS).")
        offer_sound_settings(console)
        print("Calibration stopped before learning; nothing was changed. Run it again after raising the volume.")
        return 1
    if source is None:
        # Kept before anything can fail, so the recordings are not lost.
        if keep is None:
            keep = console.ask("Keep the recordings on this PC (to learn from them again later)? [y/N] ").casefold() in {"y", "yes"}
        if keep:
            folder = save_recordings(wake_settings.noria_dir() / "wake-recordings" / datetime.now().strftime("%Y%m%d-%H%M%S"),
                                     lead, recorded, spoken, noise)
            print(f"Recordings kept in {folder} (16 kHz WAV). Delete the folder when you no longer need it.")
        else:
            print("The recordings will not be saved.")
    learning, held_back = recorded[:LEARN_TAKES], recorded[LEARN_TAKES:]
    checkpoint()
    progress("Learning the wake word from held-in samples. This can take several minutes.")
    print(f"Learning from {len(learning)} takes; {len(held_back)} are held back. This takes about 3 minutes...", flush=True)
    new = wake_settings.WakeSettings(phrase=phrase, device_name=device_name)
    learned = learn(learning, vad, path, phrase, threshold=new.threshold, score=new.score, trailing_blanks=new.trailing_blanks)
    new.learned, new.voice_cutoff = learned.spellings, learned.cutoff
    checkpoint()
    progress("Checking held-back speech and room noise.")
    print(f"Learned {len(learned.spellings)} spellings ({len(learned.dropped)} dropped: they also fit everyday phrases, or "
          f"could not be checked) and {len(learned.templates)} voice templates; voice cut-off {learned.cutoff:.2f}.")
    result = score(lambda on_check: make_detector(new, learned.templates, vad, recognizer, model_dir=path, on_check=on_check),
                   held_back, spoken, noise, lead)
    print("Score on sound it did not learn from:")
    print_score(result)
    progress(f"Held-back wakes {result.hits}/{result.held_back} · false wakes during speech {result.talk_wakes} · "
             f"false wakes in room noise {result.room_wakes}")
    checkpoint()
    if not result.good:
        print("This is below the bar (3 of 4 held-back takes, no false wake).")
        if console.ask("Save it anyway? [y/N] ").casefold() not in {"y", "yes"}:
            print("Nothing was changed.")
            return 1
    new.calibrated = datetime.now().isoformat(timespec="seconds")
    checkpoint()
    new.result = {"score": asdict(result), **({"level": {k: v for k, v in level.items() if k != "warnings"}} if level else {})}
    verify.save_templates(wake_settings.templates_path(), learned.templates)
    saved = wake_settings.save(new)
    print(f"Saved for you in {saved}. Hands-free mode uses it from now on; 'noria calibrate-wake --check' prints this "
          "score again, and --live is a live check.")
    return 0 if result.good else 1


# --- The live check ------------------------------------------------------------------------------------------------

def stage1_keywords(current: wake_settings.WakeSettings, path) -> list[tuple[str, str]]:
    """(name, keyword line) for the default keyword and each learned spelling."""
    default = wake_phrase.keyword_lines([current.phrase], path, "X")[0]
    return [("default", default.replace(" @X", f" :{current.score:g} @X"))] + [
        (f"learned {spelling}", f"{spelling} :{current.score:g} @X") for spelling in current.learned]


def stage1_spotter(current: wake_settings.WakeSettings, path):
    from .keyword import make_spotter
    handle, name = tempfile.mkstemp(prefix="noria-wake-live-", suffix=".keywords")
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            stream.write(wake_phrase.keyword_lines([current.phrase], path, "X")[0] + "\n")
        return make_spotter(path, name, threshold=current.threshold, score=current.score, trailing_blanks=current.trailing_blanks)
    finally:
        try:
            os.unlink(name)
        except OSError:
            pass


def trace(audio, checks, current: wake_settings.WakeSettings, *, vad, recognizer, spotter, keywords) -> dict:
    """One wake attempt, stage by stage: the keywords that fire on it, and every check with its window, voice distance and
    transcript (the recogniser is asked here when the voice already failed)."""
    import numpy as np
    from . import verify
    from .learn import fires
    speech = verify.speech_bounds(audio, vad)
    rows = []
    for item in checks:
        window, heard = item.window, item.heard
        if not item.asked:
            pcm = np.rint(np.clip(window.around_speech(verify.PRE_ROLL, verify.PAUSE), -1, 1) * 32767).astype(np.int16).tobytes()
            heard = recognizer.transcribe(pcm, SAMPLE_RATE, language="en").text
        rows.append({"trigger": item.trigger, "woke": item.woke,
                     "window": [round(item.end - len(window.frames) * verify.FRAME_SECONDS, 2), round(item.end, 2)],
                     "distance": round(item.distance, 2) if math.isfinite(item.distance) else None, "voice_pass": item.asked,
                     "transcript": heard, "shape_pass": verify.matches(heard, current.phrase), "seconds": round(item.seconds, 2)})
    return {"stage1": [name for name, line in keywords if fires(spotter, line, audio)],
            "speech": [round(value, 2) for value in speech] if speech else None,
            "cutoff": round(current.voice_cutoff, 2), "checks": rows}


def print_trace(row: dict) -> None:
    speech = row["speech"]
    print(f"    Speech {f'{speech[0]}-{speech[1]} s' if speech else 'not found'}; stage 1: {', '.join(row['stage1']) or 'nothing fired'}.")
    for item in row["checks"]:
        print(f"    Check ({item['trigger']}), window {item['window'][0]}-{item['window'][1]} s: voice {item['distance']} of {row['cutoff']} "
              f"{'pass' if item['voice_pass'] else 'FAIL'}; heard {item['transcript']!r} {'pass' if item['shape_pass'] else 'FAIL'}; "
              f"{item['seconds']:.2f} s.")
    if not row["checks"]:
        print("    No check: neither a keyword nor a short stretch of speech triggered one.")


def live_check(*, device: int | None = None, attempts: int = 10, background: float = 120.0, model_dir=None,
               cooldown: float = 2.0, keep: bool = False) -> int:
    """The calibrated detector on the live microphone: ``attempts`` wakes, each traced and logged, then ``background``
    seconds of normal background with none. ``keep`` also saves each attempt's audio beside the log."""
    from .keyword import SherpaWakeDetector
    from .verify import load_templates
    current = wake_settings.load()
    path = validate_model(model_dir)
    templates = load_templates(wake_settings.templates_path()) if current.voice_cutoff else []
    checks: list = []
    vad = recognizer = None
    if templates:
        vad, recognizer = load_parts()
        detector = make_detector(current, templates, vad, recognizer, model_dir=model_dir, on_check=checks.append)
        spotter, keywords = stage1_spotter(current, path), stage1_keywords(current, path)
    else:
        detector = SherpaWakeDetector(model_dir, threshold=current.threshold, score=current.score, phrase=current.phrase,
                                      variants=current.variants, trailing_blanks=current.trailing_blanks)
        print("No voice templates are saved, so the attempts are logged without a trace.")
    console = _Console()
    show(current)
    if device is None and current.device_name:
        from noria.audio.devices import list_devices
        device = next((item.index for item in list_devices() if item.name == current.device_name), None)
    folder = wake_settings.noria_dir() / "wake-live" / datetime.now().strftime("%Y%m%d-%H%M%S")
    folder.mkdir(parents=True, exist_ok=True)

    def log(row: dict) -> None:
        # Written at once, so an attempt is kept even when the check is stopped early.
        with (folder / "attempts.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Every attempt is logged in {folder}{' with its audio' if keep else ' (text only)'}.")
    detected, false_wakes = 0, []
    with _Recorder(device) as recorder:
        print(f"Live check with {' '.join(recorder.microphone.device_info.name.split())}.")
        for attempt in range(1, attempts + 1):
            console.wait(f'Attempt {attempt} of {attempts}: say "{current.phrase}" at your normal volume, from where '
                         "you usually sit.")
            detector.reset()
            checks.clear()
            woke = []

            def feed(frame, elapsed):
                if not woke and detector.feed(frame) is not None:
                    woke.append(elapsed)
            audio, _ = recorder.record(4.0, on_frame=feed)
            detected += bool(woke)
            print(f"  {'Woke' if woke else 'No wake'}.  ({detected}/{attempt} so far)", flush=True)
            row = {"attempt": attempt, "woke": bool(woke)}
            if templates:
                row.update(trace(audio, list(checks), current, vad=vad, recognizer=recognizer, spotter=spotter, keywords=keywords))
                print_trace(row)
            log(row)
            if keep:
                write_wav(folder / f"attempt-{attempt:02d}.wav", audio)
        console.wait(f"Now {background / 60:.0f} minutes of normal background: talk, play a video or music, but don't "
                     f'say "{current.phrase}".')
        detector.reset()
        last = -cooldown
        marks = set()

        def watch(frame, elapsed):
            nonlocal last
            if detector.feed(frame) is not None and elapsed - last >= cooldown:
                last = elapsed
                false_wakes.append(elapsed)
                print(f"  False wake at {elapsed:.0f} s.", flush=True)
            left = int(background - elapsed)
            if left % 30 == 0 and left > 0 and left not in marks:
                marks.add(left)
                print(f"  {left} s left...", flush=True)
        recorder.record(background, on_frame=watch)
    print(f"Live check: {detected}/{attempts} wakes; {len(false_wakes)} false wakes in {background / 60:.0f} min "
          "of background.")
    live = {"detected": detected, "attempts": attempts, "false_wakes": len(false_wakes), "background_seconds": background,
            "when": datetime.now().isoformat(timespec="seconds"), "log": str(folder)}
    log({"result": live})
    current = wake_settings.load()
    current.result["live"] = live
    wake_settings.save(current)
    return 0 if detected >= math.ceil(attempts * .9) and not false_wakes else 1
