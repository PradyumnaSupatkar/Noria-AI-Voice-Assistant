"""Play the wake acknowledgement and remove matching playback from microphone frames."""

from contextlib import suppress
from pathlib import Path
from threading import Event, Thread
from time import perf_counter
import wave

from noria.audio.streaming import FRAME_SAMPLES, SAMPLE_RATE
from noria.voice.player import SoundDevicePlayer

ASSET = Path(__file__).with_name("assets") / "876011__signaturesoundsorg__starry_ui_click_64.wav"


class ChimeEcho:
    """Subtract a correlated copy of the stereo clip while retaining every input frame."""

    def __init__(self, reference):
        import numpy as np

        self.reference = np.pad(reference, ((FRAME_SAMPLES - 1, FRAME_SAMPLES - 1), (0, 0)))
        left, right = self.reference.T
        sums = np.cumsum(np.stack((left * left, right * right, left * right)), axis=1, dtype=np.float64)
        sums = np.pad(sums, ((0, 0), (1, 0)))
        self.ll, self.rr, self.lr = sums[:, FRAME_SAMPLES:] - sums[:, :-FRAME_SAMPLES]
        self.position = None

    def remove(self, frame):
        import numpy as np

        energy = float(np.dot(frame, frame))
        if self.position is None:
            start, end = 0, len(self.ll)
        else:
            start = max(0, self.position - 64)
            end = min(len(self.ll), self.position + 65)
            self.position += FRAME_SAMPLES
        if energy <= 1e-8 or start >= end:
            return frame
        region = slice(start, end)
        left, right = self.reference[start:end + FRAME_SAMPLES - 1].T
        ll, rr, lr = self.ll[region], self.rr[region], self.lr[region]
        # A small ridge keeps mono or near-silent sections well conditioned.
        ll, rr = ll + 1e-5, rr + 1e-5
        determinant = ll * rr - lr * lr
        dl, dr = np.correlate(left, frame, "valid"), np.correlate(right, frame, "valid")
        gain_left = (rr * dl - lr * dr) / determinant
        gain_right = (ll * dr - lr * dl) / determinant
        explained = gain_left * dl + gain_right * dr
        best = int(explained.argmax())
        if explained[best] < .36 * energy:
            return frame
        matched = start + best
        self.position = matched + FRAME_SAMPLES
        stereo = self.reference[matched:matched + FRAME_SAMPLES]
        return frame - (stereo[:, 0] * float(gain_left[best]) + stereo[:, 1] * float(gain_right[best]))


class WakeChime:
    """Own a best-effort output worker independent of command capture."""

    def __init__(self, *, device=None, player=None, clock=perf_counter):
        self.player = SoundDevicePlayer(device=device, latency="low") if player is None else player
        self.clock = clock
        self._worker = None
        self._cancel = Event()
        self._echo = None
        self._audio = None
        self._output_deadline = 0.0

    def _load(self):
        import numpy as np
        from noria.audio.processing import to_16khz

        with wave.open(str(ASSET), "rb") as clip:
            rate = clip.getframerate()
            pcm = np.frombuffer(clip.readframes(clip.getnframes()), dtype="<i2").reshape(-1, 2)
        reference = np.column_stack([to_16khz(channel.tobytes(), rate) for channel in pcm.T])
        self._audio = pcm.astype(np.float32) / np.float32(32768), rate, reference

    def play_once(self):
        if self._worker is not None and self._worker.is_alive():
            return
        self._cancel = Event()
        self._output_deadline = self.clock() + 3.0
        worker = Thread(target=self._play, args=(self._cancel,), name="noria-wake-chime", daemon=True)
        try:
            worker.start()
        except RuntimeError:
            return
        self._worker = worker

    def output_active(self):
        return (self._worker is not None and self._worker.is_alive()
                and self.clock() < self._output_deadline)

    def _play(self, cancel):
        try:
            if self._audio is None:
                self._load()
            samples, rate, reference = self._audio
            if cancel.is_set():
                return
            deadline = self._output_deadline
            self._echo = ChimeEcho(reference), deadline
            self.player.play(samples, rate, cancelled=lambda: cancel.is_set() or self.clock() >= deadline)
            cancel.wait(getattr(self.player, "tail_seconds", 0))
        except Exception:
            # Audio output failures must leave the microphone and turn usable.
            self._echo = None
            return
        finally:
            with suppress(Exception):
                self.player.stop()

    def remove_echo(self, frame):
        current = self._echo
        if current is None or self.clock() >= current[1]:
            return frame
        try:
            return current[0].remove(frame)
        except (TypeError, ValueError, FloatingPointError):
            self._echo = None
            return frame

    def cancel(self):
        self._cancel.set()
