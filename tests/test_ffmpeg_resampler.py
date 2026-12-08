"""The packaged LGPL FFmpeg pair handles 16 kHz conversion without PyAV."""

import ctypes
import unittest

import numpy as np

from noria.audio.ffmpeg_resampler import FFmpegResampler
from noria.audio.processing import to_16khz


class FFmpegResamplerTests(unittest.TestCase):
    def test_pinned_dll_inventory_and_licenses(self):
        from pathlib import Path

        native = Path(__import__("noria.audio.ffmpeg_resampler", fromlist=["__file__"]).__file__).with_name("native")
        self.assertEqual(sorted(path.name for path in native.glob("*.dll")), ["avutil-61.dll", "swresample-7.dll"])
        for filename, prefix, version in (
            ("avutil-61.dll", "avutil", (61, 1, 102)),
            ("swresample-7.dll", "swresample", (7, 1, 102)),
        ):
            library = ctypes.CDLL(str(native / filename))
            version_fn = getattr(library, f"{prefix}_version")
            version_fn.argtypes = []
            version_fn.restype = ctypes.c_uint
            packed = version_fn()
            self.assertEqual((packed >> 16, (packed >> 8) & 255, packed & 255), version)
            license_fn = getattr(library, f"{prefix}_license")
            license_fn.argtypes = []
            license_fn.restype = ctypes.c_char_p
            self.assertEqual(license_fn().decode("ascii"), "LGPL version 2.1 or later")

    def test_streamed_and_flushed_resampling_matches_offline_adapter(self):
        rate = 44100
        source = np.rint(np.sin(2 * np.pi * 997 * np.arange(rate + 37) / rate) * 15000).astype(np.int16)
        pcm = source.tobytes()
        offline = to_16khz(pcm, rate)
        with FFmpegResampler(rate) as resampler:
            pieces = []
            for offset in range(0, len(pcm), 157 * 2):
                pieces.append(resampler.feed(pcm[offset:offset + 157 * 2]))
            pieces.append(resampler.feed(None))
        np.testing.assert_array_equal(np.concatenate(pieces), offline)

    def test_invalid_pcm_and_closed_instance_fail_clearly(self):
        with self.assertRaises(ValueError):
            FFmpegResampler(0)
        resampler = FFmpegResampler(48000)
        with self.assertRaises(ValueError):
            resampler.feed(b"\0")
        resampler.close()
        with self.assertRaisesRegex(RuntimeError, "closed"):
            resampler.feed(b"\0\0")


if __name__ == "__main__":
    unittest.main()
