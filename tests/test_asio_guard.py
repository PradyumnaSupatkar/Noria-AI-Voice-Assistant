"""Noria never lets sounddevice load its ASIO-enabled PortAudio build."""

import importlib
import os
import sys
import unittest
from unittest import mock

import noria


class AsioGuardTests(unittest.TestCase):
    def test_package_import_removes_sd_enable_asio(self):
        for value in ("1", "0", ""):
            with self.subTest(value=value), mock.patch.dict(os.environ, {"SD_ENABLE_ASIO": value}):
                importlib.reload(noria)
                self.assertNotIn("SD_ENABLE_ASIO", os.environ)

    def test_version(self):
        self.assertEqual(noria.__version__, "1.0.0")


def _sounddevice_available() -> bool:
    try:
        import sounddevice  # noqa: F401
    except Exception:
        return False
    return True


@unittest.skipUnless(sys.platform == "win32", "PortAudio DLL selection is Windows-only")
@unittest.skipUnless(_sounddevice_available(), "sounddevice/PortAudio not available")
class AsioDllTests(unittest.TestCase):
    """Re-imports sounddevice after the guard, with the variable set beforehand."""

    def test_non_asio_dll_loaded_even_when_variable_set(self):
        original = sys.modules.get("sounddevice")
        try:
            with mock.patch.dict(os.environ, {"SD_ENABLE_ASIO": "1"}):
                importlib.reload(noria)
                sys.modules.pop("sounddevice", None)
                sd = importlib.import_module("sounddevice")
                libname = str(sd._libname)
                hostapis = [h["name"] for h in sd.query_hostapis()]
        finally:
            if original is not None:
                sys.modules["sounddevice"] = original
        self.assertNotIn("asio", libname.lower())
        self.assertFalse(any("asio" in name.lower() for name in hostapis), hostapis)


if __name__ == "__main__":
    unittest.main()
