"""Noria: a local, modular voice assistant."""

import os as _os

# sounddevice loads its ASIO-enabled PortAudio build when SD_ENABLE_ASIO is set
# before import. Noria uses only the default non-ASIO build: the ASIO builds'
# redistribution terms are unresolved and the installer will not ship them.
# Every Noria entry point imports this package first, so drop the variable here,
# before anything in Noria can import sounddevice.
_os.environ.pop("SD_ENABLE_ASIO", None)

__version__ = "1.0.0"
