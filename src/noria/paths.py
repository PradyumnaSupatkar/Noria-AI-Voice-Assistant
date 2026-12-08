"""Where Noria keeps things: models inside the checkout, per-user data in %LOCALAPPDATA%\\Noria.

The product was called Aqua; its per-user folder was %LOCALAPPDATA%\\Aqua. ``noria.migrate`` copies that folder
here once (and verifies the copy) before anything else reads it.
"""

import os
from pathlib import Path
import sys

# The checkout (src/noria/paths.py -> the repository root): models and caches live inside it, gitignored.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_FOLDER = "Noria"
LEGACY_DATA_FOLDER = "Aqua"  # The old product name's folder, read only by noria.migrate.


def local_appdata() -> Path:
    return Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData" / "Local")))


def data_dir() -> Path:
    """%LOCALAPPDATA%\\Noria: memory, wake settings and recordings, browser bridge, small config files."""
    override = os.environ.get("NORIA_DATA_DIR") if getattr(sys, "frozen", False) else None
    return Path(override) if override else local_appdata() / DATA_FOLDER


def legacy_data_dir() -> Path:
    """%LOCALAPPDATA%\\Aqua, the folder from before the rename."""
    if getattr(sys, "frozen", False) and os.environ.get("NORIA_DATA_DIR"):
        return data_dir() / "legacy-aqua"
    return local_appdata() / LEGACY_DATA_FOLDER


_frozen = getattr(sys, "frozen", False)
MODELS_DIR = (data_dir() if _frozen else PROJECT_ROOT) / "models"
CACHE_DIR = data_dir() / "cache" if _frozen else PROJECT_ROOT / ".cache"
