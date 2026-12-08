"""Zip the browser extension for people who install it without cloning the repository.

    python tools/package_extension.py            -> dist/noria-browser-bridge-<version>.zip

The zip holds one folder, noria-browser-bridge, with the extension's files exactly as in extension/. Unzipped and
loaded with "Load unpacked", it gets the same extension ID as a clone (the manifest's "key" fixes it), so
`noria setup-browser` works the same either way. The release workflow attaches this zip to each GitHub release.
"""

import argparse
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "extension"
FOLDER = "noria-browser-bridge"
# Fixed time for every entry, so the same files always give the same zip.
STAMP = (2026, 1, 1, 0, 0, 0)


def files(source: Path = SOURCE) -> list[Path]:
    return sorted(p for p in source.rglob("*") if p.is_file() and not p.name.startswith("."))


def version(source: Path = SOURCE) -> str:
    return json.loads((source / "manifest.json").read_text(encoding="utf-8"))["version"]


def package(out_dir: Path, source: Path = SOURCE) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"{FOLDER}-{version(source)}.zip"
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in files(source):
            entry = zipfile.ZipInfo(f"{FOLDER}/{path.relative_to(source).as_posix()}", STAMP)
            entry.compress_type = zipfile.ZIP_DEFLATED
            entry.external_attr = 0o644 << 16
            archive.writestr(entry, path.read_bytes())
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=ROOT / "dist", help="folder for the zip (default: dist)")
    print(package(parser.parse_args().out))


if __name__ == "__main__":
    main()
