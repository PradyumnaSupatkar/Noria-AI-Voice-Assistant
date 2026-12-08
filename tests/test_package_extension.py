"""The downloadable extension zip: every file of extension/, in one folder, with the key that fixes its ID."""

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

from noria.browser import protocol

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("package_extension", ROOT / "tools" / "package_extension.py")
package_extension = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(package_extension)


class PackageTests(unittest.TestCase):
    def test_the_zip_is_the_extension_folder_with_the_same_id(self):
        with tempfile.TemporaryDirectory() as out:
            target = package_extension.package(Path(out))
            self.assertEqual(target.name, f"noria-browser-bridge-{package_extension.version()}.zip")
            with zipfile.ZipFile(target) as archive:
                names = archive.namelist()
                manifest = json.loads(archive.read("noria-browser-bridge/manifest.json"))
                for path in package_extension.files():
                    entry = "noria-browser-bridge/" + path.relative_to(package_extension.SOURCE).as_posix()
                    self.assertEqual(archive.read(entry), path.read_bytes())
        self.assertEqual(len(names), len(package_extension.files()))
        self.assertEqual(protocol.extension_id_from_key(manifest["key"]), protocol.EXTENSION_ID)

    def test_the_same_files_give_the_same_zip(self):
        with tempfile.TemporaryDirectory() as first, tempfile.TemporaryDirectory() as second:
            a = package_extension.package(Path(first)).read_bytes()
            b = package_extension.package(Path(second)).read_bytes()
        self.assertEqual(a, b)


if __name__ == "__main__":
    unittest.main()
