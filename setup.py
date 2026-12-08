from platform import machine, system
from struct import calcsize

from setuptools import setup
from setuptools.command.bdist_wheel import bdist_wheel


class WindowsNativeWheel(bdist_wheel):
    def finalize_options(self):
        if system() != "Windows" or machine().lower() not in {"amd64", "x86_64"} or calcsize("P") != 8:
            raise RuntimeError("The bundled native libraries require a Windows x64 build.")
        super().finalize_options()
        self.root_is_pure = False

    def get_tag(self):
        return "py3", "none", "win_amd64"


setup(cmdclass={"bdist_wheel": WindowsNativeWheel})
