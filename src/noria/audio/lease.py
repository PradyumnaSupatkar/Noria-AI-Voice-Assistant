"""Process-lifetime capture lease for participating Noria processes."""

import ctypes
from ctypes import wintypes
import sys

from noria.browser.winpipe import current_user_sid, owner_only_sddl

ERROR_ALREADY_EXISTS = 183


class CaptureBusy(OSError):
    """A participating Noria process is already listening."""


class CaptureUnavailable(OSError):
    """Windows could not establish exclusive Noria capture ownership."""


class _SecurityAttributes(ctypes.Structure):
    _fields_ = [("nLength", wintypes.DWORD), ("lpSecurityDescriptor", wintypes.LPVOID),
                ("bInheritHandle", wintypes.BOOL)]


def acquire():
    """Return a held handle. This handle is intentionally kept until process exit."""
    return _acquire(sys.platform)


def release_unused(handle):
    """Release a lease if capture startup failed before a microphone was opened."""
    if handle is not None:
        close = ctypes.WinDLL("kernel32", use_last_error=True).CloseHandle
        close.argtypes = [wintypes.HANDLE]
        close.restype = wintypes.BOOL
        close(handle)


def _acquire(platform):
    if platform != "win32":
        return None
    try:
        sid = current_user_sid()
        return _create(sid)
    except (CaptureBusy, CaptureUnavailable):
        raise
    except (OSError, ValueError) as exc:
        raise CaptureUnavailable("Windows could not establish Noria microphone ownership.") from exc


def _create(sid):
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    advapi = ctypes.WinDLL("advapi32", use_last_error=True)
    kernel.CreateMutexW.argtypes = [ctypes.POINTER(_SecurityAttributes), wintypes.BOOL, wintypes.LPCWSTR]
    kernel.CreateMutexW.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel.CloseHandle.restype = wintypes.BOOL
    kernel.LocalFree.argtypes = [wintypes.LPVOID]
    kernel.LocalFree.restype = wintypes.LPVOID
    convert = advapi.ConvertStringSecurityDescriptorToSecurityDescriptorW
    convert.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, ctypes.POINTER(wintypes.LPVOID), wintypes.LPVOID]
    convert.restype = wintypes.BOOL
    security = wintypes.LPVOID()
    if not convert(owner_only_sddl(sid), 1, ctypes.byref(security), None):
        raise CaptureUnavailable("Windows could not secure the Noria microphone lease.")
    try:
        attributes = _SecurityAttributes(ctypes.sizeof(_SecurityAttributes), security, False)
        ctypes.set_last_error(0)
        handle = kernel.CreateMutexW(ctypes.byref(attributes), False, f"Local\\Noria.Capture.{sid}")
        code = ctypes.get_last_error()
    finally:
        kernel.LocalFree(security)
    if not handle:
        raise CaptureUnavailable(f"Windows could not establish Noria microphone ownership (error {code}).")
    if code == ERROR_ALREADY_EXISTS:
        kernel.CloseHandle(handle)
        raise CaptureBusy("Another Noria is already listening. Close it before using the microphone.")
    return handle
