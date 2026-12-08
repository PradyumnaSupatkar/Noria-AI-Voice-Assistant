"""The real Windows desktop adapter: ctypes for windows, input and audio; pywin32 COM
for the Apps folder and Start-menu shortcuts. Nothing runs at import time."""

import ctypes
from ctypes import wintypes
import ntpath
import os
from pathlib import Path
import threading
import time
import warnings

from .adapter import AppEntry, Battery, Desktop, Window

TERMINALS = frozenset({"windowsterminal.exe", "conhost.exe", "openconsole.exe", "cmd.exe", "powershell.exe",
                       "pwsh.exe", "wt.exe", "powershell_ise.exe", "mintty.exe", "alacritty.exe"})
APPS_FOLDER = "shell:::{4234d49b-0245-4df3-b780-3893943456e1}"
MAX_WINDOWS_SCANNED = 512
MAX_SHORTCUTS = 3000
# Typing pace. Windows 11 Notepad (WinUI) turns rapid or queued Unicode packets into
# repeats of the last character ("Hello aaaaaaaaa") and drops Shift on queued real keys;
# live tests: 12 ms steps were exact 6/6, 5 ms steps 2/6.
KEY_STEP_SECONDS = .012
PACKET_GAP_SECONDS = .06    # At least this long between two Unicode packets (they collapse if queued)
READY_SECONDS = 6.0         # Longest wait for a new window's editor to accept keys
FOCUS_READY_SECONDS = 2.0   # ... and for an existing window after focusing it
STEADY_SECONDS = .6         # The title must stop changing this long (session tabs restoring)

# Win32 constants
GW_OWNER, GA_ROOT = 4, 2
GWL_EXSTYLE, WS_EX_TOOLWINDOW = -20, 0x80
SW_MAXIMIZE, SW_MINIMIZE, SW_RESTORE = 3, 6, 9
WM_CLOSE = 0x0010
INPUT_KEYBOARD = 1
KEYEVENTF_EXTENDEDKEY, KEYEVENTF_KEYUP, KEYEVENTF_UNICODE = 0x1, 0x2, 0x4
VK_SHIFT, VK_CONTROL, VK_MENU, VK_LWIN, VK_RWIN = 0x10, 0x11, 0x12, 0x5B, 0x5C
VK_RETURN = 0x0D
MEDIA_KEYS = {"play_pause": 0xB3, "next": 0xB0, "previous": 0xB1}
# press_shortcut keys (tools.ui.SHORTCUTS is the allowlist; no Windows key exists here at all).
SHORTCUT_KEYS = {
    "ctrl": VK_CONTROL, "alt": VK_MENU, "shift": VK_SHIFT, "enter": VK_RETURN, "escape": 0x1B, "tab": 0x09,
    "space": 0x20, "pageup": 0x21, "pagedown": 0x22, "end": 0x23, "home": 0x24, "left": 0x25, "up": 0x26,
    "right": 0x27, "down": 0x28, "plus": 0xBB, "minus": 0xBD,
    **{chr(c).lower(): c for c in range(ord("A"), ord("Z") + 1)}, **{str(d): 0x30 + d for d in range(10)},
    **{f"f{n}": 0x6F + n for n in range(1, 13)},
}
EXTENDED_KEYS = frozenset({0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27, 0x28})
PROCESS_QUERY_LIMITED_INFORMATION, SYNCHRONIZE, PROCESS_TERMINATE = 0x1000, 0x00100000, 0x0001
SHUTDOWN_EXE = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "shutdown.exe")
POWER_DELAY_SECONDS = 3.0  # Sleep and sign-out wait this long so the spoken reply is heard first.
DWMWA_CLOAKED = 14
CLSCTX_ALL = 23
TH32CS_SNAPPROCESS = 0x2

ULONG_PTR = ctypes.c_size_t


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [("wVk", wintypes.WORD), ("wScan", wintypes.WORD), ("dwFlags", wintypes.DWORD),
                ("time", wintypes.DWORD), ("dwExtraInfo", ULONG_PTR)]


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [("dx", wintypes.LONG), ("dy", wintypes.LONG), ("mouseData", wintypes.DWORD),
                ("dwFlags", wintypes.DWORD), ("time", wintypes.DWORD), ("dwExtraInfo", ULONG_PTR)]


class HARDWAREINPUT(ctypes.Structure):
    _fields_ = [("uMsg", wintypes.DWORD), ("wParamL", wintypes.WORD), ("wParamH", wintypes.WORD)]


class _INPUTUNION(ctypes.Union):
    _fields_ = [("ki", KEYBDINPUT), ("mi", MOUSEINPUT), ("hi", HARDWAREINPUT)]


class INPUT(ctypes.Structure):
    _anonymous_ = ("u",)
    _fields_ = [("type", wintypes.DWORD), ("u", _INPUTUNION)]


class SYSTEM_POWER_STATUS(ctypes.Structure):
    _fields_ = [("ACLineStatus", wintypes.BYTE), ("BatteryFlag", wintypes.BYTE),
                ("BatteryLifePercent", wintypes.BYTE), ("SystemStatusFlag", wintypes.BYTE),
                ("BatteryLifeTime", wintypes.DWORD), ("BatteryFullLifeTime", wintypes.DWORD)]


# Processes that start terminals but are never Noria's own window: the Windows shell and the system.
SHELL_PROCESSES = frozenset({"explorer.exe", "svchost.exe", "services.exe", "winlogon.exe", "userinit.exe",
                             "sihost.exe", "runtimebroker.exe"})


class PROCESSENTRY32W(ctypes.Structure):
    _fields_ = [("dwSize", wintypes.DWORD), ("cntUsage", wintypes.DWORD), ("th32ProcessID", wintypes.DWORD),
                ("th32DefaultHeapID", ULONG_PTR), ("th32ModuleID", wintypes.DWORD), ("cntThreads", wintypes.DWORD),
                ("th32ParentProcessID", wintypes.DWORD), ("pcPriClassBase", wintypes.LONG),
                ("dwFlags", wintypes.DWORD), ("szExeFile", wintypes.WCHAR * 260)]


class GUID(ctypes.Structure):
    _fields_ = [("data1", ctypes.c_uint32), ("data2", ctypes.c_uint16), ("data3", ctypes.c_uint16),
                ("data4", ctypes.c_ubyte * 8)]

    @classmethod
    def parse(cls, value: str) -> "GUID":
        import uuid
        return cls.from_buffer_copy(uuid.UUID(value).bytes_le)


CLSID_MMDeviceEnumerator = "BCDE0395-E52F-467C-8E3D-C4579291692E"
IID_IMMDeviceEnumerator = "A95664D2-9614-4F35-A746-DE8DB63617E6"
IID_IAudioEndpointVolume = "5CDF2C82-841E-4546-9722-0CF74078229A"


def utf16_units(character: str) -> list[int]:
    data = character.encode("utf-16-le")
    return [int.from_bytes(data[i:i + 2], "little") for i in range(0, len(data), 2)]


def key_plan(text: str, scan) -> list[tuple]:
    """How to type each character: ("key", vk, False) for an unshifted key on the keyboard
    layout (``scan(ch)`` is VkKeyScanEx: low byte vk, high byte modifiers), else ("unicode", ch).

    Plain key presses survive a busy target; queued Unicode packets collapse into the last
    character, and a busy Windows 11 Notepad can miss Shift (live: 'I' became 'i' 1 in 12).
    So characters that need Shift (capitals, most punctuation), Ctrl or Alt (AltGr), and Tab,
    are sent as single Unicode packets, spaced so two are never queued at once.
    """
    plan = []
    for ch in text:
        if ch == "\n":
            plan.append(("key", VK_RETURN, False))  # Only plain editors get line breaks (type_text).
            continue
        code = scan(ch) if ch not in "\t\r" else -1
        vk, mods = code & 0xFF, (code >> 8) & 0xFF
        if code == -1 or vk in (0, 0xFF) or mods:
            plan.append(("unicode", ch))
        else:
            plan.append(("key", vk, False))
    return plan


def unicode_inputs(text: str):
    """Key down/up pairs that type ``text`` as Unicode, independent of keyboard layout."""
    units = [unit for character in text for unit in utf16_units(character)]
    inputs = (INPUT * (2 * len(units)))()
    for index, unit in enumerate(units):
        for offset, flags in ((0, KEYEVENTF_UNICODE), (1, KEYEVENTF_UNICODE | KEYEVENTF_KEYUP)):
            item = inputs[2 * index + offset]
            item.type = INPUT_KEYBOARD
            item.ki = KEYBDINPUT(0, unit, flags, 0, 0)
    return inputs


def _vtable(pointer, slot: int, result, *arguments):
    table = ctypes.cast(pointer, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
    return ctypes.WINFUNCTYPE(result, ctypes.c_void_p, *arguments)(table[slot])


def _release(pointer) -> None:
    if pointer:
        _vtable(pointer, 2, ctypes.c_ulong)(pointer)


def _check(result: int, what: str) -> None:
    if result < 0:
        raise OSError(f"{what} failed (HRESULT 0x{result & 0xffffffff:08x})")


def _wmi_query(query: str) -> list:
    import pythoncom
    import win32com.client
    pythoncom.CoInitialize()
    return list(win32com.client.GetObject(r"winmgmts:\\.\root\wmi").ExecQuery(query))


# Windows.Media.Control (WinRT) through raw vtables; no extra package needed.
_MEDIA_MANAGER = "Windows.Media.Control.GlobalSystemMediaTransportControlsSessionManager"
IID_MANAGER_STATICS = "2050C4EE-11A0-57DE-AED7-C97C70338245"
IID_ASYNC_INFO = "00000036-0000-0000-C000-000000000046"
_PLAYBACK = {0: "stopped", 1: "stopped", 2: None, 3: "stopped", 4: "playing", 5: "paused"}


def _read_media_state() -> str | None:
    combase = ctypes.WinDLL("combase")
    combase.RoInitialize.argtypes, combase.RoInitialize.restype = [ctypes.c_int], ctypes.c_long
    combase.WindowsCreateString.argtypes = [wintypes.LPCWSTR, wintypes.UINT, ctypes.POINTER(ctypes.c_void_p)]
    combase.WindowsCreateString.restype = ctypes.c_long
    combase.WindowsDeleteString.argtypes, combase.WindowsDeleteString.restype = [ctypes.c_void_p], ctypes.c_long
    combase.RoGetActivationFactory.argtypes = [ctypes.c_void_p, ctypes.POINTER(GUID), ctypes.POINTER(ctypes.c_void_p)]
    combase.RoGetActivationFactory.restype = ctypes.c_long
    combase.RoInitialize(1)  # Multithreaded; this is a private short-lived thread.
    name = ctypes.c_void_p()
    _check(combase.WindowsCreateString(_MEDIA_MANAGER, len(_MEDIA_MANAGER), ctypes.byref(name)), "Name the media manager")
    held = []
    try:
        factory = ctypes.c_void_p()
        _check(combase.RoGetActivationFactory(name, ctypes.byref(GUID.parse(IID_MANAGER_STATICS)),
                                              ctypes.byref(factory)), "Open the media manager")
        held.append(factory)
        operation = ctypes.c_void_p()  # IAsyncOperation<Manager> from RequestAsync (slot 6).
        _check(_vtable(factory, 6, ctypes.c_long, ctypes.POINTER(ctypes.c_void_p))(factory, ctypes.byref(operation)),
               "Request the media manager")
        held.append(operation)
        info = ctypes.c_void_p()
        _check(_vtable(operation, 0, ctypes.c_long, ctypes.POINTER(GUID), ctypes.POINTER(ctypes.c_void_p))(
            operation, ctypes.byref(GUID.parse(IID_ASYNC_INFO)), ctypes.byref(info)), "Query async status")
        held.append(info)
        status, deadline = ctypes.c_int(0), time.monotonic() + 1.5
        while True:
            _check(_vtable(info, 7, ctypes.c_long, ctypes.POINTER(ctypes.c_int))(info, ctypes.byref(status)), "Wait")
            if status.value != 0 or time.monotonic() > deadline:
                break
            time.sleep(.02)
        if status.value != 1:
            return None
        manager = ctypes.c_void_p()  # GetResults (slot 8).
        _check(_vtable(operation, 8, ctypes.c_long, ctypes.POINTER(ctypes.c_void_p))(operation, ctypes.byref(manager)),
               "Read the media manager")
        held.append(manager)
        session = ctypes.c_void_p()  # GetCurrentSession (slot 6); null when no player is open.
        _check(_vtable(manager, 6, ctypes.c_long, ctypes.POINTER(ctypes.c_void_p))(manager, ctypes.byref(session)),
               "Read the media session")
        if not session:
            return "none"
        held.append(session)
        playback = ctypes.c_void_p()  # GetPlaybackInfo (slot 9).
        _check(_vtable(session, 9, ctypes.c_long, ctypes.POINTER(ctypes.c_void_p))(session, ctypes.byref(playback)),
               "Read playback info")
        held.append(playback)
        value = ctypes.c_int()  # get_PlaybackStatus (slot 7).
        _check(_vtable(playback, 7, ctypes.c_long, ctypes.POINTER(ctypes.c_int))(playback, ctypes.byref(value)),
               "Read playback status")
        return _PLAYBACK.get(value.value)
    finally:
        for pointer in reversed(held):
            _release(pointer)
        combase.WindowsDeleteString(name)


RADIO_KINDS = {"bluetooth": "Bluetooth", "wifi": "WiFi"}
_RADIO = r"""
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$asTask = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object { $_.Name -eq 'AsTask' -and
  $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' })[0]
function Await($op, [Type]$type) { $t = $asTask.MakeGenericMethod($type).Invoke($null, @($op)); $null = $t.Wait(10000); $t.Result }
$null = [Windows.Devices.Radios.Radio, Windows.System.Devices, ContentType = WindowsRuntime]
$null = Await ([Windows.Devices.Radios.Radio]::RequestAccessAsync()) ([Windows.Devices.Radios.RadioAccessStatus])
$radios = Await ([Windows.Devices.Radios.Radio]::GetRadiosAsync()) ([System.Collections.Generic.IReadOnlyList[Windows.Devices.Radios.Radio]])
$radio = $radios | Where-Object { $_.Kind -eq '__KIND__' } | Select-Object -First 1
if (-not $radio) { 'none'; exit }
$want = '__WANT__'
if ($want) {
  $result = Await ($radio.SetStateAsync($want)) ([Windows.Devices.Radios.RadioAccessStatus])
  if ($result -ne 'Allowed') { "denied:$result"; exit }
  Start-Sleep -Milliseconds 600
}
$radio.State.ToString().ToLower()
"""


def radio_script(kind: str, want: str = "") -> str:
    """The radio script for a fixed kind (Bluetooth | WiFi) and state (On | Off | empty to only read)."""
    if kind not in RADIO_KINDS.values() or want not in ("", "On", "Off"):
        raise OSError("not a radio setting")
    return _RADIO.replace("__KIND__", kind).replace("__WANT__", want)


def run_powershell(script: str, timeout: float = 25.0) -> str:
    """Run a fixed script in Windows PowerShell 5.1 (it reaches Windows Runtime APIs without extra packages),
    hidden, with no profile; returns its last output line, or raises OSError."""
    import base64
    import subprocess
    exe = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "WindowsPowerShell", "v1.0",
                       "powershell.exe")
    encoded = base64.b64encode(script.encode("utf-16-le")).decode("ascii")
    try:
        done = subprocess.run([exe, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-EncodedCommand",
                               encoded], capture_output=True, timeout=timeout, shell=False,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise OSError("PowerShell did not answer") from exc
    lines = [line.strip() for line in done.stdout.decode("utf-8", "replace").splitlines() if line.strip()]
    if done.returncode != 0 or not lines:
        raise OSError("the Windows call failed")
    return lines[-1]

_OCR = r"""
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [Text.Encoding]::UTF8
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$asTask = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object { $_.Name -eq 'AsTask' -and
  $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' })[0]
function Await($op, [Type]$type) { $t = $asTask.MakeGenericMethod($type).Invoke($null, @($op)); $null = $t.Wait(20000); $t.Result }
$null = [Windows.Storage.StorageFile, Windows.Storage, ContentType = WindowsRuntime]
$null = [Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType = WindowsRuntime]
$null = [Windows.Graphics.Imaging.BitmapDecoder, Windows.Graphics, ContentType = WindowsRuntime]
$engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages()
if (-not $engine) { 'NOENGINE'; exit }
$file = Await ([Windows.Storage.StorageFile]::GetFileFromPathAsync('__PATH__')) ([Windows.Storage.StorageFile])
$stream = Await ($file.OpenAsync([Windows.Storage.FileAccessMode]::Read)) ([Windows.Storage.Streams.IRandomAccessStream])
$decoder = Await ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
$bitmap = Await ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
$result = Await ($engine.RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult])
$stream.Dispose()
ConvertTo-Json -Compress -InputObject @($result.Lines | ForEach-Object { $_.Text })
"""
MAX_CAPTURE = 8000


def ocr_script(path: str) -> str:
    return _OCR.replace("__PATH__", path.replace("'", "''"))


class _BitmapInfoHeader(ctypes.Structure):
    _fields_ = [("biSize", wintypes.DWORD), ("biWidth", ctypes.c_long), ("biHeight", ctypes.c_long),
                ("biPlanes", wintypes.WORD), ("biBitCount", wintypes.WORD), ("biCompression", wintypes.DWORD),
                ("biSizeImage", wintypes.DWORD), ("biXPelsPerMeter", ctypes.c_long), ("biYPelsPerMeter", ctypes.c_long),
                ("biClrUsed", wintypes.DWORD), ("biClrImportant", wintypes.DWORD)]


def capture_window(handle: int) -> tuple[int, int, bytes]:
    """(width, height, top-down 32-bit BGRA pixels) of the window's area on screen, in physical pixels."""
    user, gdi, dwm = ctypes.WinDLL("user32"), ctypes.WinDLL("gdi32"), ctypes.WinDLL("dwmapi")
    pointer = ctypes.c_void_p
    user.GetDC.argtypes, user.GetDC.restype = [pointer], pointer
    user.ReleaseDC.argtypes, user.ReleaseDC.restype = [pointer, pointer], ctypes.c_int
    user.GetWindowRect.argtypes, user.GetWindowRect.restype = [pointer, ctypes.POINTER(wintypes.RECT)], wintypes.BOOL
    gdi.CreateCompatibleDC.argtypes, gdi.CreateCompatibleDC.restype = [pointer], pointer
    gdi.CreateCompatibleBitmap.argtypes, gdi.CreateCompatibleBitmap.restype = [pointer, ctypes.c_int, ctypes.c_int], pointer
    gdi.SelectObject.argtypes, gdi.SelectObject.restype = [pointer, pointer], pointer
    gdi.BitBlt.argtypes = [pointer, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, pointer, ctypes.c_int,
                           ctypes.c_int, wintypes.DWORD]
    gdi.GetDIBits.argtypes = [pointer, pointer, wintypes.UINT, wintypes.UINT, pointer, pointer, wintypes.UINT]
    gdi.DeleteObject.argtypes, gdi.DeleteDC.argtypes = [pointer], [pointer]
    dwm.DwmGetWindowAttribute.argtypes = [pointer, wintypes.DWORD, pointer, wintypes.DWORD]
    aware = getattr(user, "SetThreadDpiAwarenessContext", None)
    previous = None
    if aware is not None:
        aware.argtypes, aware.restype = [pointer], pointer
        previous = aware(pointer(-4))  # Per-monitor aware for this thread only: real pixels, real coordinates.
    try:
        rect = wintypes.RECT()
        if dwm.DwmGetWindowAttribute(pointer(handle), 9, ctypes.byref(rect), ctypes.sizeof(rect)) != 0:
            user.GetWindowRect(pointer(handle), ctypes.byref(rect))  # 9: the frame without its shadow.
        width, height = min(rect.right - rect.left, MAX_CAPTURE), min(rect.bottom - rect.top, MAX_CAPTURE)
        if width <= 0 or height <= 0:
            raise OSError("the window has no visible area")
        screen = user.GetDC(None)
        memory = gdi.CreateCompatibleDC(screen)
        bitmap = gdi.CreateCompatibleBitmap(screen, width, height)
        old = gdi.SelectObject(memory, bitmap)
        try:
            if not gdi.BitBlt(memory, 0, 0, width, height, screen, rect.left, rect.top, 0x00CC0020 | 0x40000000):
                raise OSError("the screen could not be captured")
            header = _BitmapInfoHeader(40, width, -height, 1, 32, 0, 0, 0, 0, 0, 0)
            pixels = ctypes.create_string_buffer(width * height * 4)
            if not gdi.GetDIBits(memory, bitmap, 0, height, pixels, ctypes.byref(header), 0):
                raise OSError("the screen could not be captured")
        finally:
            gdi.SelectObject(memory, old)
            gdi.DeleteObject(bitmap)
            gdi.DeleteDC(memory)
            user.ReleaseDC(None, screen)
        return width, height, pixels.raw
    finally:
        if aware is not None and previous:
            aware(previous)


def bmp_bytes(width: int, height: int, pixels: bytes) -> bytes:
    """A top-down 32-bit BMP file of these pixels (Windows' decoders read it without any extra package)."""
    import struct
    info = struct.pack("<IiiHHIIiiII", 40, width, -height, 1, 32, 0, len(pixels), 2835, 2835, 0, 0)
    return struct.pack("<2sIHHI", b"BM", 14 + len(info) + len(pixels), 0, 0, 14 + len(info)) + info + pixels


class Win32Desktop(Desktop):
    def __init__(self) -> None:
        if os.name != "nt":
            raise OSError("The Windows desktop adapter needs Windows.")
        self.user = ctypes.WinDLL("user32", use_last_error=True)
        self.kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        self.dwm = ctypes.WinDLL("dwmapi")
        self.ole = ctypes.WinDLL("ole32")
        self.ole.CoInitializeEx.argtypes, self.ole.CoInitializeEx.restype = [ctypes.c_void_p, wintypes.DWORD], ctypes.c_long
        self.ole.CoCreateInstance.argtypes = [ctypes.POINTER(GUID), ctypes.c_void_p, wintypes.DWORD,
                                              ctypes.POINTER(GUID), ctypes.POINTER(ctypes.c_void_p)]
        self.ole.CoCreateInstance.restype = ctypes.c_long
        u, k = self.user, self.kernel
        self._callback = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
        for function, args, restype in (
            (u.EnumWindows, [self._callback, wintypes.LPARAM], wintypes.BOOL),
            (u.IsWindow, [wintypes.HWND], wintypes.BOOL),
            (u.IsWindowVisible, [wintypes.HWND], wintypes.BOOL),
            (u.IsIconic, [wintypes.HWND], wintypes.BOOL),
            (u.IsZoomed, [wintypes.HWND], wintypes.BOOL),
            (u.GetWindow, [wintypes.HWND, wintypes.UINT], wintypes.HWND),
            (u.GetAncestor, [wintypes.HWND, wintypes.UINT], wintypes.HWND),
            (u.GetWindowLongW, [wintypes.HWND, ctypes.c_int], wintypes.LONG),
            (u.GetWindowTextLengthW, [wintypes.HWND], ctypes.c_int),
            (u.GetWindowTextW, [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int], ctypes.c_int),
            (u.GetWindowThreadProcessId, [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)], wintypes.DWORD),
            (u.GetForegroundWindow, [], wintypes.HWND),
            (u.SetForegroundWindow, [wintypes.HWND], wintypes.BOOL),
            (u.BringWindowToTop, [wintypes.HWND], wintypes.BOOL),
            (u.ShowWindow, [wintypes.HWND, ctypes.c_int], wintypes.BOOL),
            (u.AttachThreadInput, [wintypes.DWORD, wintypes.DWORD, wintypes.BOOL], wintypes.BOOL),
            (u.PostMessageW, [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM], wintypes.BOOL),
            (u.SendInput, [wintypes.UINT, ctypes.POINTER(INPUT), ctypes.c_int], wintypes.UINT),
            (u.keybd_event, [wintypes.BYTE, wintypes.BYTE, wintypes.DWORD, ULONG_PTR], None),
            (u.GetAsyncKeyState, [ctypes.c_int], ctypes.c_short),
            (u.LockWorkStation, [], wintypes.BOOL),
            (u.WaitForInputIdle, [wintypes.HANDLE, wintypes.DWORD], wintypes.DWORD),
            (u.SendMessageTimeoutW, [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM, wintypes.UINT,
                                     wintypes.UINT, ctypes.POINTER(ctypes.c_size_t)], ctypes.c_size_t),
            (u.VkKeyScanExW, [wintypes.WCHAR, ctypes.c_void_p], ctypes.c_short),
            (u.GetKeyboardLayout, [wintypes.DWORD], ctypes.c_void_p),
            (u.MapVirtualKeyExW, [wintypes.UINT, wintypes.UINT, ctypes.c_void_p], wintypes.UINT),
            (u.GetKeyState, [ctypes.c_int], ctypes.c_short),
            (k.GetCurrentThreadId, [], wintypes.DWORD),
            (k.GetCurrentProcessId, [], wintypes.DWORD),
            (k.GetConsoleWindow, [], wintypes.HWND),
            (k.OpenProcess, [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD], wintypes.HANDLE),
            (k.CloseHandle, [wintypes.HANDLE], wintypes.BOOL),
            (k.QueryFullProcessImageNameW, [wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR,
                                            ctypes.POINTER(wintypes.DWORD)], wintypes.BOOL),
            (k.GetSystemPowerStatus, [ctypes.POINTER(SYSTEM_POWER_STATUS)], wintypes.BOOL),
            (k.TerminateProcess, [wintypes.HANDLE, wintypes.UINT], wintypes.BOOL),
            (k.CreateToolhelp32Snapshot, [wintypes.DWORD, wintypes.DWORD], wintypes.HANDLE),
            (k.Process32FirstW, [wintypes.HANDLE, ctypes.POINTER(PROCESSENTRY32W)], wintypes.BOOL),
            (k.Process32NextW, [wintypes.HANDLE, ctypes.POINTER(PROCESSENTRY32W)], wintypes.BOOL),
            (self.dwm.DwmGetWindowAttribute, [wintypes.HWND, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD],
             ctypes.c_long),
        ):
            function.argtypes, function.restype = args, restype
        self._own = self._ancestor_pids()

    # -- processes ------------------------------------------------------------

    def _ancestor_pids(self) -> frozenset[int]:
        """Noria's own process and its parents (the terminal or editor it runs in), up to but not
        including the Windows shell: explorer.exe starts the terminal, but its windows are File
        Explorer, which Noria must be able to use (live: every File Explorer window counted as Noria's
        own terminal, so "this file" and clicks in File Explorer were refused)."""
        parents, names = {}, {}
        snapshot = self.kernel.CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0)
        if snapshot and snapshot != wintypes.HANDLE(-1).value:
            try:
                entry = PROCESSENTRY32W()
                entry.dwSize = ctypes.sizeof(entry)
                ok = self.kernel.Process32FirstW(snapshot, ctypes.byref(entry))
                while ok:
                    parents[entry.th32ProcessID] = entry.th32ParentProcessID
                    names[entry.th32ProcessID] = entry.szExeFile.casefold()
                    ok = self.kernel.Process32NextW(snapshot, ctypes.byref(entry))
            finally:
                self.kernel.CloseHandle(snapshot)
        pid, chain = self.kernel.GetCurrentProcessId(), set()
        while pid and pid not in chain and len(chain) < 32 and names.get(pid) not in SHELL_PROCESSES:
            chain.add(pid)
            pid = parents.get(pid, 0)
        return frozenset(chain)

    def _process_name(self, pid: int) -> str:
        handle = self.kernel.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not handle:
            return ""
        try:
            buffer = ctypes.create_unicode_buffer(1024)
            size = wintypes.DWORD(len(buffer))
            if not self.kernel.QueryFullProcessImageNameW(handle, 0, buffer, ctypes.byref(size)):
                return ""
            return ntpath.basename(buffer.value).casefold()
        finally:
            self.kernel.CloseHandle(handle)

    # -- apps -----------------------------------------------------------------

    def app_entries(self) -> list[AppEntry]:
        import pythoncom
        import win32com.client
        pythoncom.CoInitialize()
        entries = []
        try:
            folder = win32com.client.Dispatch("Shell.Application").NameSpace(APPS_FOLDER)
            items = folder.Items() if folder is not None else []
            for index in range(items.Count if items else 0):
                item = items.Item(index)
                name, path = str(item.Name or "").strip(), str(item.Path or "").strip()
                if name and path:
                    entries.append(AppEntry(name, path, "appsfolder",
                                            path if path.casefold().endswith(".exe") else None))
        except Exception:
            pass  # The Start-menu shortcuts below still work.
        try:
            shell = win32com.client.Dispatch("WScript.Shell")
        except Exception:
            shell = None
        roots = [Path(os.environ.get("ProgramData", r"C:\ProgramData")), Path(os.environ.get("APPDATA", ""))]
        count = 0
        for root in roots:
            programs = root / "Microsoft" / "Windows" / "Start Menu" / "Programs"
            if not programs.is_dir():
                continue
            for link in programs.rglob("*.lnk"):
                count += 1
                if count > MAX_SHORTCUTS:
                    break
                target = None
                if shell is not None:
                    try:
                        target = str(shell.CreateShortcut(str(link)).TargetPath or "") or None
                    except Exception:
                        target = None
                entries.append(AppEntry(link.stem, str(link), "shortcut", target))
        return entries

    def open_in_editor(self, entry: AppEntry, paths: list[str]) -> None:
        """VS Code's own Code.exe with a folder and a file (no shell; only Code.exe, only existing paths)."""
        candidates = [entry.executable or "", os.path.join(os.environ.get("LOCALAPPDATA", ""), "Programs",
                                                           "Microsoft VS Code", "Code.exe"),
                      os.path.join(os.environ.get("ProgramFiles", ""), "Microsoft VS Code", "Code.exe")]
        exe = next((path for path in candidates if path and os.path.basename(path).casefold() == "code.exe"
                    and os.path.isfile(path)), None)
        if exe is None:
            raise OSError("VS Code (Code.exe) was not found.")
        if not paths or not all(os.path.exists(path) for path in paths):
            raise OSError("Only existing folders and files are opened.")
        import subprocess
        subprocess.Popen([exe, *paths], close_fds=True, shell=False,
                         creationflags=getattr(subprocess, "DETACHED_PROCESS", 0))

    def launch(self, entry: AppEntry) -> None:
        if entry.kind == "shortcut":
            os.startfile(entry.target)
        else:
            os.startfile("shell:AppsFolder\\" + entry.target)

    # -- windows ----------------------------------------------------------------

    def _root(self, handle) -> int:
        return int(self.user.GetAncestor(handle, GA_ROOT) or 0) if handle else 0

    def _cloaked(self, handle) -> bool:
        value = wintypes.DWORD()
        result = self.dwm.DwmGetWindowAttribute(handle, DWMWA_CLOAKED, ctypes.byref(value), ctypes.sizeof(value))
        return result == 0 and value.value != 0

    def _window(self, handle, front: int) -> Window | None:
        u = self.user
        if not u.IsWindowVisible(handle) or u.GetWindow(handle, GW_OWNER) or self._cloaked(handle):
            return None
        if u.GetWindowLongW(handle, GWL_EXSTYLE) & WS_EX_TOOLWINDOW:
            return None
        length = u.GetWindowTextLengthW(handle)
        if length <= 0:
            return None
        buffer = ctypes.create_unicode_buffer(min(length, 512) + 1)
        u.GetWindowTextW(handle, buffer, len(buffer))
        title = buffer.value.strip()
        if not title or title == "Program Manager":
            return None
        pid = wintypes.DWORD()
        u.GetWindowThreadProcessId(handle, ctypes.byref(pid))
        return Window(int(handle), title, self._process_name(pid.value), int(pid.value),
                      bool(u.IsIconic(handle)), bool(u.IsZoomed(handle)), int(handle) == front)

    def windows(self) -> list[Window]:
        handles = []

        def visit(handle, _parameter):
            handles.append(handle)
            return len(handles) < MAX_WINDOWS_SCANNED

        self.user.EnumWindows(self._callback(visit), 0)
        front = self._root(self.user.GetForegroundWindow())
        return [window for handle in handles if (window := self._window(handle, front)) is not None]

    def foreground(self) -> Window | None:
        front = self._root(self.user.GetForegroundWindow())
        return self._window(front, front) if front else None

    def focus(self, handle: int) -> bool:
        u, k = self.user, self.kernel
        if not u.IsWindow(handle):
            return False
        if u.IsIconic(handle):
            u.ShowWindow(handle, SW_RESTORE)
        if self._root(u.GetForegroundWindow()) == handle:
            return True
        current = k.GetCurrentThreadId()
        front_thread = u.GetWindowThreadProcessId(u.GetForegroundWindow(), None)
        attached = bool(front_thread and front_thread != current and u.AttachThreadInput(current, front_thread, True))
        try:
            u.SetForegroundWindow(handle)
            u.BringWindowToTop(handle)
        finally:
            if attached:
                u.AttachThreadInput(current, front_thread, False)
        if not self._wait_foreground(handle, .5):
            # Windows only lets the process with the latest input take the
            # foreground; a tapped Alt key releases that lock.
            u.keybd_event(VK_MENU, 0, KEYEVENTF_EXTENDEDKEY, 0)
            u.SetForegroundWindow(handle)
            u.keybd_event(VK_MENU, 0, KEYEVENTF_EXTENDEDKEY | KEYEVENTF_KEYUP, 0)
        return self._wait_foreground(handle, 1.0)

    def _wait_foreground(self, handle: int, seconds: float) -> bool:
        deadline = time.monotonic() + seconds
        while True:
            if self._root(self.user.GetForegroundWindow()) == handle:
                return True
            if time.monotonic() >= deadline:
                return False
            time.sleep(.05)

    def show(self, handle: int, state: str) -> None:
        command = {"minimise": SW_MINIMIZE, "maximise": SW_MAXIMIZE, "restore": SW_RESTORE}[state]
        if not self.user.IsWindow(handle):
            raise OSError("That window has closed.")
        self.user.ShowWindow(handle, command)

    def close_window(self, handle: int) -> None:
        if not self.user.IsWindow(handle) or not self.user.PostMessageW(handle, WM_CLOSE, 0, 0):
            raise OSError("That window has already closed.")

    def wait_ready(self, handle: int) -> None:
        """Wait until a new window can take keystrokes: input idle, its editor focused, the
        window answering at once and its title steady (Notepad restores session tabs first)."""
        pid = wintypes.DWORD()
        self.user.GetWindowThreadProcessId(handle, ctypes.byref(pid))
        process = self.kernel.OpenProcess(SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION, False, pid.value)
        if process:
            try:
                self.user.WaitForInputIdle(process, 3000)
            finally:
                self.kernel.CloseHandle(process)
        self._editor_ready(handle, READY_SECONDS)

    def _answers(self, handle: int, timeout_ms: int = 500) -> float | None:
        """Seconds the window's thread took to answer WM_NULL, or None if it did not."""
        result = ctypes.c_size_t()
        started = time.perf_counter()
        ok = self.user.SendMessageTimeoutW(handle, 0, 0, 0, 0x0002, timeout_ms, ctypes.byref(result))
        return time.perf_counter() - started if ok else None

    def _focused_editor_pid(self) -> int | None:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                from pywinauto.uia_defines import IUIA
            element = IUIA().iuia.GetFocusedElement()
            if element is None or element.CurrentControlType not in (50004, 50030):  # Edit, Document
                return None
            return int(element.CurrentProcessId)
        except Exception:
            return None

    def _editor_ready(self, handle: int, seconds: float) -> bool:
        pid = wintypes.DWORD()
        self.user.GetWindowThreadProcessId(handle, ctypes.byref(pid))
        deadline, title, steady = time.monotonic() + seconds, None, time.monotonic()
        while time.monotonic() < deadline:
            current = self._window(handle, handle)
            now_title = current.title if current else None
            if now_title != title:
                title, steady = now_title, time.monotonic()
            took = self._answers(handle)
            if (self._focused_editor_pid() == pid.value and took is not None and took < .05
                    and time.monotonic() - steady >= STEADY_SECONDS):
                return True
            time.sleep(.1)
        return False

    def is_terminal(self, window: Window) -> bool:
        console = self._root(self.kernel.GetConsoleWindow())
        return window.process in TERMINALS or window.pid in self._own or bool(console and window.handle == console)

    # -- input -----------------------------------------------------------------

    def _wait_for_modifiers(self) -> None:
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and any(
                self.user.GetAsyncKeyState(key) & 0x8000 for key in (VK_SHIFT, VK_CONTROL, VK_MENU, VK_LWIN, VK_RWIN)):
            time.sleep(.05)

    def _send(self, *events) -> bool:
        inputs = (INPUT * len(events))()
        for item, (vk, scan, flags) in zip(inputs, events):
            item.type = INPUT_KEYBOARD
            item.ki = KEYBDINPUT(vk, scan, flags, 0, 0)
        return self.user.SendInput(len(inputs), inputs, ctypes.sizeof(INPUT)) == len(inputs)

    def type_text(self, handle: int, text: str) -> int:
        """Type one character at a time, paced, as real key presses where the keyboard
        layout has the character (Shift as needed, Caps Lock accounted for), else as Unicode.
        A line break is the Enter key (type_text sends one only to plain editors); stops as
        soon as focus leaves the window."""
        self._wait_for_modifiers()
        self._editor_ready(handle, FOCUS_READY_SECONDS)
        layout = self.user.GetKeyboardLayout(self.user.GetWindowThreadProcessId(handle, None))
        caps = bool(self.user.GetKeyState(0x14) & 1)
        shift_scan = self.user.MapVirtualKeyExW(VK_SHIFT, 0, layout)
        step = KEY_STEP_SECONDS
        typed, last_packet = 0, float("-inf")
        for ch, item in zip(text, key_plan(text, lambda c: self.user.VkKeyScanExW(c, layout))):
            if self._root(self.user.GetForegroundWindow()) != handle:
                break
            if item[0] == "unicode":
                wait = PACKET_GAP_SECONDS - (time.monotonic() - last_packet)
                if wait > 0:
                    time.sleep(wait)
                sent = True
                for unit in utf16_units(ch):
                    sent = sent and self._send((0, unit, KEYEVENTF_UNICODE))
                    time.sleep(step / 2)
                    sent = sent and self._send((0, unit, KEYEVENTF_UNICODE | KEYEVENTF_KEYUP))
                self._answers(handle, 1000)
                last_packet = time.monotonic()
            else:
                _kind, vk, shift = item
                shift = shift ^ (caps and ch.isalpha())
                scan = self.user.MapVirtualKeyExW(vk, 0, layout)
                sent = True
                if shift:
                    sent = self._send((VK_SHIFT, shift_scan, 0))
                    time.sleep(step)
                sent = sent and self._send((vk, scan, 0))
                time.sleep(step / 2)
                sent = sent and self._send((vk, scan, KEYEVENTF_KEYUP))
                if shift:
                    time.sleep(step / 2)
                    sent = self._send((VK_SHIFT, shift_scan, KEYEVENTF_KEYUP)) and sent
            if not sent:
                break
            typed += 1
            time.sleep(step)
        time.sleep(.3)  # Let the app finish processing before readback.
        return typed

    def read_focused_text(self) -> str | None:
        """Read the focused control through UI Automation, never from a password field."""
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                from pywinauto.uia_defines import IUIA, get_elem_interface
            element = IUIA().iuia.GetFocusedElement()
            if element is None or element.CurrentIsPassword:
                return None
            try:
                return str(get_elem_interface(element, "Value").CurrentValue)
            except Exception:
                pass
            document = get_elem_interface(element, "Text").DocumentRange
            return str(document.GetText(65536))
        except Exception:
            return None

    # -- system -----------------------------------------------------------------

    def _endpoint_volume(self):
        """IAudioEndpointVolume of the default speakers. The caller releases it."""
        self.ole.CoInitializeEx(None, 2)  # STA; an existing apartment of either kind is fine.
        enumerator, device, volume = ctypes.c_void_p(), ctypes.c_void_p(), ctypes.c_void_p()
        clsid, iid = GUID.parse(CLSID_MMDeviceEnumerator), GUID.parse(IID_IMMDeviceEnumerator)
        _check(self.ole.CoCreateInstance(ctypes.byref(clsid), None, CLSCTX_ALL, ctypes.byref(iid),
                                         ctypes.byref(enumerator)), "Open audio devices")
        try:
            _check(_vtable(enumerator, 4, ctypes.c_long, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_void_p))(
                enumerator, 0, 0, ctypes.byref(device)), "Find the speakers")
            endpoint = GUID.parse(IID_IAudioEndpointVolume)
            _check(_vtable(device, 3, ctypes.c_long, ctypes.POINTER(GUID), wintypes.DWORD, ctypes.c_void_p,
                           ctypes.POINTER(ctypes.c_void_p))(device, ctypes.byref(endpoint), CLSCTX_ALL, None,
                                                            ctypes.byref(volume)), "Open the volume control")
        finally:
            _release(device)
            _release(enumerator)
        return volume

    def get_volume(self) -> tuple[int, bool]:
        volume = self._endpoint_volume()
        try:
            scalar, muted = ctypes.c_float(), wintypes.BOOL()
            _check(_vtable(volume, 9, ctypes.c_long, ctypes.POINTER(ctypes.c_float))(volume, ctypes.byref(scalar)),
                   "Read the volume")
            _check(_vtable(volume, 15, ctypes.c_long, ctypes.POINTER(wintypes.BOOL))(volume, ctypes.byref(muted)),
                   "Read mute")
            return round(scalar.value * 100), bool(muted.value)
        finally:
            _release(volume)

    def set_volume(self, level: int) -> None:
        volume = self._endpoint_volume()
        try:
            _check(_vtable(volume, 7, ctypes.c_long, ctypes.c_float, ctypes.c_void_p)(
                volume, max(0.0, min(1.0, level / 100)), None), "Set the volume")
        finally:
            _release(volume)

    def set_mute(self, muted: bool) -> None:
        volume = self._endpoint_volume()
        try:
            _check(_vtable(volume, 14, ctypes.c_long, wintypes.BOOL, ctypes.c_void_p)(volume, bool(muted), None),
                   "Set mute")
        finally:
            _release(volume)

    def media_state(self) -> str | None:
        """Playback state from Windows' media session (the one in the volume flyout).
        Read on a short-lived MTA thread; None when it cannot be read in 2 s."""
        result = {}

        def work():
            try:
                result["state"] = _read_media_state()
            except Exception:
                result["state"] = None
        thread = threading.Thread(target=work, name="noria-media-state", daemon=True)
        thread.start()
        thread.join(2.0)
        return result.get("state")

    def get_brightness(self) -> int | None:
        try:
            rows = _wmi_query("SELECT CurrentBrightness FROM WmiMonitorBrightness WHERE Active=TRUE")
            return int(rows[0].CurrentBrightness) if rows else None
        except Exception:
            return None  # Desktop monitors usually have no WMI brightness.

    def set_brightness(self, level: int) -> None:
        try:
            rows = _wmi_query("SELECT * FROM WmiMonitorBrightnessMethods WHERE Active=TRUE")
            if not rows:
                raise OSError("No adjustable display.")
            for row in rows:
                params = row.Methods_("WmiSetBrightness").InParameters.SpawnInstance_()
                params.Properties_.Item("Timeout").Value = 0
                params.Properties_.Item("Brightness").Value = max(0, min(100, int(level)))
                row.ExecMethod_("WmiSetBrightness", params)
        except OSError:
            raise
        except Exception as exc:
            raise OSError("Windows did not change the brightness.") from exc

    def terminate(self, pid: int) -> None:
        if pid in self._own:
            raise OSError("Noria will not end its own process.")
        process = self.kernel.OpenProcess(PROCESS_TERMINATE, False, pid)
        if not process:
            raise OSError("Access denied.")
        try:
            if not self.kernel.TerminateProcess(process, 1):
                raise OSError("TerminateProcess failed.")
        finally:
            self.kernel.CloseHandle(process)

    def _shutdown_exe(self, *args: str, allowed=(0,)) -> None:
        import subprocess
        completed = subprocess.run([SHUTDOWN_EXE, *args], shell=False, capture_output=True,
                                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), timeout=10)
        if completed.returncode not in allowed:
            raise OSError(f"shutdown.exe failed ({completed.returncode}).")

    def schedule_shutdown(self, kind: str, seconds: int) -> None:
        flag = {"restart": "/r", "shutdown": "/s"}[kind]
        self._shutdown_exe(flag, "/t", str(int(seconds)), "/c", f"Noria: {kind} in {seconds} seconds. Say cancel to stop it.")

    def abort_shutdown(self) -> None:
        self._shutdown_exe("/a", allowed=(0, 1116))  # 1116: nothing was scheduled.

    def suspend(self) -> None:
        powrprof = ctypes.WinDLL("powrprof")
        powrprof.SetSuspendState.argtypes = [wintypes.BOOLEAN, wintypes.BOOLEAN, wintypes.BOOLEAN]
        threading.Timer(POWER_DELAY_SECONDS, lambda: powrprof.SetSuspendState(False, False, False)).start()

    def sign_out(self) -> None:
        exit_windows = self.user.ExitWindowsEx
        exit_windows.argtypes, exit_windows.restype = [wintypes.UINT, wintypes.DWORD], wintypes.BOOL
        threading.Timer(POWER_DELAY_SECONDS, lambda: exit_windows(0, 0x80000000)).start()  # EWX_LOGOFF, planned

    def open_url(self, url: str, browser: AppEntry | None = None) -> None:
        if not url.lower().startswith(("http://", "https://")):
            raise OSError("Only web addresses can be opened.")
        executable = browser.executable if browser is not None else None
        if executable and executable.casefold().endswith(".exe") and os.path.isfile(executable):
            shell32 = ctypes.WinDLL("shell32")
            shell32.ShellExecuteW.argtypes = [wintypes.HWND, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.LPCWSTR,
                                              wintypes.LPCWSTR, ctypes.c_int]
            shell32.ShellExecuteW.restype = ctypes.c_void_p
            # The URL is the browser's only argument, quoted; no shell is involved.
            if (shell32.ShellExecuteW(None, "open", executable, '"' + url.replace('"', "%22") + '"', None, 1) or 0) <= 32:
                raise OSError("The browser could not be started.")
            return
        os.startfile(url)

    def read_controls(self, handle: int) -> dict:
        """The redacting UIA walk of one window, in its isolated worker process (5 s limit)."""
        from noria.desktop.session import run_worker
        result = run_worker({"operation": "read_handle", "handle": int(handle)})
        return result if isinstance(result, dict) else {"status": "error"}

    def act_control(self, handle: int, key: str, action: str, **options) -> dict:
        """One UIA pattern action on one element, in the isolated worker process."""
        from noria.desktop.session import run_worker
        request = {"operation": "act_handle", "handle": int(handle), "key": str(key), "action": str(action)}
        request.update({name: options[name] for name in ("text", "direction", "state") if options.get(name) is not None})
        result = run_worker(request)
        return result if isinstance(result, dict) else {"status": "error"}

    def press_keys(self, handle: int, keys: tuple[str, ...]) -> bool:
        """Press one chord (modifiers down, key, modifiers up) while ``handle`` is in front."""
        codes = [SHORTCUT_KEYS[key] for key in keys]  # KeyError for anything outside the map.
        if self._root(self.user.GetForegroundWindow()) != handle:
            return False
        self._wait_for_modifiers()
        down = [(vk, 0, KEYEVENTF_EXTENDEDKEY if vk in EXTENDED_KEYS else 0) for vk in codes]
        up = [(vk, 0, flags | KEYEVENTF_KEYUP) for vk, _scan, flags in reversed(down)]
        sent = True
        for event in down:
            sent = self._send(event) and sent
            time.sleep(KEY_STEP_SECONDS)
        for event in up:
            sent = self._send(event) and sent
            time.sleep(KEY_STEP_SECONDS)
        time.sleep(.3)  # Let the app react before the result is read.
        return sent

    def open_browser_page(self, url: str, browser: AppEntry) -> None:
        from .browserpage import allowed_url
        executable = browser.executable if browser is not None else None
        if not allowed_url(url, executable):  # Fixed pages only; never an address the model or a page wrote.
            raise OSError("Only the allowlisted browser pages can be opened.")
        shell32 = ctypes.WinDLL("shell32")
        shell32.ShellExecuteW.argtypes = [wintypes.HWND, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.LPCWSTR,
                                          wintypes.LPCWSTR, ctypes.c_int]
        shell32.ShellExecuteW.restype = ctypes.c_void_p
        # The browser's own executable with the page as its only argument; no shell is involved.
        if (shell32.ShellExecuteW(None, "open", executable, url, None, 1) or 0) <= 32:
            raise OSError("The browser could not be started.")

    _PERSONALIZE = r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize"

    def _open_clipboard(self):
        import win32clipboard
        for _attempt in range(20):
            try:
                win32clipboard.OpenClipboard()
                return win32clipboard
            except Exception:  # noqa: BLE001 - another app holds it for a moment
                time.sleep(.05)
        raise OSError("the clipboard is busy")

    def read_clipboard_text(self) -> str | None:
        import win32con
        board = self._open_clipboard()
        try:
            if board.IsClipboardFormatAvailable(win32con.CF_UNICODETEXT):
                return board.GetClipboardData(win32con.CF_UNICODETEXT)
            return None
        finally:
            board.CloseClipboard()

    def _write_clipboard_text(self, text: str) -> None:
        import win32con
        board = self._open_clipboard()
        try:
            board.EmptyClipboard()
            board.SetClipboardData(win32con.CF_UNICODETEXT, text)
        finally:
            board.CloseClipboard()

    def copy_selection(self, handle: int) -> str | None:
        if not self.focus(handle):
            raise OSError("the window could not be brought forward")
        try:
            before = self.read_clipboard_text()
        except OSError:
            before = None
        sequence = self.user.GetClipboardSequenceNumber()
        if not self.press_keys(handle, ("ctrl", "c")):
            raise OSError("the window was not in front")
        deadline = time.monotonic() + .8
        while self.user.GetClipboardSequenceNumber() == sequence and time.monotonic() < deadline:
            time.sleep(.03)
        if self.user.GetClipboardSequenceNumber() == sequence:
            return None  # Nothing was selected, so nothing was copied.
        text = self.read_clipboard_text()
        if before is not None:
            self._write_clipboard_text(before)  # The user's clipboard as it was.
        return text

    def paste_text(self, handle: int, text: str) -> bool:
        if not self.focus(handle):
            return False
        try:
            before = self.read_clipboard_text()
        except OSError:
            before = None
        self._write_clipboard_text(text)
        pasted = self.press_keys(handle, ("ctrl", "v"))
        time.sleep(.3)
        if before is not None:
            self._write_clipboard_text(before)
        return pasted

    def read_screen_text(self, handle: int) -> str | None:
        import json
        import tempfile
        if not self.focus(handle):
            raise OSError("the window could not be brought forward")
        time.sleep(.3)  # Let it finish drawing in front.
        width, height, pixels = capture_window(handle)
        descriptor, path = tempfile.mkstemp(prefix="noria-screen-", suffix=".bmp")
        try:
            with os.fdopen(descriptor, "wb") as file:
                file.write(bmp_bytes(width, height, pixels))
            output = run_powershell(ocr_script(path), timeout=40)
        finally:
            try:
                os.remove(path)  # The capture never stays on disk.
            except OSError:
                pass
        if output == "NOENGINE":
            raise OSError("Windows has no text-recognition language installed (Settings > Language)")
        try:
            lines = json.loads(output)
        except ValueError:
            return None
        if isinstance(lines, str):
            lines = [lines]
        return "\n".join(str(line) for line in lines if line) or None

    def get_toggle(self, setting: str) -> bool | None:
        if setting == "dark_mode":
            import winreg
            try:
                with winreg.OpenKey(winreg.HKEY_CURRENT_USER, self._PERSONALIZE) as key:
                    value, _kind = winreg.QueryValueEx(key, "AppsUseLightTheme")
            except OSError:
                return None
            return value == 0
        if setting in RADIO_KINDS:
            state = run_powershell(radio_script(RADIO_KINDS[setting]))
            return {"on": True, "off": False}.get(state)
        raise OSError("not a quick setting")

    def set_toggle(self, setting: str, on: bool) -> bool | None:
        if setting == "dark_mode":
            import winreg
            light = 0 if on else 1
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, self._PERSONALIZE, 0, winreg.KEY_SET_VALUE) as key:
                winreg.SetValueEx(key, "AppsUseLightTheme", 0, winreg.REG_DWORD, light)
                winreg.SetValueEx(key, "SystemUsesLightTheme", 0, winreg.REG_DWORD, light)
            # Tell open windows and the taskbar the theme changed (HWND_BROADCAST, WM_SETTINGCHANGE).
            result, area = ctypes.c_size_t(), ctypes.create_unicode_buffer("ImmersiveColorSet")
            self.user.SendMessageTimeoutW(wintypes.HWND(0xFFFF), 0x001A, 0, ctypes.addressof(area), 0x0002, 1000,
                                          ctypes.byref(result))
            return self.get_toggle("dark_mode")
        if setting in RADIO_KINDS:
            state = run_powershell(radio_script(RADIO_KINDS[setting], "On" if on else "Off"))
            if state.startswith("denied"):
                raise OSError("Windows refused: the switch may be managed by the device or turned off in Settings")
            if state == "none":
                raise OSError(f"this PC has no {'Bluetooth' if setting == 'bluetooth' else 'Wi-Fi'} radio")
            return {"on": True, "off": False}.get(state)
        raise OSError("not a quick setting")

    def open_notes_file(self, path: str) -> None:
        from noria.paths import data_dir
        target = os.path.normcase(os.path.abspath(path))
        if target != os.path.normcase(os.path.abspath(str(data_dir() / "notes.txt"))) or not os.path.isfile(target):
            raise OSError("Only Noria's notes file can be opened this way.")
        os.startfile(target)

    def open_app_uri(self, uri: str) -> None:
        from .play import allowed_uri
        if not allowed_uri(uri):
            raise OSError("Only allowlisted app links can be opened.")
        os.startfile(uri)

    def open_settings(self, uri: str) -> None:
        from .settings import URIS
        if uri not in URIS:  # Fixed pages only; never a URI the model wrote.
            raise OSError("Only the allowlisted Settings pages can be opened.")
        os.startfile(uri)

    def media_key(self, key: str) -> None:
        code = MEDIA_KEYS[key]
        self.user.keybd_event(code, 0, KEYEVENTF_EXTENDEDKEY, 0)
        self.user.keybd_event(code, 0, KEYEVENTF_EXTENDEDKEY | KEYEVENTF_KEYUP, 0)

    def lock(self) -> None:
        if not self.user.LockWorkStation():
            raise OSError("Windows did not lock the screen.")

    def battery(self) -> Battery:
        status = SYSTEM_POWER_STATUS()
        if not self.kernel.GetSystemPowerStatus(ctypes.byref(status)):
            return Battery(True)
        flag = status.BatteryFlag & 0xFF
        if flag == 128:
            return Battery(False)
        percent = status.BatteryLifePercent & 0xFF
        seconds = status.BatteryLifeTime
        return Battery(True, None if percent == 255 else percent,
                       None if flag == 255 else bool(flag & 8) or status.ACLineStatus == 1,
                       None if seconds == 0xFFFFFFFF else seconds // 60)

    # -- time -------------------------------------------------------------------

    def monotonic(self) -> float:
        return time.monotonic()

    def sleep(self, seconds: float) -> None:
        time.sleep(seconds)
