"""The small interface every Windows effect goes through.

The real implementation is tools.win32.Win32Desktop; tests use tools.fake.FakeDesktop.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class AppEntry:
    """One launchable app from the Start menu or the Apps folder."""
    name: str                   # display name, e.g. "Visual Studio Code"
    target: str                 # .lnk path, or an Apps-folder ID (AUMID or path-like ID)
    kind: str = "shortcut"      # shortcut | appsfolder
    executable: str | None = None  # resolved target executable, when known


@dataclass(frozen=True, slots=True)
class Window:
    handle: int
    title: str
    process: str                # executable file name, lowercased, e.g. "notepad.exe"
    pid: int = 0
    minimized: bool = False
    maximized: bool = False
    foreground: bool = False


@dataclass(frozen=True, slots=True)
class Battery:
    present: bool
    percent: int | None = None
    charging: bool | None = None
    minutes_left: int | None = None


class Desktop(ABC):
    # Apps
    @abstractmethod
    def app_entries(self) -> list[AppEntry]: ...
    @abstractmethod
    def launch(self, entry: AppEntry) -> None: ...

    # Windows (visible top-level app windows, front to back)
    @abstractmethod
    def windows(self) -> list[Window]: ...
    @abstractmethod
    def foreground(self) -> Window | None: ...
    @abstractmethod
    def focus(self, handle: int) -> bool:
        """Bring a window to the front; True only if it is then the foreground window."""
    @abstractmethod
    def show(self, handle: int, state: str) -> None:
        """state: minimise | maximise | restore."""
    @abstractmethod
    def close_window(self, handle: int) -> None:
        """Ask a window to close (WM_CLOSE); the app may prompt to save."""
    @abstractmethod
    def wait_ready(self, handle: int) -> None:
        """Wait briefly until a new window accepts input."""
    @abstractmethod
    def is_terminal(self, window: Window) -> bool:
        """True for console/terminal windows, including the one Noria runs in."""

    # Input
    @abstractmethod
    def type_text(self, handle: int, text: str) -> int:
        """Type Unicode text at the cursor of the foreground window ``handle``.
        A line break is the Enter key (type_text sends one only to plain editors).
        Stops if focus moves away; returns characters typed."""
    @abstractmethod
    def read_focused_text(self) -> str | None:
        """UI Automation readback of the focused control, or None if unsupported."""

    # System
    @abstractmethod
    def get_volume(self) -> tuple[int, bool]:
        """(level 0-100, muted)."""
    @abstractmethod
    def set_volume(self, level: int) -> None: ...
    @abstractmethod
    def set_mute(self, muted: bool) -> None: ...
    @abstractmethod
    def media_key(self, key: str) -> None:
        """key: play_pause | next | previous."""
    @abstractmethod
    def media_state(self) -> str | None:
        """Current playback: playing | paused | stopped | none (no player), or None if unknown."""
    @abstractmethod
    def lock(self) -> None: ...
    @abstractmethod
    def battery(self) -> Battery: ...
    @abstractmethod
    def get_brightness(self) -> int | None:
        """Built-in display brightness 0-100, or None when Windows cannot control it."""
    @abstractmethod
    def set_brightness(self, level: int) -> None: ...

    # Apps and power (milestone 2)
    @abstractmethod
    def terminate(self, pid: int) -> None:
        """Force-quit a process (TerminateProcess)."""
    @abstractmethod
    def schedule_shutdown(self, kind: str, seconds: int) -> None:
        """kind: restart | shutdown, after ``seconds``; Windows shows its own notice."""
    @abstractmethod
    def abort_shutdown(self) -> None:
        """Cancel a scheduled restart or shutdown (shutdown /a)."""
    @abstractmethod
    def suspend(self) -> None:
        """Put the PC to sleep (after a short delay so the reply can be heard)."""
    @abstractmethod
    def sign_out(self) -> None:
        """Sign the user out (after a short delay so the reply can be heard)."""

    # Web and observation (milestone 2)
    @abstractmethod
    def open_url(self, url: str, browser: AppEntry | None = None) -> None:
        """Open an http(s) URL in ``browser``, or the default browser when None."""
    @abstractmethod
    def read_controls(self, handle: int) -> dict:
        """UI Automation snapshot of one window: {"status", "controls": [...], "truncated"}.

        Each row: control_type, name (only where the redaction rules allow), password, visible,
        enabled, depth, parent_index, and for controls Noria may act on an opaque ``key`` (stable
        while the element exists), ``actions`` (invoke, toggle, select, expand, set_value, scroll,
        focus) and safe state (toggle, expanded, selected, scroll, and a value only for controls
        such as combo boxes; never the text of edit fields or documents)."""

    def act_control(self, handle: int, key: str, action: str, **options) -> dict:
        """One UI Automation action on the element ``key`` from the latest read: invoke | toggle |
        select | expand | collapse | set_value (``text``) | scroll (``direction``) | focus.
        Returns {"status": ok|stale|stale_window|unsupported|disabled|denied|error|timeout,
        "state": the element's state afterwards}; set_value adds "value_matches" (a boolean only,
        never the value). Not abstract, so older adapters keep working without UI control."""
        raise NotImplementedError("This desktop cannot act on window controls.")

    def press_keys(self, handle: int, keys: tuple[str, ...]) -> bool:
        """Press one allowlisted shortcut (e.g. ("ctrl", "s")) in the foreground window ``handle``;
        True when the keys were sent."""
        raise NotImplementedError("This desktop cannot press shortcuts.")

    def open_in_editor(self, entry: AppEntry, paths: list[str]) -> None:
        """Start VS Code (``entry``) with these folders and files open. Not abstract: only VS Code."""
        raise NotImplementedError("This desktop cannot open files in an editor.")

    def open_browser_page(self, url: str, browser: AppEntry) -> None:
        """Start ``browser`` (Chrome, Brave or Edge) on one of its own allowlisted pages
        (tools.browserpage.allowed_url). Not abstract: older adapters just cannot."""
        raise NotImplementedError("This desktop cannot open browser pages.")

    def read_clipboard_text(self) -> str | None:
        """The clipboard's text, or None. Not abstract."""
        raise NotImplementedError("This desktop cannot read the clipboard.")

    def copy_selection(self, handle: int) -> str | None:
        """The text selected in window ``handle`` (Ctrl+C, then the clipboard put back), or None. Not abstract."""
        raise NotImplementedError("This desktop cannot copy a selection.")

    def paste_text(self, handle: int, text: str) -> bool:
        """Paste ``text`` into window ``handle`` (clipboard and Ctrl+V, the clipboard put back). Not abstract."""
        raise NotImplementedError("This desktop cannot paste.")

    def read_screen_text(self, handle: int) -> str | None:
        """The words shown in window ``handle``, by Windows' offline text recognition. Not abstract."""
        raise NotImplementedError("This desktop cannot read the screen.")

    def get_toggle(self, setting: str) -> bool | None:
        """dark_mode | bluetooth | wifi: True when on, None when unknown. Not abstract."""
        raise NotImplementedError("This desktop cannot read quick settings.")

    def set_toggle(self, setting: str, on: bool) -> bool | None:
        """Switch dark_mode | bluetooth | wifi; returns the state read back afterwards (None: unknown)."""
        raise NotImplementedError("This desktop cannot switch quick settings.")

    def open_notes_file(self, path: str) -> None:
        """Open Noria's notes.txt (in its data folder, nothing else) in the default text editor. Not abstract."""
        raise NotImplementedError("This desktop cannot open the notes file.")

    def open_app_uri(self, uri: str) -> None:
        """Open one allowlisted app link (tools.play.allowed_uri, e.g. spotify:search:...). Not abstract."""
        raise NotImplementedError("This desktop cannot open app links.")

    def open_settings(self, uri: str) -> None:
        """Open one allowlisted ms-settings: page (tools.settings.URIS). Not abstract, so older
        adapters keep working; they just cannot open Settings."""
        raise NotImplementedError("This desktop cannot open Settings.")

    # Time
    @abstractmethod
    def monotonic(self) -> float: ...
    @abstractmethod
    def sleep(self, seconds: float) -> None: ...
