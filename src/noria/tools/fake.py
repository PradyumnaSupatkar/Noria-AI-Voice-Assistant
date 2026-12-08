"""An in-memory desktop for tests and dry runs. Nothing here touches Windows."""

from copy import deepcopy
from dataclasses import replace
from datetime import datetime

from .adapter import AppEntry, Battery, Desktop, Window

DEFAULT_APPS = (
    AppEntry("Notepad", "Microsoft.WindowsNotepad_8wekyb3d8bbwe!App", "appsfolder"),
    AppEntry("Calculator", "Microsoft.WindowsCalculator_8wekyb3d8bbwe!App", "appsfolder"),
    AppEntry("Visual Studio Code", r"C:\ProgramData\Start Menu\Visual Studio Code.lnk", "shortcut",
             r"C:\Users\me\AppData\Local\Programs\Microsoft VS Code\Code.exe"),
    AppEntry("Spotify", "SpotifyAB.SpotifyMusic_zpdnekdrzrea0!Spotify", "appsfolder"),
    AppEntry("Google Chrome", r"C:\ProgramData\Start Menu\Google Chrome.lnk", "shortcut",
             r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    AppEntry("Command Prompt", r"C:\Users\me\Start Menu\System Tools\Command Prompt.lnk", "shortcut",
             r"C:\Windows\System32\cmd.exe"),
    AppEntry("Windows PowerShell", r"C:\Users\me\Start Menu\Windows PowerShell.lnk", "shortcut",
             r"C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe"),
    AppEntry("Terminal", "Microsoft.WindowsTerminal_8wekyb3d8bbwe!App", "appsfolder"),
    AppEntry("Visual Studio 2022", r"C:\ProgramData\Start Menu\Visual Studio 2022.lnk", "shortcut",
             r"C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\IDE\devenv.exe"),
)

# What a launch of each app opens: (title, process).
LAUNCH_WINDOWS = {
    "Notepad": ("Untitled - Notepad", "notepad.exe"),
    "Calculator": ("Calculator", "applicationframehost.exe"),
    "Visual Studio Code": ("Welcome - Visual Studio Code", "code.exe"),
    "Spotify": ("Spotify Premium", "spotify.exe"),
    "Google Chrome": ("New Tab - Google Chrome", "chrome.exe"),
    "Visual Studio 2022": ("Visual Studio 2022", "devenv.exe"),
    "Settings": ("Settings", "systemsettings.exe"),
}
TERMINALS = frozenset({"windowsterminal.exe", "conhost.exe", "openconsole.exe", "cmd.exe", "powershell.exe",
                       "pwsh.exe", "wt.exe"})


class FakeDesktop(Desktop):
    def __init__(self, *, apps=DEFAULT_APPS, windows=None, volume: int = 50, muted: bool = False,
                 battery: Battery = Battery(True, 76, False, 190), focus_allowed: bool = True,
                 readback: bool = True, slow_apps=(), silent_apps=(), playback: str | None = "playing",
                 brightness: int | None = 70, stubborn_apps=()) -> None:
        self.apps = list(apps)
        # Front to back. By default Noria's own terminal is in front, as in `noria chat`.
        self._windows: list[Window] = list(windows) if windows is not None else [
            Window(1, "Noria - Terminal", "windowsterminal.exe", 100)]
        self._next_handle = 1000
        self.volume, self.muted = volume, muted
        self._battery = battery
        self.focus_allowed, self.readback = focus_allowed, readback
        self.slow_apps, self.silent_apps = set(slow_apps), set(silent_apps)
        self.text: dict[int, str] = {}
        self.launched: list[str] = []
        self.typed: list[tuple[int, str]] = []
        self.media: list[str] = []
        self.closed: list[int] = []
        self.locked = False
        self.playback, self.brightness = playback, brightness
        self.stubborn_apps = set(stubborn_apps)   # processes whose windows ignore WM_CLOSE (unsaved work)
        self.terminated: list[int] = []
        self.power: list[tuple[str, int]] = []
        self.scheduled: str | None = None
        self.opened_urls: list[str] = []
        self.browser_pages: list[tuple[str, str]] = []
        self.app_uris: list[str] = []
        self.opened_notes: list[str] = []
        self.toggles: dict = {"dark_mode": False, "bluetooth": True, "wifi": True}
        self.toggle_effects: list = []
        self.clipboard: str | None = None
        self.selections: dict = {}
        self.screen_text: dict = {}
        self.pasted: list = []
        self.url_browsers: list[str | None] = []  # None: the default browser
        self.settings_opened: list[str] = []      # ms-settings: URIs
        self.controls: dict[int, list[dict]] = {}
        # Fake UI Automation: controls for windows opened later (title substring -> controls),
        # per-window shortcut reactions (handle -> {"ctrl+s": reaction}), and every UI action
        # taken: ("click" | "set" | "scroll" | "keys", handle, detail...).
        self.window_controls: dict[str, list[dict]] = {}
        self.key_reactions: dict[int, dict] = {}
        self.ui_effects: list[tuple] = []
        self.focused_field: tuple[int, str] | None = None
        self._next_key = 0
        self.clock = 0.0
        self._pending: list[tuple[float, Window]] = []

    # helpers for tests
    def add_window(self, title: str, process: str, *, front: bool = True, pid: int | None = None) -> Window:
        handle = self._new_handle()
        window = Window(handle, title, process, pid if pid is not None else handle)
        self._windows.insert(0 if front else len(self._windows), window)
        return window

    def window(self, handle: int) -> Window | None:
        return next((w for w in self.windows() if w.handle == handle), None)

    def _new_handle(self) -> int:
        self._next_handle += 1
        return self._next_handle

    def _arrive(self) -> None:
        for when, window in list(self._pending):
            if self.clock >= when:
                self._pending.remove((when, window))
                self._windows.insert(0, window)

    # Desktop
    def app_entries(self):
        return list(self.apps)

    def launch(self, entry: AppEntry) -> None:
        self.launched.append(entry.name)
        if entry.name in self.silent_apps:
            return
        for window in self._windows:
            title, process = LAUNCH_WINDOWS.get(entry.name, (entry.name, ""))
            if window.process == process and process:
                self._windows.remove(window)
                self._windows.insert(0, replace(window, minimized=False))  # Already open: comes to the front.
                return
        title, process = LAUNCH_WINDOWS.get(entry.name, (entry.name, entry.name.casefold().replace(" ", "") + ".exe"))
        handle = self._new_handle()
        window = Window(handle, title, process, handle)
        self._template_controls(window)
        if entry.name in self.slow_apps:
            self._pending.append((self.clock + 2.0, window))
        else:
            self._windows.insert(0, window)

    def windows(self):
        self._arrive()
        front = next((w.handle for w in self._windows if not w.minimized), None)
        return [replace(w, foreground=w.handle == front) for w in self._windows]

    def foreground(self):
        return next((w for w in self.windows() if w.foreground), None)

    def focus(self, handle: int) -> bool:
        if not self.focus_allowed:
            return False
        for window in self._windows:
            if window.handle == handle:
                self._windows.remove(window)
                self._windows.insert(0, replace(window, minimized=False))
                return True
        return False

    def show(self, handle: int, state: str) -> None:
        for index, window in enumerate(self._windows):
            if window.handle == handle:
                if state == "minimise":
                    self._windows[index] = replace(window, minimized=True)
                elif state == "maximise":
                    self._windows[index] = replace(window, minimized=False, maximized=True)
                else:
                    self._windows[index] = replace(window, minimized=False, maximized=False)

    def close_window(self, handle: int) -> None:
        self.closed.append(handle)
        self._windows = [w for w in self._windows if w.handle != handle or w.process in self.stubborn_apps]

    def wait_ready(self, handle: int) -> None:
        pass

    def is_terminal(self, window: Window) -> bool:
        return window.process in TERMINALS

    # -- a tiny VS Code for edit_line: Ctrl+G, the line number, Enter, End, typing, Ctrl+S onto the real file --

    def open_in_editor(self, entry: AppEntry, paths: list[str]) -> None:
        import ntpath
        self.launched.append(entry.name)
        folder, file = paths[0], paths[-1]
        if getattr(self, "editor_fails", False):
            return
        window = self.add_window(f"{ntpath.basename(file)} - {ntpath.basename(folder)} - Visual Studio Code", "code.exe")
        with open(file, encoding="utf-8", newline="") as handle:
            lines = handle.read().splitlines(keepends=True)
        self.editors = getattr(self, "editors", {})
        self.editors[window.handle] = {"path": file, "lines": lines, "line": 1, "goto": None}

    def _editor_keys(self, handle: int, combo: str) -> None:
        editor = getattr(self, "editors", {}).get(handle)
        if editor is None:
            return
        if combo == "ctrl+g":
            editor["goto"] = ""
        elif combo == "enter" and editor["goto"] is not None:
            editor["line"], editor["goto"] = int(editor["goto"] or 1), None
        elif combo == "ctrl+s":
            with open(editor["path"], "w", encoding="utf-8", newline="") as handle:
                handle.write("".join(editor["lines"]))

    def _editor_type(self, handle: int, text: str) -> bool:
        editor = getattr(self, "editors", {}).get(handle)
        if editor is None:
            return False
        if editor["goto"] is not None:
            editor["goto"] += text
        else:
            line = editor["lines"][editor["line"] - 1]
            body = line.rstrip("\r\n")
            editor["lines"][editor["line"] - 1] = body + text + line[len(body):]
        return True

    def type_text(self, handle: int, text: str) -> int:
        front = self.foreground()
        if front is None or front.handle != handle:
            return 0
        if self._editor_type(handle, text):
            self.typed.append((handle, text))
            return len(text)
        field = self._focused_control()
        if field is not None:  # A focused edit field (set_field's typing fallback) takes the keys.
            field["text"] = text if field.pop("selected_all", False) else field.get("text", "") + text
        else:
            self.text[handle] = self.text.get(handle, "") + text
        self.typed.append((handle, text))
        return len(text)

    def read_focused_text(self):
        front = self.foreground()
        field = self._focused_control()
        if field is not None:
            return field.get("text", "") if self.readback else None
        return self.text.get(front.handle, "") if self.readback and front is not None else None

    def get_volume(self):
        return self.volume, self.muted

    def set_volume(self, level: int) -> None:
        self.volume = level

    def set_mute(self, muted: bool) -> None:
        self.muted = muted

    def media_key(self, key: str) -> None:
        self.media.append(key)

    def media_state(self):
        return self.playback

    def lock(self) -> None:
        self.locked = True

    def battery(self):
        return self._battery

    def get_brightness(self):
        return self.brightness

    def set_brightness(self, level: int) -> None:
        if self.brightness is None:
            raise OSError("This display has no adjustable brightness.")
        self.brightness = level

    def terminate(self, pid: int) -> None:
        self.terminated.append(pid)
        self._windows = [w for w in self._windows if w.pid != pid]

    def schedule_shutdown(self, kind: str, seconds: int) -> None:
        self.power.append((kind, seconds))
        self.scheduled = kind

    def abort_shutdown(self) -> None:
        self.power.append(("abort", 0))
        self.scheduled = None

    def suspend(self) -> None:
        self.power.append(("sleep", 0))

    def sign_out(self) -> None:
        self.power.append(("sign_out", 0))

    def open_url(self, url: str, browser=None) -> None:
        self.opened_urls.append(url)
        self.url_browsers.append(browser.name if browser is not None else None)

    def open_browser_page(self, url: str, browser) -> None:
        from .browserpage import allowed_url
        if not allowed_url(url, browser.executable if browser is not None else None):
            raise OSError("Only the allowlisted browser pages can be opened.")
        self.browser_pages.append((url, browser.name))

    def read_clipboard_text(self) -> str | None:
        return self.clipboard

    def copy_selection(self, handle: int) -> str | None:
        return self.selections.get(handle)

    def paste_text(self, handle: int, text: str) -> bool:
        self.pasted.append((handle, text))
        return True

    def read_screen_text(self, handle: int) -> str | None:
        return self.screen_text.get(handle)

    def get_toggle(self, setting: str) -> bool | None:
        return self.toggles.get(setting)

    def set_toggle(self, setting: str, on: bool) -> bool | None:
        if setting not in {"dark_mode", "bluetooth", "wifi"}:
            raise OSError("not a quick setting")
        self.toggles[setting] = on
        self.toggle_effects.append((setting, on))
        return on

    def open_notes_file(self, path: str) -> None:
        if not str(path).endswith("notes.txt"):
            raise OSError("Only Noria's notes file can be opened this way.")
        self.opened_notes.append(str(path))

    def open_app_uri(self, uri: str) -> None:
        from .play import allowed_uri
        if not allowed_uri(uri):
            raise OSError("Only allowlisted app links can be opened.")
        self.app_uris.append(uri)

    def open_settings(self, uri: str) -> None:
        from .settings import URIS
        if uri not in URIS:
            raise OSError("Only the allowlisted Settings pages can be opened.")
        self.settings_opened.append(uri)

    # -- fake UI Automation ----------------------------------------------------------------------

    # A control is a dict: control_type, name, and optionally enabled, password, visible, hidden
    # (not shown until revealed), actions (else by type, below), toggle, selected, expanded,
    # scroll, value (shown only for combo boxes and similar), text (an edit field's contents:
    # private, never in a row), group (radio/tab group), children (shown while expanded),
    # value_pattern (False: set_value unsupported), garble (set_value stores a changed text),
    # and on_click / on_set reactions: {"title", "reveal": [controls], "hide": [names],
    # "open_window": {"title", "process", "controls"}, "close": true, "noop": true}.
    _ACTIONS = {"Button": ["invoke"], "SplitButton": ["invoke"], "Hyperlink": ["invoke"], "MenuItem": ["invoke"],
                "CheckBox": ["toggle"], "RadioButton": ["select"], "ListItem": ["select"], "TabItem": ["select"],
                "TreeItem": ["select"], "Edit": ["set_value", "focus"], "ComboBox": ["expand"]}
    _SAFE_VALUES = frozenset({"ComboBox", "Slider", "Spinner", "ProgressBar"})
    _PRIVATE = frozenset({"text", "on_click", "on_set", "children", "garble", "value_pattern", "hidden", "group",
                          "selected_all"})

    def _template_controls(self, window: Window) -> None:
        for key, controls in self.window_controls.items():
            if key.casefold() in window.title.casefold():
                self.controls[window.handle] = deepcopy(controls)
                return

    def _actions(self, control: dict) -> list[str]:
        if "actions" in control:
            return list(control["actions"])
        actions = list(self._ACTIONS.get(control.get("control_type"), ()))
        if control.get("children") is not None:
            actions = ["expand"]  # A menu header opens its menu.
        if "scroll" in control:
            actions.append("scroll")
        if control.get("value_pattern") is False and "set_value" in actions:
            actions.remove("set_value")
        return actions

    def _visible_controls(self, handle: int) -> list[dict]:
        rows = []
        for control in self.controls.get(handle, ()):
            if control.get("hidden"):
                continue
            rows.append(control)
            if control.get("expanded") and control.get("children"):
                rows += [child for child in control["children"] if not child.get("hidden")]
        return rows

    def _key_of(self, control: dict) -> str:
        if "key" not in control:
            self._next_key += 1
            control["key"] = f"fake.{self._next_key}"
        return control["key"]

    def _row(self, control: dict) -> dict:
        row = {"password": False, "visible": True, "enabled": True,
               **{k: v for k, v in control.items() if k not in self._PRIVATE and k != "key"}}
        if row.get("password") is not False:
            row.pop("name", None)  # As the worker: nothing of a password field is read.
            return row
        if row.get("visible") is not True or row.get("redacted") not in (None, "content_name", "text_input",
                                                                        "document_text"):
            return row
        if row.get("redacted"):
            row.pop("name", None)  # Its name is not read, but it can still be acted on (a document's scroll).
        if control.get("control_type") not in self._SAFE_VALUES:
            row.pop("value", None)
        actions = self._actions(control)
        if actions:
            row["key"], row["actions"] = self._key_of(control), actions
        if control.get("children") is not None:
            row["expanded"] = bool(control.get("expanded"))
        return row

    def read_controls(self, handle: int) -> dict:
        if self.window(handle) is None:
            return {"status": "stale_window"}
        return {"status": "ok", "controls": [self._row(c) for c in self._visible_controls(handle)], "truncated": False}

    def _state(self, control: dict) -> dict:
        state = {k: control[k] for k in ("toggle", "selected", "scroll") if k in control}
        if control.get("children") is not None or "expanded" in control:
            state["expanded"] = bool(control.get("expanded"))
        if control.get("control_type") in self._SAFE_VALUES and "value" in control:
            state["value"] = control["value"]
        return state

    def _react(self, handle: int, reaction) -> None:
        if not isinstance(reaction, dict) or reaction.get("noop"):
            return
        if "title" in reaction:
            self._windows = [replace(w, title=reaction["title"]) if w.handle == handle else w for w in self._windows]
        for name in reaction.get("hide", ()):
            for control in self.controls.get(handle, ()):
                if control.get("name") == name:
                    control["hidden"] = True
        for control in reaction.get("reveal", ()):
            existing = next((c for c in self.controls.get(handle, ()) if c.get("name") == control.get("name")
                             and c.get("control_type") == control.get("control_type")), None)
            if existing is not None:
                existing["hidden"] = False
            else:
                self.controls.setdefault(handle, []).append(deepcopy(control))
        if reaction.get("open_window"):
            spec = reaction["open_window"]
            window = self.add_window(spec["title"], spec.get("process", "dialog.exe"))
            self.controls[window.handle] = deepcopy(spec.get("controls", []))
        if reaction.get("close"):
            self.close_window(handle)

    def act_control(self, handle: int, key: str, action: str, **options) -> dict:
        if self.window(handle) is None:
            return {"status": "stale_window"}
        control = next((c for c in self._visible_controls(handle) if c.get("key") == key), None)
        if control is None:
            return {"status": "stale"}
        if control.get("password", False) is not False:
            return {"status": "denied"}
        if control.get("enabled", True) is False:
            return {"status": "disabled"}
        if action not in self._actions(control) and not (action == "collapse" and "expand" in self._actions(control)):
            return {"status": "unsupported"}
        name, result = control.get("name", ""), {"status": "ok"}
        if action in ("invoke", "toggle", "select", "expand", "collapse"):
            if action == "toggle":
                want = options.get("state")
                current = control.get("toggle", "off")
                control["toggle"] = want if want in ("on", "off") else ("off" if current == "on" else "on")
            elif action == "select":
                for other in self.controls.get(handle, ()):
                    if other is not control and other.get("group") is not None and other.get("group") == control.get("group"):
                        other["selected"] = False
                control["selected"] = True
            elif action in ("expand", "collapse"):
                control["expanded"] = action == "expand"
            self.ui_effects.append(("click", handle, name))
            self._react(handle, control.get("on_click"))
        elif action == "set_value":
            text = options.get("text", "")
            control["text"] = text[:-1] if control.get("garble") and text else text
            result["value_matches"] = control["text"] == text
            self.ui_effects.append(("set", handle, name, control["text"]))
            self._react(handle, control.get("on_set"))
        elif action == "scroll":
            before = float(control.get("scroll", 0))
            step = -50.0 if options.get("direction") in ("up", "left") else 50.0
            control["scroll"] = max(0.0, min(100.0, before + step))
            result["moved"] = control["scroll"] != before
            self.ui_effects.append(("scroll", handle, name, options.get("direction", "down")))
        elif action == "focus":
            self.focused_field = (handle, key)
            result["focused"] = True
        result["state"] = self._state(control)
        return result

    def press_keys(self, handle: int, keys: tuple[str, ...]) -> bool:
        front = self.foreground()
        if front is None or front.handle != handle:
            return False
        combo = "+".join(keys)
        self.ui_effects.append(("keys", handle, combo))
        field = self._focused_control()
        if combo == "ctrl+a" and field is not None:
            field["selected_all"] = True  # The next typing replaces the field's text, as in a real text box.
        self._react(handle, self.key_reactions.get(handle, {}).get(combo))
        self._editor_keys(handle, combo)
        return True

    def _focused_control(self):
        if self.focused_field is None:
            return None
        handle, key = self.focused_field
        front = self.foreground()
        if front is None or front.handle != handle:
            return None
        return next((c for c in self._visible_controls(handle) if c.get("key") == key), None)

    def monotonic(self) -> float:
        return self.clock

    def sleep(self, seconds: float) -> None:
        self.clock += seconds

    def now(self) -> datetime:
        return datetime(2026, 11, 22, 15, 42).astimezone()
