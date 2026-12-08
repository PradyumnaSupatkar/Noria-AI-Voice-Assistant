"""Session and per-request state shared by tools."""

from dataclasses import dataclass, field
import re

from .countdown import Countdown
from .policy import Policy
from .undo import UndoStack


@dataclass(slots=True)
class Launch:
    app: str                    # display name, e.g. "Notepad"
    handle: int | None          # window handle once seen, or None


@dataclass(slots=True)
class ToolContext:
    desktop: object             # a tools.adapter.Desktop
    apps: object                # a tools.app_index.AppIndex
    policy: Policy = field(default_factory=Policy)
    undo: UndoStack = field(default_factory=UndoStack)
    # Apps launched during the current request, newest last. type_text uses the
    # newest one when the user did not name a target window.
    launches: list[Launch] = field(default_factory=list)
    # A confirmed restart/shutdown waiting out its countdown.
    countdown: Countdown | None = None
    # Session privacy record for look_up: window titles and app/process names
    # that tools reported, and text the user asked to type. Never sent anywhere.
    observed: set[str] = field(default_factory=set)
    typed: list[str] = field(default_factory=list)
    # Values the user called a secret this session (never saved), and words tools returned from this PC (a look-up may
    # not hold one the user did not say).
    secrets: frozenset = frozenset()
    pc_words: set[str] = field(default_factory=set)
    request: str = ""           # The current user request (stays on this PC).
    said: str = ""              # The same request exactly as said (``request`` may be the corrected one).
    # Earlier requests this one answers (Noria asked a question in between), for grounding.
    earlier: tuple[str, ...] = ()
    # Optional setting: the browser for web actions when the user names none (None: Windows default).
    preferred_browser: str | None = None
    # The browser bridge (noria.browser.bridge.BrowserBridge or a fake), or None when not available.
    browser: object = None
    # (site, query) searches opened in this request, so a repeated search is not opened twice.
    searches: list = field(default_factory=list)
    # The local memory (noria.memory.store.MemoryStore), or None with --no-memory. Its facts are data
    # for the model; only its preferences are applied, by host code (browser routing).
    memory: object = None
    # UI Automation: the latest read of each window (handle -> tools.ui.UiRead), the window last
    # read or acted on in this request, and this request's resolved targets (shared by the policy
    # and the tool).
    ui_reads: dict = field(default_factory=dict)
    ui_last: int | None = None
    ui_session: int | None = None   # The window last read or acted on in this conversation
    ui_memo: dict = field(default_factory=dict)
    # Files (noria.files.disk.Files, or None when file actions are not set up): the items the last
    # file tool found or changed ("open it"), the choices Noria last asked between ("the second
    # one"), and this request's resolved targets (shared by the policy check and the tool).
    files: object = None
    file_last: list = field(default_factory=list)
    file_choices: list = field(default_factory=list)
    file_memo: dict = field(default_factory=dict)
    # The last web page read (noria.tools.page): url, title, payment flag and its elements' ids and names.
    page: object = None
    # Where notes and routines are kept (None: noria.paths.data_dir(); tests use a temporary folder).
    data_folder: object = None
    # Timers, alarms and reminders of this session (noria.tools.reminders.Reminders), created on first use.
    reminders: object = None
    now_fn: object = None       # The engine's wall clock (tests fix it).
    text_window: int | None = None  # The window text was last taken from ("paste it" goes back there).

    def data_path(self, name: str):
        from pathlib import Path
        if self.data_folder is None:
            from noria.paths import data_dir
            return data_dir() / name
        return Path(self.data_folder) / name

    def begin_request(self, request: str = "", earlier: tuple[str, ...] = ()) -> None:
        self.launches.clear()
        self.searches.clear()
        self.ui_memo.clear()
        self.file_memo.clear()
        self.ui_last = None
        self.request = self.said = request
        from noria.memory.safety import secret_values
        self.secrets |= secret_values(request)
        self.earlier = tuple(earlier)

    def saw(self, value) -> None:
        """Words a tool returned from this PC, a page or a file name (bounded)."""
        if isinstance(value, str):
            if len(self.pc_words) < 20000:
                self.pc_words.update(w for w in re.findall(r"[a-z0-9]+", value.casefold()) if len(w) >= 4)
        elif isinstance(value, dict):
            for item in value.values():
                self.saw(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                self.saw(item)

    def observe(self, *values) -> None:
        for value in values:
            if isinstance(value, str) and len(value.strip()) >= 3:
                self.observed.add(value.strip().casefold())
