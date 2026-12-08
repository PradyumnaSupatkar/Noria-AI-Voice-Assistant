"""browser_page: open one of the browser's own pages (settings, history, downloads, extensions, bookmarks and a
few settings sections) in Chrome, Brave or Edge.

Web pages go through the Noria extension, but the browser's own pages (chrome://...) cannot run extension
scripts. Noria opens them by starting the browser with the page's address, from a fixed list (never an address
the model or a page wrote). Once open, the page is clicked like any app window, through UI Automation (the
"click" tool), so the usual control policy applies. Password, payment and address pages are never opened, and
the UI tools refuse to read a Password Manager window anyway.
"""

import re

from noria.agent.context import ToolContext
from noria.agent.policy import deny
from noria.agent.registry import REQUEST_PARAMETER, SAFE, Tool, ToolOutcome

PAGES = {
    "settings": "settings",
    "history": "history",
    "downloads": "downloads",
    "extensions": "extensions",
    "bookmarks": "bookmarks",
    "privacy": "settings/privacy",
    "appearance": "settings/appearance",
    "search engine": "settings/search",
    "default browser": "settings/defaultBrowser",
    "on startup": "settings/onStartup",
    "about": "settings/help",
}
_ALIASES = {"setting": "settings", "preferences": "settings", "options": "settings", "browsing history": "history",
            "download": "downloads", "download history": "downloads", "extension": "extensions",
            "add-ons": "extensions", "addons": "extensions", "bookmark": "bookmarks", "favourites": "bookmarks",
            "favorites": "bookmarks", "bookmark manager": "bookmarks", "privacy and security": "privacy",
            "privacy settings": "privacy", "security": "privacy", "theme": "appearance", "themes": "appearance",
            "search engines": "search engine", "startup": "on startup", "updates": "about", "update": "about",
            "version": "about", "about chrome": "about", "about brave": "about"}
REFUSED = re.compile(r"\b(?:passwords?|password\s+manager|passkeys?|payment(?:\s+methods?)?|cards?|addresses|"
                     r"autofill|sync)\b", re.I)
REFUSED_REASON = ("I don't open the browser's password, payment, address or sync pages. Please open that one "
                  "yourself.")
# Process name -> (browser as named in replies, address scheme).
BROWSERS = {"chrome.exe": ("Chrome", "chrome"), "brave.exe": ("Brave", "brave"), "msedge.exe": ("Edge", "edge")}
_NAMES = {"chrome": "Google Chrome", "google chrome": "Google Chrome", "brave": "Brave", "edge": "Microsoft Edge",
          "microsoft edge": "Microsoft Edge"}
# Window titles of the browser's own pages ("Settings - Google Chrome"): web page scripts cannot run there.
_INTERNAL_TITLE = re.compile(r"^(?:settings|history|downloads|extensions|bookmarks|new\s+tab|password\s+manager)"
                             r"(?:\s+-\s+[^-]+)?\s+-\s+(?:google\s+chrome|brave|microsoft\s+edge)\s*$", re.I)


def program(executable: str | None) -> str:
    """The program's file name, e.g. "chrome.exe"."""
    return str(executable or "").casefold().replace("/", "\\").rsplit("\\", 1)[-1]


def allowed_url(url: str, executable: str | None) -> bool:
    """The address is one of PAGES in this browser's own scheme, and the program is that browser."""
    name = program(executable)
    if name not in BROWSERS:
        return False
    return url in {f"{BROWSERS[name][1]}://{path}" for path in PAGES.values()}


def page_key(name: str) -> str | None:
    words = " ".join(str(name or "").casefold().replace("_", " ").split()).removesuffix(" page")
    words = re.sub(r"^(?:the|my)\s+", "", words)
    words = _ALIASES.get(words, words)
    return words if words in PAGES else None


def _entry(args: dict, context: ToolContext):
    """The installed browser to use: the one named, else the browser in front, else the user's choice, else
    the first of Chrome, Brave and Edge that is installed."""
    from .web import browser_choice
    wanted = [str(args.get("browser") or "").casefold()]
    try:
        front = next((w for w in context.desktop.windows()
                      if not w.minimized and not context.desktop.is_terminal(w)), None)
    except Exception:  # noqa: BLE001 - only the preference is lost
        front = None
    if front is not None and front.process.casefold() in BROWSERS:
        wanted.append(BROWSERS[front.process.casefold()][1])
    wanted += [str(browser_choice({}, context, None) or "").casefold(), "chrome", "brave", "edge"]
    for name in wanted:
        name = _NAMES.get(name.removesuffix(" browser").strip(), "")
        if not name:
            continue
        match = context.apps.find(name)
        entry = match.entry
        if entry is not None and program(entry.executable) in BROWSERS:
            return entry
    return None


def _check(args: dict, context: ToolContext):
    asked = str(args.get("page", ""))
    if REFUSED.search(asked) or REFUSED.search(getattr(context, "request", "") or ""):
        return deny(REFUSED_REASON)
    if page_key(asked) is None:
        return deny(f"I can open the browser's {', '.join(PAGES)} pages.")
    entry = _entry(args, context)
    if entry is None:
        return deny("Chrome, Brave or Edge is needed for that, and I couldn't find one installed.")
    if context.policy.blocked(name=entry.name, executable=entry.executable or entry.target):
        return deny(f"{entry.name} is blocked by Noria's safety settings.")
    return None


def _run(args: dict, context: ToolContext) -> ToolOutcome:
    key = page_key(str(args.get("page", "")))
    entry = _entry(args, context)
    shown, scheme = BROWSERS[program(entry.executable)]
    url = f"{scheme}://{PAGES[key]}"
    try:
        context.desktop.open_browser_page(url, entry)
    except OSError:
        return ToolOutcome("failed", f"{shown} could not be opened.")
    title = "settings" if PAGES[key].startswith("settings/") else key
    what = f"{shown}'s {key} settings" if title == "settings" and key != "settings" else f"{shown}'s {key}"
    return ToolOutcome("ok", f"Opened {what}. Its buttons can be clicked by name.", done=f"opened {what}",
                       data={"browser": shown, "page": key})


browser_page = Tool(
    name="browser_page", group="browserpages", tier=SAFE,
    description=("Open the web browser's own page: settings, history, downloads, extensions, bookmarks, privacy, "
                 "appearance, search engine, default browser, on startup, about (version and updates). Never "
                 "passwords or payment pages."),
    parameters={"type": "object", "properties": {
        "page": {"type": "string", "enum": list(PAGES)},
        "browser": {"type": "string", "enum": ["chrome", "brave", "edge"],
                    "description": "Only when the user named the browser"},
        "request": REQUEST_PARAMETER},
        "required": ["page", "request"]},
    run=_run, check=_check, describe=lambda args: f"open the browser's {args.get('page')}")


# -- routes the words fully describe -----------------------------------------------------------------------------
_BROWSER = r"(?P<browser>google\s+chrome|chrome|brave|microsoft\s+edge|edge|browser|browser's|chrome's|brave's|edge's)"
_LEAD = r"^\W*(?:(?:hey\s+)?noria\W+)?(?:please\s+)?(?:(?:can|could|would)\s+you\s+(?:please\s+)?)?"
_OPEN = r"(?:open|show(?:\s+me)?|go\s+to|take\s+me\s+to|bring\s+up|pull\s+up)\s+(?:the\s+|my\s+)?"
_PAGE = r"(?P<page>[a-z][a-z' -]{2,30}?)"
_ROUTES = (
    # "open chrome settings", "open brave's history", "show me the browser extensions page"
    re.compile(_LEAD + _OPEN + _BROWSER + r"\s+" + _PAGE + r"(?:\s+page)?\W*$", re.I),
    # "open history in chrome", "open the downloads page in brave", "open settings on the browser"
    re.compile(_LEAD + _OPEN + _PAGE + r"(?:\s+page)?\s+(?:in|on|of|for)\s+(?:the\s+|my\s+)?" + _BROWSER + r"\W*$", re.I),
    # "open my browsing history", "show my browser history"
    re.compile(_LEAD + _OPEN + r"(?P<page>browsing\s+history|browser\s+history|bookmark\s+manager)\W*$", re.I),
)


def browser_page_route(text: str) -> dict | None:
    """browser_page arguments for "open chrome settings" or "open my browsing history"; else None. "Open
    downloads" alone is the Downloads folder, so a browser must be named for the pages a folder shares."""
    text = " ".join(text.replace("’", "'").split())
    for pattern in _ROUTES:
        match = pattern.match(text)
        if not match:
            continue
        asked = match.group("page").removeprefix("browser ").strip()
        if REFUSED.search(asked):
            return {"refused": True}  # Answered in words; nothing opens.
        key = page_key(asked)
        if key is None:
            continue
        browser = (match.groupdict().get("browser") or "").casefold().removesuffix("'s")
        browser = {"google chrome": "chrome", "microsoft edge": "edge"}.get(browser, browser)
        return {"page": key, **({"browser": browser} if browser in {"chrome", "brave", "edge"} else {})}
    return None


def internal_page_in_front(context: ToolContext) -> bool:
    """The window in front (terminals aside) is a browser showing one of its own pages ("Settings - Google
    Chrome"), where the extension cannot click: UI Automation clicks there instead."""
    try:
        for window in context.desktop.windows():
            if window.minimized or context.desktop.is_terminal(window):
                continue
            return window.process.casefold() in BROWSERS and bool(_INTERNAL_TITLE.match(window.title or ""))
    except Exception:  # noqa: BLE001
        return False
    return False
