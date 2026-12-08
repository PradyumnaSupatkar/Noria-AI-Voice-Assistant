"""Play something in one step: "play lofi hip hop" searches YouTube and plays the first video; "play Bohemian
Rhapsody on Spotify" opens Spotify's own search for it and presses the Play button of the best-matching result.

YouTube goes through the Noria extension (search, then the first result once the results page has loaded).
Without the extension the results open in the browser and the reply says nothing could be played. Spotify is
opened with its documented spotify:search: link (fixed form, the query escaped). Its result cards have Play
buttons named after them ("Play Teeth by 5 Seconds of Summer"); the one sharing most words with the request is
pressed through UI Automation, and the result is checked with Windows' media state.
"""

import re
from urllib.parse import quote, unquote

from noria.agent.context import ToolContext
from noria.agent.policy import deny
from noria.agent.registry import REQUEST_PARAMETER, SAFE, Tool, ToolOutcome

RESULT_ATTEMPTS = 16
RESULT_PAUSE = .5
CONNECT_SECONDS = 12.0
SPOTIFY_SEARCH = "spotify:search:"


def allowed_uri(uri: str) -> bool:
    """A Spotify search link with an escaped query and nothing else."""
    if not isinstance(uri, str) or not uri.startswith(SPOTIFY_SEARCH):
        return False
    query = uri[len(SPOTIFY_SEARCH):]
    return 0 < len(query) <= 900 and re.fullmatch(r"[A-Za-z0-9%._~-]+", query) is not None \
        and not re.search(r"[\x00-\x1f\x7f]", unquote(query))


def _query(args: dict) -> str:
    from .youtube import clean_query
    return clean_query(str(args.get("query", "")))[:200]


# -- YouTube ------------------------------------------------------------------------------------------------------

def _youtube_check(args: dict, context: ToolContext):
    return None if _query(args) else deny("Say what to play.")


def _youtube_run(args: dict, context: ToolContext) -> ToolOutcome:
    from noria.browser.bridge import BridgeError, BridgeUnavailable
    from .youtube import _run as youtube_run, _untrusted, UNTRUSTED_NOTE
    query = _query(args)
    bridge = getattr(context, "browser", None)
    if bridge is not None and not bridge.connected and hasattr(bridge, "wait_for_connection"):
        bridge.wait_for_connection()
    from .page import _bridge_name
    from .web import browser_choice
    wanted = _bridge_name(browser_choice({}, context, "youtube.com"))
    searched = youtube_run({"action": "search", "query": query, "request": "asked"}, context)
    if not searched.succeeded:
        return searched
    if bridge is not None and wanted and wanted not in bridge.connected:
        # The results opened in the user's browser for YouTube; its extension connects once it has started.
        for _wait in range(int(CONNECT_SECONDS / RESULT_PAUSE)):
            if wanted in bridge.connected:
                break
            context.desktop.sleep(RESULT_PAUSE)
    if bridge is None or not bridge.connected or (wanted and wanted not in bridge.connected):
        return ToolOutcome("ok", searched.message + " Nothing could be played without the extension.",
                           done=f"opened YouTube results for {query}", data=searched.data)
    result = {}
    for _attempt in range(RESULT_ATTEMPTS):
        context.desktop.sleep(RESULT_PAUSE)  # The results page loads after the search returns.
        try:
            result = bridge.youtube("play_result", {"n": 1})
        except BridgeUnavailable:
            break
        except BridgeError:
            result = {"error": "loading"}  # The script ran while the page was being replaced.
            continue
        if result.get("error") in ("not_results", "no_tab", "loading") or (
                result.get("error") == "no_result" and not result.get("count")):
            continue
        break
    if result.get("error") or not result:
        return ToolOutcome("failed", f"I searched YouTube for {query}, but the results did not load in time, so "
                                     "nothing was played.", done=f"searched YouTube for {query}")
    page = _untrusted(result)
    data = {**({"untrusted_page_data": page, "note": UNTRUSTED_NOTE} if page else {})}
    return ToolOutcome("ok", f"Playing the first YouTube result for {query}.", done=f"played {query} on YouTube",
                       data=data)


youtube_play = Tool(
    name="youtube_play", group="play", tier=SAFE,
    description="Search YouTube and play the first video, in one step: 'play lofi hip hop'.",
    parameters={"type": "object", "properties": {
        "query": {"type": "string", "minLength": 1, "maxLength": 200, "description": "what to play"},
        "request": REQUEST_PARAMETER},
        "required": ["query", "request"]},
    run=_youtube_run, check=_youtube_check, describe=lambda args: f"play {args.get('query')} on YouTube")


# -- Spotify ------------------------------------------------------------------------------------------------------

def _spotify(context: ToolContext):
    try:
        entry = context.apps.find("Spotify").entry
    except Exception:  # noqa: BLE001
        return None
    return entry if entry is not None and "spotify" in entry.name.casefold() else None


def _spotify_check(args: dict, context: ToolContext):
    if not _query(args):
        return deny("Say what to look for on Spotify.")
    entry = _spotify(context)
    if entry is None:
        return deny("Spotify isn't installed, so I can't search it. I can play it on YouTube instead.")
    if context.policy.blocked(name=entry.name, executable=entry.executable or entry.target):
        return deny("Spotify is blocked by Noria's safety settings.")
    return None


_FILLER = frozenset({"by", "the", "a", "an", "of", "on", "in", "and", "feat", "ft", "song", "track", "album", "from"})
SPOTIFY_ATTEMPTS = 16
SPOTIFY_PAUSE = .5


def _words(text: str) -> set:
    return set(re.findall(r"[a-z0-9]+", text.casefold())) - _FILLER


def best_play_button(rows: list, query: str) -> dict | None:
    """The result's Play button ("Play Teeth by 5 Seconds of Summer") sharing most words with the request; the
    first such one on a tie. The player's own bare "Play" button is never it (that only resumes)."""
    wanted, best = _words(query), None
    for row in rows:
        match = re.match(r"^play\s+(?P<what>.+)$", str(row.get("name") or ""), re.I)
        if not match or not row.get("key") or "invoke" not in row.get("actions", ("invoke",)):
            continue
        overlap = len(wanted & _words(match.group("what")))
        if overlap and (best is None or overlap > best[0]):
            best = (overlap, row)
    return best[1] if best else None


def _spotify_window(context: ToolContext):
    try:
        return next((w for w in context.desktop.windows() if w.process.casefold() == "spotify.exe" and not w.minimized),
                    None)
    except Exception:  # noqa: BLE001
        return None


def _spotify_run(args: dict, context: ToolContext) -> ToolOutcome:
    from .ui import _read
    query = _query(args)
    try:
        context.desktop.open_app_uri(SPOTIFY_SEARCH + quote(query, safe=""))
    except OSError:
        return ToolOutcome("failed", "Spotify could not be opened.")
    for _attempt in range(SPOTIFY_ATTEMPTS):
        context.desktop.sleep(SPOTIFY_PAUSE)  # Spotify starts or switches to its search, then shows results.
        window = _spotify_window(context)
        if window is None:
            continue
        read = _read(context, window, remember=False)
        if isinstance(read, str):
            continue
        button = best_play_button(read.rows, query)
        if button is None:
            continue
        try:
            acted = context.desktop.act_control(window.handle, button["key"], "invoke")
        except (NotImplementedError, OSError):
            break
        if not isinstance(acted, dict) or acted.get("status") != "ok":
            continue  # The results changed under the click; read them again.
        for _check in range(4):
            context.desktop.sleep(SPOTIFY_PAUSE)
            if context.desktop.media_state() == "playing":
                return ToolOutcome("ok", f"Playing {query} on Spotify.", done=f"played {query} on Spotify")
        return ToolOutcome("unverified", f"Pressed play on Spotify's result for {query}; Windows does not report it "
                                         "playing yet.", done=f"pressed play on {query} in Spotify")
    return ToolOutcome("unverified", f"Opened Spotify's search for {query}, but found no result to play. To play one, "
                                     "the user says 'click' and its name.", done=f"searched Spotify for {query}")


spotify_search = Tool(
    name="spotify_search", group="play", tier=SAFE,
    description="Play a song, artist, album or podcast in the Spotify app: its search, then the best match's Play.",
    parameters={"type": "object", "properties": {
        "query": {"type": "string", "minLength": 1, "maxLength": 200, "description": "what to look for"},
        "request": REQUEST_PARAMETER},
        "required": ["query", "request"]},
    run=_spotify_run, check=_spotify_check, describe=lambda args: f"search Spotify for {args.get('query')}")

PLAY_TOOLS = (youtube_play, spotify_search)


# -- the route ----------------------------------------------------------------------------------------------------
_PLAY = re.compile(r"^\W*(?:(?:hey\s+)?noria\W+)?(?:please\s+)?(?:(?:can|could|would)\s+you\s+(?:please\s+)?)?"
                   r"(?:play|put\s+on|listen\s+to)\s+(?:me\s+)?(?P<q>.{2,150}?)"
                   r"(?:\s+(?:on|in|from|using|with)\s+(?:the\s+)?(?P<where>you\s?tube|spotify)(?:\s+app)?)?"
                   r"(?:\s+(?:please|for\s+me|now))*\W*$", re.I)
_GENERIC = frozenset({"music", "some music", "something", "a song", "songs", "a video", "it", "that", "this",
                      "the video", "video", "the song", "the music", "media", "audio", "next", "previous",
                      "the next one", "the next song", "the next video", "the previous one", "anything", "a game",
                      "the playlist", "my playlist", "a playlist", "youtube", "spotify", "you tube"})
_NOT_A_SEARCH = re.compile(r"\.\w{2,4}\b|\b(?:file|folder|downloads|documents|desktop|again|from\s+the\s+(?:start|"
                           r"beginning)|latest|newest|most\s+recent|game|games|result|first\s+one|second\s+one|"
                           r"third\s+one)\b|\b(?:at|to)\s+\d", re.I)


def play_route(text: str) -> tuple[str, dict] | None:
    """("youtube_play" | "spotify_search", {"query"}) when the words ask to play something by name ("play lofi
    hip hop", "put on Bohemian Rhapsody on Spotify"); None for resuming, files, the newest upload and anything
    that names no song or video."""
    text = " ".join(text.replace("’", "'").split())
    match = _PLAY.match(text)
    if not match:
        return None
    query = match.group("q").strip(" .,!?\"'")
    query = re.sub(r"^(?:the\s+song|the\s+video|the\s+track|song|video|track)\s+", "", query, flags=re.I).strip()
    if not query or query.casefold() in _GENERIC or _NOT_A_SEARCH.search(query):
        return None
    where = (match.group("where") or "").casefold().replace(" ", "")
    return ("spotify_search" if where == "spotify" else "youtube_play"), {"query": query}
