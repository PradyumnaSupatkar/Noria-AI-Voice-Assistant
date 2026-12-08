"""Keyword-based tool-group selection. It controls visibility only, never permission."""

import re

from .confirm import one_edit

CORE_TOOLS = ("launch_app", "type_text", "undo_last")
# Shown beside the core tools when no keyword group matches.
FALLBACK_TOOLS = ("volume", "media", "window_action", "power", "look_up")
MAX_VISIBLE_TOOLS = 8  # OllamaClient accepts at most eight tool definitions.

GROUP_KEYWORDS = {
    "apps": ("open", "launch", "start", "run", "app", "apps", "application", "program", "close", "quit",
             "exit", "kill", "force", "frozen", "not responding"),
    "input": ("type", "write", "enter", "text", "dictate", "put"),
    "windows": ("window", "windows", "minimise", "minimize", "maximise", "maximize", "restore",
                "focus", "switch to", "bring up", "bring back", "front", "foreground", "hide",
                "full screen", "fullscreen", "what's open", "what is open", "open apps"),
    # Controls inside a window (read_window, click, set_field, press_shortcut, scroll).
    "ui": ("click", "press", "tap", "select", "choose", "tick", "untick", "uncheck", "check box", "checkbox",
           "toggle", "field", "box", "text box", "textbox", "search box", "fill in", "scroll", "page down", "page up",
           "shortcut", "keyboard shortcut", "ctrl", "control+", "alt+", "escape", "zoom in", "zoom out",
           "on my screen", "on the screen", "on screen", "this window", "the window say", "window show",
           "window shows", "this dialog", "dialog",
           "button", "buttons", "menu", "menus", "tab", "tabs", "controls", "options", "dropdown", "drop-down",
           "drop down", "what's on", "what is on", "inspect", "read the window", "what can you see", "see in",
           "describe the"),
    "system": ("time", "clock", "date", "day", "battery", "charge", "charging", "power left"),
    "audio": ("volume", "louder", "quieter", "softer", "mute", "unmute", "sound", "audio", "loud", "quiet",
              "music", "song", "track", "play", "pause", "resume", "skip", "next", "previous", "media",
              "playback", "video", "podcast"),
    "display": ("brightness", "brighter", "dimmer", "dim", "screen bright", "too bright", "too dark", "darker"),
    "power": ("lock", "sleep", "restart", "reboot", "shut down", "shutdown", "sign out", "log off", "log out",
              "turn off the computer", "turn off my computer", "turn off the pc", "power off"),
    "web": ("search", "google", "website", "web site", "site", "browse", "browser", "url", "link", "http",
            "https", "web", "online", "youtube", "amazon", "github"),
    "knowledge": ("who", "what", "when", "where", "which", "why", "how many", "how much", "how old", "how tall",
                  "how long", "how far", "champion", "championship", "championships", "won", "win", "winner",
                  "population", "capital", "born", "died", "founded", "invented", "discovered", "president",
                  "prime minister", "wikipedia", "look up", "tell me about", "history of", "fact", "facts",
                  "record", "tallest", "largest", "biggest", "oldest", "first"),
    "undo": ("undo", "revert", "take back", "put it back", "change it back"),
    # Noria's local memory (remember, forget, recall).
    "memory": ("remember", "forget", "from now on", "about me", "know about me", "by default", "my favourite",
               "my favorite", "i prefer", "call me", "my name is", "keep in mind", "going forward", "in future"),
    # Pages of Windows Settings (open_settings): things Windows lets only the user change.
    "settings": ("settings", "default browser", "default app", "default apps", "default program",
                 "bluetooth", "wifi", "wi-fi", "notifications", "notification", "windows update", "updates",
                 "control panel", "display settings", "sound settings", "power settings", "battery settings"),
    # Files and folders in the user's places (find, list, open, create, rename, move, copy, delete).
    "files": ("file", "files", "folder", "folders", "pdf", "pdfs", "document", "documents", "photos", "pictures",
              "downloads", "downloaded", "download folder", "desktop", "rename", "move", "copy", "delete", "recycle bin",
              "trash", "spreadsheet", "spreadsheets", "screenshot", "screenshots", "d drive", "docx", "xlsx", "txt",
              "this file", "these files", "selected files", "find my", "look for my", "locate my"),
    # A known command of a known desktop app (app_command): Claude, VS Code, Spotify, Discord, Slack, Teams.
    "appcmd": ("command palette", "new chat", "new conversation", "quick open", "go to line", "quick switcher",
               "toggle sidebar", "toggle panel", "source control", "extensions view"),
    # Web pages in the browser's front tab (read_page, click_page, fill_page, scroll_page, navigate).
    "page": ("page", "web page", "webpage", "this site", "the site", "website", "link", "links", "leetcode",
             "github", "stack overflow", "stackoverflow", "reddit", "on the page", "this page", "the form",
             "sign in", "log in", "sign up", "checkout", "search box on"),
    # "play the latest X": the newest upload on YouTube (youtube_latest).
    "latest": ("latest", "newest", "most recent"),
    # Programs: uninstalling opens Settings > Installed apps for the user (uninstall_app).
    "uninstall": ("uninstall", "remove the program", "remove program", "remove the app", "remove app"),
    # YouTube in the browser, through the Noria extension.
    "browser": ("youtube", "you tube", "video", "videos", "captions", "caption", "subtitles", "subtitle", "cc",
                "fullscreen", "full screen", "quality", "resolution", "1080p", "720p", "480p", "1440p", "4k",
                "playback speed", "speed", "faster", "slower", "skip ad", "skip the ad", "skip this ad", "ad",
                "ads", "what's playing", "what is playing", "now playing", "rewind", "fast forward",
                "seek", "jump to", "go back", "first one", "second one", "third one", "fourth one", "fifth one",
                "result", "results", "next video", "previous video", "channel",
                # Seeking is said without naming the video: "skip ahead 30 seconds", "jump to 1:30".
                "skip ahead", "skip forward", "skip back", "go forward", "minute mark", "seconds", "jump"),
    # The browser's own pages (browser_page): settings, history, downloads, extensions, bookmarks.
    "browserpages": ("chrome settings", "brave settings", "edge settings", "browser settings", "browsing history",
                     "browser history", "chrome history", "brave history", "chrome extensions", "brave extensions",
                     "browser extensions", "extensions page", "chrome downloads", "brave downloads", "bookmarks",
                     "bookmark manager", "chrome's", "brave's", "browser's"),
    # Timers, alarms and reminders (reminder).
    "timers": ("timer", "timers", "alarm", "alarms", "remind me", "reminder", "reminders", "wake me up"),
    # Quick toggles (quick_setting): dark mode, Bluetooth, Wi-Fi; pages for night light, do not disturb, airplane.
    "toggles": ("dark mode", "light mode", "dark theme", "night light", "do not disturb", "airplane mode",
                "flight mode", "bluetooth", "wifi", "wi-fi"),
    # Text on screen or clipboard (read_text, paste_text): run by the host from the words.
    "text": (),
    "routines": (),
    # The user's voice notes (notes).
    "notes": ("note", "notes", "noted"),
    # "play X" in one step (youtube_play, spotify_search): run by the host from the words alone, never offered
    # to the model (it has youtube search and play_result).
    "play": (),
    # Bare "pause"/"play" stay with the media keys (which pause YouTube too); "pause the video" adds youtube.
}
# "ui" first: its click and set_field must survive the cap in "open X, click Y" requests.
GROUP_ORDER = ("page", "ui", "apps", "appcmd", "files", "uninstall", "latest", "input", "browser", "browserpages", "play", "timers", "notes", "toggles", "text", "routines", "windows", "system", "audio", "display", "power",
               "web", "knowledge", "undo", "settings", "memory")

_PATTERNS = {group: re.compile(r"\b(?:" + "|".join(re.escape(word) for word in words) + r")\b", re.IGNORECASE)
             for group, words in GROUP_KEYWORDS.items() if words}  # No words: a host-only group.
# A bare domain ("open bbc.co.uk") also selects the web tools.
_DOMAIN = re.compile(r"\b[a-z0-9-]+(?:\.[a-z0-9-]+)*\.(?:com|org|net|io|gov|edu|co|uk|in|de|dev|app|info|ai|me|tv)\b",
                     re.IGNORECASE)
# A path or a file name ("C:\Windows\win.ini", "budget.xlsx") also selects the file tools (which refuse what
# is out of scope).
_FILE_TEXT = re.compile(r"\b[a-z]:[\\/]|\b[\w-]+\.(?:pdf|docx?|xlsx?|pptx?|txt|csv|md|jpe?g|png|gif|heic|mp4|mov|mp3|"
                        r"wav|zip|7z|rar|ini|log|json|odt|rtf)\b", re.IGNORECASE)

# Requests that ask for no action at all: a leading "don't ...", or a
# hypothetical ("what would happen if ..."). Tools are hidden for these, so the
# model can only talk. Hiding tools can only remove capability, never add it.
# "Never mind ..." and "don't forget to ..." are not negations: they precede a request.
_NEGATED = re.compile(
    r"^\W*(?:(?:hey\s+)?noria\W+)?(?:please\s+)?"
    r"(?:(?:don'?t|do\s+not)(?!\s+forget\b)|never(?!\s+mind\b)|no\s+need\s+to)\b", re.IGNORECASE)
_REDIRECT = re.compile(r"\b(?:instead|but|rather|then)\b", re.IGNORECASE)
# Polite requests ("would you be able to open Chrome?") are requests, not hypotheticals.
_HYPOTHETICAL = re.compile(
    r"\bwhat\s+(?:would|will|could|might)\s+(?:happen|you\s+do)\b|\bwhat\s+happens\s+(?:if|when)\b|"
    r"\bwhat\s+if\b|\bhypothetical(?:ly)?\b|\bif\s+i\s+(?:said|asked|told|were\s+to|wanted)\b|"
    r"\bimagine\b|\bpretend\b",
    re.IGNORECASE)
# Asking Noria only to say words ('say "open Chrome"', "repeat after me: shut down") is speech, not
# a command: the quoted or repeated words never act. "Say, could you open Chrome?" is a request.
_SPEAK_ONLY = re.compile(
    r"^\W*(?:(?:hey\s+)?noria\W+)?(?:please\s+)?(?:(?:can|could)\s+you\s+)?"
    r"(?:say(?!\s*,)|repeat\s+after\s+me|spell|pronounce|translate)\b", re.IGNORECASE)


# Speculation about an effect, not a request. It counts only when the words also name something Noria could do
# (``speculates``). It is treated like "how do I ...": reading tools only, and an offer becomes the host's yes/no.
_LEAD = (r"^\W*(?:(?:(?:hey|hi|ok|okay)\s+)?noria\W+)?(?:(?:so|um+|uh+|hmm+|well|like|but|and|maybe|honestly|"
         r"just\s+curious|i\s+mean)\b\W*)*")
_GAIN = (r"(?:better|worse|less|more|fewer|longer|shorter|faster|slower|deeper|easier|harder|healthier|happier|calmer|"
         r"cooler|cheaper|safer|smoother|stronger|weaker|sounder)")
_LEVEL = (r"(?:lower|higher|less|more|louder|quieter|softer|brighter|dimmer|darker|lighter|reduced|increased|fewer)")
# The second half names a benefit ("better sleep", "sleep better"), never another setting ("more brightness").
_SETTING = r"(?:volume|sound|audio|music|song|track|brightness|screen|display|speed|playback|quality|resolution|video)"
_BENEFIT = (rf"(?:(?:a\s+|the\s+|my\s+)?{_GAIN}\s+(?!{_SETTING}\b)\w+(?:\s+\w+){{0,3}}|"
            rf"(?!{_SETTING}\b)\w+\s+{_GAIN})")
_SUBJECT = r"(?:i|it|that|this|the|my|there|they|we|he|she)"
_SPECULATION = tuple(re.compile(pattern, re.IGNORECASE) for pattern in (
    # "lower volume, better sleep?", "less brightness better battery life"
    rf"{_LEAD}(?:a\s+)?{_LEVEL}\s+(?!the\b|my\b|it\b|this\b|that\b)\w+(?:\s+\w+)?\s*[,;:–—-]*\s+{_BENEFIT}\W*$",
    # "volume lower, sleep better?", "closing Chrome, faster PC?"
    rf"^[^.?!,]+[,;–—]+\s*{_BENEFIT}\s*\?\W*$",
    # "mute equals better focus?", "lower volume means better sleep"
    rf"\b(?:equals?|means?|leads?\s+to)\s+{_BENEFIT}|=\s*{_BENEFIT}",
    # "the lower the volume, the better I sleep"
    rf"{_LEAD}the\s+{_LEVEL}\s+(?:the|my)\b[^.?!]*\bthe\s+{_GAIN}\b",
    # "if the volume were lower, would I sleep better?", "I'd sleep better if ..." (not "would you ... if",
    # "it would be great if you could ...", "I'd like you to ... if ...")
    rf"\bif\b(?!\s+(?:you|possible)\b)[^.?!]*\b(?:would|might)\s+{_SUBJECT}\b",
    rf"\b(?:would|might)\s+{_SUBJECT}\b(?!\s+be\s+(?:possible|ok|okay|alright)\b)[^.?!]*\bif\b(?!\s+(?:you|possible)\b)",
    r"\b(?:i|we|it|that|they)(?:'d|\s+would)\s+(?!like\b|love\b|want\b|appreciate\b|prefer\b|rather\b|be\s+(?:nice|great|"
    r"good|helpful|lovely|happy|glad)\b)[^.?!]*\bif\b(?!\s+(?:you|possible)\b)",
    r"\bif\b[^.?!]*\bwhat\s+(?:happens|would\s+happen)\b",
    # "I wonder if closing Chrome helps" (not "I wonder if you could ..."), "suppose I ...", "say I muted ..."
    rf"{_LEAD}(?:i\s+wonder|i(?:'m|\s+am)\s+wondering|wondering)\s+(?:if|whether|what|how)\b(?!\s+you\b)",
    rf"{_LEAD}(?:suppose|supposing|assume|assuming|let's\s+say|say)\s+(?:that\s+)?(?:i|we|the|my|it)\b",
    # "would lowering the volume help?", "is a dimmer screen better for my eyes?"
    rf"{_LEAD}(?:would|will|does|do|is|are|might)\s+(?:(?:a|the|my|having|it|that|this)\s+)?(?:{_LEVEL}|"
    r"(?!any|some|every|no)\w+ing)\b[^.?!]*\b(?:help|mean|make|improve|save|affect|hurt|damage|better|worse|good|bad|slow|"
    r"speed|cause|stop|reduce|fix|drain)\b",
    r"\bwould\s+(?:that|this|it)\s+(?:help|fix|make|improve|save|stop|affect|hurt|work)\b",
    # An opinion: "should I lower the volume?", "do you think closing Spotify would help?"
    rf"{_LEAD}should\s+i\b|{_LEAD}do\s+you\s+think\b(?!\s+you\b)",
))
# Groups that name no action on this PC: facts, the time, memory.
_NOT_ACTIONS = frozenset({"knowledge", "system", "memory"})


# Words that carry the user's own text ("write more sleep means better focus in notepad"): that text is not judged.
_CARRIES_TEXT = re.compile(r"\b(?:write|type|dictate|search|google|look\s+up|find|play|remember|remind)\b", re.IGNORECASE)


def speculates(text: str) -> bool:
    """A question about an effect ("lower volume, better sleep?", "would closing Chrome help?"), not a request."""
    text = text.replace("’", "'")
    first = re.split(r"[\s,]+", text.strip(), maxsplit=1)[0]
    if not any(found and not _CARRIES_TEXT.search(text[:found.start()] or first)
               for found in (pattern.search(text) for pattern in _SPECULATION)):
        return False
    return bool(set(matched_groups(text)) - _NOT_ACTIONS)


def wants_no_action(text: str) -> bool:
    text = text.replace("’", "'")
    if _HYPOTHETICAL.search(text):
        return True
    return bool(_NEGATED.search(text) or _SPEAK_ONLY.search(text)) and not _REDIRECT.search(text)


# Questions asking how/what/why about doing something want an explanation, not the action:
# "how do I lock my screen?", "what does force quit do?", "do you know how to restart a PC?".
# They see only read-only tools (time, battery, windows, look-up), so they cannot act; an
# offer the model makes in its answer still becomes a host yes/no question. "How about ...",
# "why don't you ..." are suggestions, i.e. requests, and are excluded.
_EXPLAIN = re.compile(
    r"^\W*(?:(?:hey\s+)?noria\W+)?(?:please\s+)?(?:"
    r"how(?!\s+about\b)|what|why(?!\s+(?:don'?t|not|won'?t)\b)|"
    r"(?:do|does)\s+(?:you|anyone)\s+know\s+(?:how|what|why)|"
    r"(?:can|could)\s+you\s+(?:explain|tell\s+me)\s+(?:how|what|why)|"
    r"is\s+there\s+(?:a|any)\s+way\s+to"
    r")\b", re.IGNORECASE)
# Device-state tools that a status question needs beside its group's action tools.
_STATUS_GROUPS = {"audio", "display"}


# A direct command: an imperative verb first, after polite openers ("could you", "please",
# "don't forget to"). "lock the screen" is asked for, whatever the model marked it.
_POLITE_LEAD = re.compile(
    r"^(?:(?:hey|hi|ok|okay)\s+noria\b[,\s]*)?(?:(?:please|kindly|just|now|quickly)\s+|"
    r"(?:could|can|would|will)\s+you\s+(?:please\s+)?(?:be\s+able\s+to\s+)?|don'?t\s+forget\s+to\s+|"
    r"go\s+ahead\s+and\s+|i\s+(?:want|need)\s+you\s+to\s+)*", re.I)
_DIRECT_VERB = re.compile(
    r"(?:open|launch|start|lock|mute|unmute|turn|set|close|quit|exit|minimi[sz]e|maximi[sz]e|restore|bring|switch|"
    r"pause|play|resume|skip|search|undo|raise|lower|dim|brighten|increase|decrease|type|write|put|show|go|"
    r"shut|restart|reboot|sign|log|force|kill|stop|rewind|jump|seek|fast|speed|enable|disable|replay|rewatch|"
    r"click|tap|press|tick|untick|uncheck|scroll|fill|choose|select|run(?!\s+(?:me|us|you)\s+through))\b", re.I)


# How a request starts and ends without changing what it asks: "um could you ... please?" (never "like": "like this video").
_CORE_LEAD = re.compile(r"^\W*(?:(?:um+|uh+|er+|erm|so|well|okay|ok|hey|hi|actually|please|kindly|noria)\b[\s,]*|"
                        r"(?:could|can|would|will)\s+you\s+(?=\w))*", re.I)
_CORE_TAIL = re.compile(r"[\s,]*\b(?:please|for\s+me|thanks|thank\s+you)\W*$", re.I)


def spoken_core(text: str) -> str:
    """The request without fillers and politeness around it: "um can you like this video please?" -> "like this video".
    For the host's own routes, which match whole requests; the tools and the policy still see the user's words."""
    core = _CORE_LEAD.sub("", " ".join(text.replace("’", "'").split()), count=1)
    if _CARRIES_TEXT.match(core):
        return core  # "write thank you": the end is the user's own text.
    while (shorter := _CORE_TAIL.sub("", core)) != core:
        core = shorter
    core = core.rstrip("?!. ") if core else ""
    return core or text


def direct_command(request: str) -> bool:
    text = request.strip().casefold().replace("’", "'")
    return bool(_DIRECT_VERB.match(text[_POLITE_LEAD.match(text).end():]))


_CLAUSE_BREAK = re.compile(r"\s*(?:[,;?]|\band\b|\bthen\b)\s*", re.IGNORECASE)


def wants_explanation(text: str) -> bool:
    """A how/what/why question or speculation, unless a later clause is a command ("what's playing? and pause
    it")."""
    text = text.replace("’", "'")
    if not _EXPLAIN.search(text) and not speculates(text):
        return False
    return not any(direct_command(part) for part in _CLAUSE_BREAK.split(text)[1:] if part.strip())


_QUESTION_START = re.compile(r"^\W*(?:(?:hey\s+)?noria\W+)?(?:what|how|is|are|was|does|do|which|why|when|where)\b",
                             re.IGNORECASE)


def asks_question(text: str) -> bool:
    text = text.replace("’", "'").strip()
    return text.endswith("?") or bool(_QUESTION_START.search(text))


# Words that name a window control or an app, not a file: "click File", "the File menu", "File Explorer",
# "click Delete", "press copy". They never select the file tools.
_NOT_FILES = re.compile(r"\b(?:click|tap|press|choose)\s+(?:on\s+)?(?:the\s+)?(?:file|delete|copy|move|rename)\b|"
                        r"\bfile\s+(?:menu|tab|explorer)\b", re.IGNORECASE)
# A request to press a window control: the file tools stay hidden ("click Delete in File Explorer").
_UI_PRESS = re.compile(r"\b(?:click|tap|press)\b", re.IGNORECASE)


# Setting words often mistyped or misheard by a letter ("brigher", "brighness", "volme"). Without this they match no
# group, and the fallback tools then offer the volume for a screen request. Only words with no close everyday
# neighbour are here ("dimmer"/"dinner" and the power words are not).
_SPELLED = ("volume", "brightness", "brighter", "brighten", "quieter", "unmute", "battery", "minimise", "minimize",
            "maximise", "maximize", "previous", "playback", "bluetooth")


def correct_spelling(text: str) -> str:
    """The text with a mistyped setting word spelled out, for choosing tools only (never for what is typed)."""
    def fix(match):
        word = match.group().casefold()
        if word in _SPELLED:
            return match.group()
        return next((known for known in _SPELLED if word[0] == known[0] and one_edit(word, known)), match.group())
    return re.sub(r"\b[A-Za-z]{5,}\b", fix, text)


# "turn the screen down", "make the display lighter": the brightness, though no brightness word is said.
_SCREEN_LEVEL = re.compile(
    r"\b(?:turn|make|bring|put|set|get)\b[^.?!]*\b(?:screen|display|monitor)\b[^.?!]*\b(?:up|down|lighter|lower|higher)\b|"
    r"\bturn\s+(?:up|down)\s+(?:the\s+|my\s+)?(?:screen|display|monitor)\b", re.IGNORECASE)


def matched_groups(text: str) -> tuple[str, ...]:
    text = correct_spelling(text.replace("’", "'"))
    files_text = _NOT_FILES.sub(" ", text)
    return tuple(group for group in GROUP_ORDER
                 if (group in _PATTERNS and _PATTERNS[group].search(files_text if group in {"files", "uninstall"} else text)
                     and not (group in {"files", "uninstall"} and _UI_PRESS.search(text)))
                 or (group == "web" and _DOMAIN.search(text))
                 or (group == "display" and _SCREEN_LEVEL.search(text))
                 or (group == "files" and _FILE_TEXT.search(files_text) and not _UI_PRESS.search(text)))


def selected_groups(text: str, previous: tuple[str, ...] = ()) -> tuple[str, ...]:
    """The request's keyword groups; a follow-up with none ("check again", "yes", "do it
    again") inherits the previous request's groups."""
    return matched_groups(text) or tuple(previous)


# Reading tools that still do something visible: never offered for a question or after a bare yes.
OPENING_TOOLS = frozenset({"open_file", "open_folder"})


def _read_only(registry, name: str) -> bool:
    tool = registry.get(name)
    return tool is not None and not callable(tool.tier) and tool.tier == 0


def _has_reading(registry, name: str) -> bool:
    tool = registry.get(name)
    return tool is not None and callable(tool.tier) and tool.group == "browser"


# Replaying the video: "replay (the video)", "restart the video", "start (it) over", "rewatch it",
# "play it again (from the beginning)", "play the video from the start".
_VIDEO_WORDS = re.compile(r"\b(?:video|you\s?tube|clip)\b", re.I)
_REPLAY = re.compile(
    r"\b(?:replay|rewatch)\b|\bstart\s+(?:it\s+|this\s+|that\s+|the\s+video\s+)?(?:over|again)\b|"
    r"\bplay\s+(?:it|this|that|the\s+video|this\s+video)\s+(?:again|(?:over\s+)?from\s+the\s+(?:beginning|start|top))\b|"
    r"\brestart\s+(?:it|this|that|the\s+video|this\s+video|the\s+youtube\s+video)\b|"
    r"\b(?:play|watch)\b[^.?!]*\bfrom\s+the\s+(?:very\s+)?(?:beginning|start|top)\b", re.I)
# "restart the computer" and the like are never a video replay.
_NOT_VIDEO = re.compile(r"\b(?:computer|pc|laptop|windows|system|machine|device|router|app|program|song|track|"
                        r"music|podcast|spotify|playlist)\b", re.I)


def replay_request(request: str, *, video_active: bool) -> bool:
    """The user's words ask to replay the video: they name the video, or a YouTube tab is
    connected (``video_active``) and nothing else is named ("replay", "start it over")."""
    text = request.replace("’", "'")
    if not _REPLAY.search(text) or _NOT_VIDEO.search(text):
        return False
    return bool(_VIDEO_WORDS.search(text)) or video_active


def replay_groups(text: str, groups: tuple[str, ...], *, video_active: bool) -> tuple[str, ...]:
    """A video replay is the youtube tool's alone: never the power tools ("restart the video") nor
    the media keys (live: "yes replay" pressed play on no media session while YouTube played)."""
    if not replay_request(text, video_active=video_active):
        return groups
    return ("browser", *(group for group in groups if group not in {"browser", "power", "audio", "apps"}))


# A lasting preference or fact the user states ("always open YouTube in Brave", "from now on ...",
# "remember that ...", "my projects are in D:\Projects"). Such a statement is saved, not acted on:
# only the memory tools are shown, so "always open YouTube in Brave" cannot open YouTube now.
_LASTING = re.compile(
    r"^\W*(?:(?:hey\s+)?noria\W+)?(?:please\s+)?(?:always|from\s+now\s+on|by\s+default|in\s+(?:the\s+)?future|"
    r"going\s+forward|remember\s+(?:that|this|:)|keep\s+in\s+mind|note\s+that|for\s+future\s+reference)\b|"
    r"\bfrom\s+now\s+on\b", re.IGNORECASE)
_FACT = re.compile(r"^\W*(?:remember\s+)?(?:my|our)\s+[\w' ]{2,40}?\s+(?:is|are|was|lives?|sits?)\b|"
                   r"^\W*(?:remember\s+)?i\s+(?:live|work|study)\s+(?:in|at|for)\b|^\W*(?:remember\s+)?call\s+me\b",
                   re.IGNORECASE)


def wants_memory(text: str) -> bool:
    """A statement to remember, not an action or a question. A plain "my X is Y" counts only when
    no other tool group matches ("my screen is too bright" stays a brightness request)."""
    text = text.replace("’", "'").strip()
    if asks_question(text) or wants_no_action(text):
        return False
    if _LASTING.search(text):
        return True
    return bool(_FACT.search(text)) and not (set(matched_groups(text)) - {"memory", "system", "knowledge"})


# Words naming one file tool's action, so that tool comes first among the file tools.
FILE_HINTS = {
    "edit_line": re.compile(r"\bend\s+of\s+line\s+\d+\b|\bline\s+\d+\b", re.I),
    "delete_file": re.compile(r"\b(?:delete|remove|trash|bin|get\s+rid\s+of|erase)\b", re.I),
    "rename_file": re.compile(r"\brename\b|\bchange\s+(?:the\s+)?name\b|\bcall\s+it\b", re.I),
    "move_file": re.compile(r"\bmove\b|\bput\b[^.?!]*\b(?:in|into)\s+(?:the\s+|my\s+)?\w+\s+folder\b", re.I),
    "copy_file": re.compile(r"\bcopy\b|\bduplicate\b|\bback\s*up\b", re.I),
    "create_folder": re.compile(r"\b(?:create|make|new|add)\b[^.?!]*\bfolder\b", re.I),
    "create_file": re.compile(r"\b(?:create|make|new|add)\b[^.?!]*\b(?:file|txt|document)\b", re.I),
    "open_folder": re.compile(r"\b(?:open|show|take\s+me\s+to)\b[^.?!]*\bfolder\b|\bshow\s+(?:me\s+)?where\b|"
                              r"\breveal\b|\bin\s+(?:file\s+)?explorer\b", re.I),
    "open_file": re.compile(r"\bopen\b|\bplay\b|\bview\b|\bshow\s+me\s+(?:the|my)\b", re.I),
    "list_folder": re.compile(r"\bwhat(?:'s|\s+is|\s+do\s+i\s+have)\s+(?:in|on)\b|\blist\b|\bcontents?\b", re.I),
    "find_files": re.compile(r"\bfind\b|\bwhere\b|\bsearch\b|\blook\s+for\b|\bdo\s+i\s+have\b|\bwhich\b|\bany\b", re.I),
}

# Words naming one UI tool's action, so that tool survives the cap.
TOOL_HINTS = {
    "scroll": re.compile(r"\bscroll|\bpage\s+(?:up|down)\b", re.I),
    "press_shortcut": re.compile(r"\bpress\b|\bshortcut|\bctrl\b|\bcontrol\s*\+|\balt\s*\+|\bescape\b", re.I),
    "set_field": re.compile(r"\bfield\b|\bbox\b|\bfill\s+in\b", re.I),
    "click": re.compile(r"\bclick|\btap\b|\btick\b|\buntick\b|\buncheck\b|\bselect\b|\bchoose\b|\btoggle\b", re.I),
}


def select_tools(text: str, registry, *, negation_guard: bool = True, question_guard: bool = True,
                 previous: tuple[str, ...] = (), video_active: bool = False) -> tuple[str, ...]:
    """The core tools plus every selected group's tools, capped at eight. ``video_active``: a
    YouTube tab is connected, so "replay" or "start it over" means the video."""
    if negation_guard and wants_no_action(text):
        return ()
    if registry.in_group("memory") and wants_memory(text):
        return tuple(n for n in registry.in_group("memory") if n != "recall") + ("recall",)
    names = [name for name in CORE_TOOLS if registry.get(name) is not None]
    groups = replay_groups(text, selected_groups(text, previous), video_active=video_active)
    if "memory" in groups and re.search(r"\bdon'?t\s+forget\s+to\b", text.replace("’", "'"), re.I):
        groups = tuple(group for group in groups if group != "memory")  # A reminder phrasing, not memory.
    if "memory" in groups:
        # Remembering, forgetting or recalling: those tools first, so the cap never drops them.
        names += [name for name in registry.in_group("memory")]
    for group in groups:
        for name in registry.in_group(group):
            if name not in names:
                names.append(name)
    if set(groups) & _STATUS_GROUPS and registry.get("device_status") is not None and asks_question(text):
        # Only a status question ("what's the volume?") needs the reading; for a command
        # ("it's too loud") the model then just reports the state instead of acting.
        names.append("device_status")
    if not groups:
        # No keyword matched (misheard words, unusual phrasing): offer the likely actions
        # rather than only the core three. Visibility still grants no permission.
        names += [name for name in FALLBACK_TOOLS if registry.get(name) is not None and name not in names]
    if question_guard and wants_explanation(text):
        # Read-only tools, and tools with a read-only action (youtube's now_playing): the loop
        # makes any other call of theirs "unsure", so the host asks first.
        names = [name for name in names if name not in OPENING_TOOLS
                 and (_read_only(registry, name) or _has_reading(registry, name))]
    names = list(dict.fromkeys(names))
    if "page" in groups:
        # A web page: its own read, click, fill and scroll (with the web policy), not the window ones; and page
        # contents never go to Wikipedia.
        names = [name for name in names if name not in {"click", "set_field", "scroll", "read_window", "look_up"}]
    if "files" in groups:
        # A file request is never a Wikipedia question: file and folder names stay on this PC.
        names = [name for name in names if name != "look_up"]
        first = [name for name, words in FILE_HINTS.items() if name in names and words.search(text)]
        if "find_files" in names and "find_files" not in first:
            first.append("find_files")
        core = [name for name in names if name in CORE_TOOLS]
        names = core + first + [name for name in names if name not in core and name not in first]
        acting = [name for name in first if name not in {"find_files", "list_folder"}]
        if acting and not FILE_HINTS["find_files"].search(text) and not FILE_HINTS["list_folder"].search(text):
            # "open/move/delete the budget file": the action tool finds the file itself (benchmark: the
            # model searched first, then only reported where the file was).
            names = [name for name in names if name not in {"find_files", "list_folder"}]
        elif first[:1] and first[0] in {"find_files", "list_folder"} and (
                FILE_HINTS["find_files"].search(text) or FILE_HINTS["list_folder"].search(text)):
            # "find my tax return", "what's in Downloads": only reading tools, so nothing is opened or
            # changed on the way (benchmark: the model also opened the file it found).
            names = [name for name in names if registry.get(name) is None or registry.get(name).group != "files"
                     or name in {"find_files", "list_folder"}]
    hinted = [name for name, words in TOOL_HINTS.items() if name in names and words.search(text)]
    if hinted:
        # The UI tool the request's own words name ("scroll down ...") comes before the others,
        # so the cap never drops it.
        core = [name for name in names if name in CORE_TOOLS]
        names = core + hinted + [name for name in names if name not in core and name not in hinted]
    # The cap keeps read-only status tools: they never act, and status answers need them.
    keep = [n for n in names if _read_only(registry, n)][:2]
    rest = [n for n in names if n not in keep]
    return tuple(n for n in names if n in keep or n in rest[:MAX_VISIBLE_TOOLS - len(keep)])
