"""Voice notes: "take a note: buy milk", "read my notes", "what did I note about the project", "open my notes".

Notes are lines in notes.txt in Noria's data folder (%LOCALAPPDATA%\\Noria), each with the time it was taken.
They never leave the PC. Noria only adds lines and reads them; changing or removing notes is done by opening the
file ("open my notes"), so no note is ever lost to a misheard command.
"""

from datetime import datetime
import re

from noria.agent.context import ToolContext
from noria.agent.policy import deny
from noria.agent.registry import READ, REQUEST_PARAMETER, SAFE, Tool, ToolOutcome

NOTES_FILE = "notes.txt"
MAX_NOTE = 500
SHOWN = 5
_STOP = frozenset({"the", "a", "an", "my", "about", "of", "to", "for", "on", "in", "and", "or", "is", "it", "that"})


def notes_path(context: ToolContext):
    return context.data_path(NOTES_FILE)


def read_notes(context: ToolContext) -> list[tuple[str, str]]:
    """(when, text) of every note, oldest first."""
    path = notes_path(context)
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (FileNotFoundError, OSError, UnicodeDecodeError):
        return []
    notes = []
    for line in lines:
        when, _, text = line.partition("\t")
        if text.strip():
            notes.append((when.strip(), text.strip()))
        elif when.strip():
            notes.append(("", when.strip()))
    return notes


def _now(context: ToolContext) -> datetime:
    clock = getattr(context, "now_fn", None)
    return clock() if callable(clock) else datetime.now()


def _when(stamp: str, today: datetime) -> str:
    try:
        moment = datetime.strptime(stamp, "%Y-%m-%d %H:%M")
    except ValueError:
        return ""
    if moment.date() == today.date():
        return "today"
    if (today.date() - moment.date()).days == 1:
        return "yesterday"
    return moment.strftime("%d %B").lstrip("0")


def _listed(notes, today) -> str:
    parts = []
    for stamp, text in notes:
        when = _when(stamp, today)
        parts.append(f"{text}" + (f" ({when})" if when else ""))
    return "; ".join(parts)


def _check(args: dict, context: ToolContext):
    if args.get("action") == "add":
        text = " ".join(str(args.get("text", "")).split())
        if not text:
            return deny("What should the note say?")
        if len(text) > MAX_NOTE:
            return deny(f"A note can be up to {MAX_NOTE} characters.")
    if args.get("action") == "search" and not str(args.get("query", "")).strip():
        return deny("What should I look for in your notes?")
    return None


def _run(args: dict, context: ToolContext) -> ToolOutcome:
    action, today = args.get("action"), _now(context)
    if action == "add":
        text = " ".join(str(args["text"]).split()).strip()
        text = text[:1].upper() + text[1:]
        path = notes_path(context)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as file:
                file.write(f"{today.strftime('%Y-%m-%d %H:%M')}\t{text}\n")
        except OSError:
            return ToolOutcome("failed", "The note could not be saved.")
        return ToolOutcome("ok", f"Noted: {text}", done="noted it")
    notes = read_notes(context)
    if action == "open":
        path = notes_path(context)
        if not notes:
            return ToolOutcome("empty", "You have no notes yet. Say 'take a note' and what it should say.")
        try:
            context.desktop.open_notes_file(str(path))
        except (OSError, NotImplementedError):
            return ToolOutcome("failed", "The notes file could not be opened.")
        return ToolOutcome("ok", "Opened your notes.", done="opened your notes")
    if not notes:
        return ToolOutcome("empty", "You have no notes yet.")
    if action == "search":
        words = set(re.findall(r"[a-z0-9']+", str(args["query"]).casefold())) - _STOP
        found = [n for n in notes if words and words & set(re.findall(r"[a-z0-9']+", n[1].casefold()))]
        if not found:
            return ToolOutcome("empty", f"No note mentions {args['query']}.")
        found = found[-SHOWN:]
        return ToolOutcome("ok", f"{len(found)} note{'s' if len(found) != 1 else ''} about {args['query']}: "
                                 f"{_listed(reversed(found), today)}.")
    count = max(1, min(20, int(args.get("count") or SHOWN)))
    shown = notes[-count:]
    head = (f"Your last {len(shown)} notes" if len(notes) > len(shown) else
            f"You have {len(notes)} note{'s' if len(notes) != 1 else ''}") + ", newest first"
    return ToolOutcome("ok", f"{head}: {_listed(reversed(shown), today)}.")


notes = Tool(
    name="notes", group="notes", tier=lambda args, _c: SAFE if args.get("action") in ("add", "open") else READ,
    description="The user's voice notes on this PC: add (text), read (the newest, count), search (query), open (the file).",
    parameters={"type": "object", "properties": {
        "action": {"type": "string", "enum": ["add", "read", "search", "open"]},
        "text": {"type": "string", "maxLength": MAX_NOTE},
        "query": {"type": "string", "maxLength": 100},
        "count": {"type": "integer", "minimum": 1, "maximum": 20},
        "request": REQUEST_PARAMETER},
        "required": ["action", "request"]},
    run=_run, check=_check, describe=lambda args: f"{args.get('action')} notes")


# -- routes ------------------------------------------------------------------------------------------------------
_LEAD = r"^\W*(?:(?:hey\s+)?noria\W+)?(?:please\s+)?(?:(?:can|could|would)\s+you\s+(?:please\s+)?)?"
_ADD = (
    re.compile(_LEAD + r"(?:take|make|write|jot|add|create)\s+(?:down\s+)?(?:a\s+|another\s+)?(?:quick\s+)?note"
                       r"(?:\s+(?:that|saying|to\s+self))?\s*[:,\-]?\s+(?P<t>.+)$", re.I),
    re.compile(_LEAD + r"note\s+(?:down\s+)?(?:that\s+)?[:,]?\s*(?P<t>.+)$", re.I),
    re.compile(_LEAD + r"jot\s+down\s+(?P<t>.+)$", re.I),
    re.compile(_LEAD + r"add\s+(?P<t>.+?)\s+to\s+(?:my|the)\s+notes?\W*$", re.I),
)
_READ = re.compile(_LEAD + r"(?:read|show|list|tell|give)\s+(?:me\s+)?(?:back\s+)?(?:all\s+)?(?:my|the)\s+"
                   r"(?:(?:last|latest|recent|newest)\s+(?P<n>\d+\s+)?)?notes?\W*$|"
                   r"^\W*what(?:'s|\s+is|\s+are)\s+(?:in\s+)?(?:my|the)\s+(?:(?:last|latest)\s+)?notes?\W*$|"
                   r"^\W*what\s+(?:notes\s+do\s+i\s+have|have\s+i\s+noted)\W*$", re.I)
_SEARCH = re.compile(r"^\W*(?:(?:hey\s+)?noria\W+)?(?:what\s+did\s+i\s+(?:note|write\s+down|jot\s+down|save)\s+"
                     r"(?:about|on|regarding)\s+|(?:do\s+i\s+have\s+(?:a\s+|any\s+)?notes?|find\s+(?:my\s+|the\s+)?notes?|"
                     r"search\s+(?:my\s+|the\s+)?notes?(?:\s+for)?)\s+(?:about|on|for|mentioning)?\s*)(?P<q>.+?)\W*$", re.I)
_OPEN = re.compile(_LEAD + r"(?:open|show)\s+(?:my|the)\s+notes?\s+(?:file|in\s+notepad)\W*$|" + _LEAD +
                   r"open\s+my\s+notes\W*$", re.I)


def notes_route(text: str) -> dict | None:
    text = " ".join(text.replace("’", "'").split())
    if _OPEN.match(text):
        return {"action": "open"}
    match = _SEARCH.match(text)
    if match:
        return {"action": "search", "query": match.group("q").strip(" .?!")}
    match = _READ.match(text)
    if match:
        count = (match.groupdict().get("n") or "").strip()
        return {"action": "read", **({"count": int(count)} if count else {})}
    for pattern in _ADD:
        match = pattern.match(text)
        if match:
            note = match.group("t").strip(" \"'")
            if pattern is _ADD[1] and re.match(r"(?:of|on|in|the|this|that\s+i)\b", note, re.I):
                continue  # "note of the day", "note on this page": not a dictated note.
            if note and not re.fullmatch(r"(?:this|that|it|something)\W*", note, re.I):
                return {"action": "add", "text": note.rstrip(".")}
    return None
