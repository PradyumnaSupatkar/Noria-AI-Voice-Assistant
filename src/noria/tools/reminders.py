"""Timers, alarms and reminders, spoken when due: "set a 5 minute timer", "wake me up at 7 am", "remind me in 20
minutes to check the oven", "what timers do I have", "cancel the timer".

They live in this Noria session (a restart forgets them, and the reply to a long one says so). Times are parsed
by code, never by the model. The front ends poll AgentEngine.countdown_announcement(), which also returns what
is due here.
"""

from dataclasses import dataclass
from datetime import datetime, timedelta
import re
import threading

from noria.agent.context import ToolContext
from noria.agent.policy import deny
from noria.agent.registry import READ, REQUEST_PARAMETER, SAFE, Tool, ToolOutcome

MAX_SECONDS = 7 * 24 * 3600
MAX_ITEMS = 50
_SMALL = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
          "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "fifteen": 15, "twenty": 20, "thirty": 30,
          "forty": 40, "forty-five": 45, "fifty": 50, "sixty": 60, "ninety": 90, "a couple of": 2, "a few": 3,
          "couple of": 2}
_UNIT = {"s": 1, "sec": 1, "secs": 1, "second": 1, "seconds": 1, "m": 60, "min": 60, "mins": 60, "minute": 60,
         "minutes": 60, "h": 3600, "hr": 3600, "hrs": 3600, "hour": 3600, "hours": 3600, "day": 86400, "days": 86400}
_NUMBER = r"(?:\d+(?:\.\d+)?|a\s+couple\s+of|couple\s+of|a\s+few|forty-five|" + "|".join(
    sorted((w for w in _SMALL if " " not in w and "-" not in w), key=len, reverse=True)) + r")"
_PART = re.compile(r"(?P<n>" + _NUMBER + r")\s*(?:and\s+a\s+half\s+)?(?P<u>" + "|".join(
    sorted(_UNIT, key=len, reverse=True)) + r")\b(?P<half>\s+and\s+a\s+half)?", re.I)
DURATION = (r"(?:(?:half\s+an?\s+hour)|(?:" + _NUMBER + r")\s*(?:and\s+a\s+half\s+)?(?:" + "|".join(
    sorted(_UNIT, key=len, reverse=True)) + r")\b(?:\s+and\s+a\s+half)?(?:\s*(?:,|and)?\s*(?:" + _NUMBER +
    r")\s*(?:" + "|".join(sorted(_UNIT, key=len, reverse=True)) + r")\b)*)")
CLOCK = r"(?:noon|midday|midnight|\d{1,2}(?::\d{2})?\s*(?:a\.?m\.?|p\.?m\.?)?(?:\s+(?:today|tonight|tomorrow))?)"


def parse_duration(text: str) -> float | None:
    """Seconds in "5 minutes", "1 hour and 30 minutes", "an hour and a half", "half an hour"; None otherwise."""
    words = " ".join(str(text or "").casefold().split())
    if re.fullmatch(r"half\s+an?\s+hour", words):
        return 1800.0
    total, end = 0.0, 0
    for match in _PART.finditer(words):
        if words[end:match.start()].strip(" ,") not in {"", "and"}:
            return None
        raw = match.group("n")
        number = float(raw) if raw[0].isdigit() else float(_SMALL[" ".join(raw.split())])
        if "and a half" in match.group(0):
            number += .5
        total += number * _UNIT[match.group("u")]
        end = match.end()
    if not total or words[end:].strip(" ,"):
        return None
    return total


def parse_clock(text: str, now: datetime) -> datetime | None:
    """The next time "7 am", "6:30 pm", "18:30", "noon", "7 tomorrow" happens after ``now``."""
    words = " ".join(str(text or "").casefold().replace(".", "").split())
    day = 1 if words.endswith("tomorrow") else 0
    words = re.sub(r"\s+(?:today|tonight|tomorrow)$", "", words)
    if words in {"noon", "midday"}:
        hours, minutes, half = 12, 0, None
    elif words == "midnight":
        hours, minutes, half = 0, 0, None
    else:
        match = re.fullmatch(r"(\d{1,2})(?::(\d{2}))?\s*(am|pm)?", words)
        if not match:
            return None
        hours, minutes, half = int(match.group(1)), int(match.group(2) or 0), match.group(3)
        if minutes > 59 or hours > 23 or (half and not 1 <= hours <= 12):
            return None
        if half == "pm" and hours != 12:
            hours += 12
        elif half == "am" and hours == 12:
            hours = 0
    base = now.replace(second=0, microsecond=0) + timedelta(days=day)
    options = [base.replace(hour=hours, minute=minutes)]
    if half is None and 1 <= hours <= 11:  # "at 6": whichever 6 comes next.
        options.append(base.replace(hour=hours + 12, minute=minutes))
    upcoming = sorted(t for t in options if t > now) or [options[0] + timedelta(days=1)]
    return upcoming[0]


def spoken_duration(seconds: float) -> str:
    seconds = int(round(seconds))
    parts = []
    for size, name in ((86400, "day"), (3600, "hour"), (60, "minute"), (1, "second")):
        if seconds >= size:
            count, seconds = divmod(seconds, size)
            parts.append(f"{count} {name}{'s' if count != 1 else ''}")
    return " and ".join(parts[:2]) or "0 seconds"


def timer_length(seconds: float) -> str:
    """"5 minute" as in "a 5 minute timer"."""
    return re.sub(r"(\d+ (?:day|hour|minute|second))s\b", r"\1", spoken_duration(seconds))


def spoken_time(moment: datetime) -> str:
    return moment.strftime("%I:%M %p").lstrip("0")


@dataclass(slots=True)
class Item:
    kind: str           # timer | alarm | reminder
    due: float          # desktop.monotonic() seconds
    at: datetime        # wall-clock time it is due
    text: str = ""      # what to remind about
    length: float = 0.0  # a timer's length, for "your 5 minute timer"


class Reminders:
    """This session's timers, alarms and reminders (thread-safe: the text chat polls from its own thread)."""

    def __init__(self):
        self.items: list[Item] = []
        self._lock = threading.Lock()

    def add(self, item: Item) -> None:
        with self._lock:
            self.items.append(item)
            self.items.sort(key=lambda i: i.due)

    def upcoming(self) -> list[Item]:
        with self._lock:
            return list(self.items)

    def remove(self, items) -> None:
        with self._lock:
            self.items = [i for i in self.items if i not in items]

    def due(self, now: float) -> list[Item]:
        with self._lock:
            fired = [i for i in self.items if i.due <= now]
            self.items = [i for i in self.items if i.due > now]
        return fired


def announcement(item: Item) -> str:
    if item.kind == "timer":
        return f"Your {timer_length(item.length)} timer is done."
    if item.kind == "alarm":
        return f"It's {spoken_time(item.at)}. Your alarm is going off." + (f" {item.text}." if item.text else "")
    return f"Reminder: {item.text}."


def store(context: ToolContext) -> Reminders:
    if context.reminders is None:
        context.reminders = Reminders()
    return context.reminders


def _now(context: ToolContext) -> datetime:
    clock = getattr(context, "now_fn", None)
    return clock() if callable(clock) else datetime.now().astimezone()


def _describe(item: Item, now: float) -> str:
    left = spoken_duration(max(0.0, item.due - now))
    if item.kind == "timer":
        return f"a {timer_length(item.length)} timer with {left} left"
    if item.kind == "alarm":
        return f"an alarm at {spoken_time(item.at)}"
    return f"a reminder to {item.text} at {spoken_time(item.at)}"


def _check(args: dict, context: ToolContext):
    action = args.get("action")
    if action == "set":
        seconds, at = args.get("seconds"), args.get("at")
        if seconds is None and not at:
            return deny("Say when: in how long, or at what time.")
        if at and parse_clock(str(at), _now(context)) is None:
            return deny("I couldn't understand that time. Say it like 7 am or 18:30.")
        if seconds is not None and not 1 <= float(seconds) <= MAX_SECONDS:
            return deny("Timers and reminders can be from 1 second to 7 days.")
        if args.get("kind") == "reminder" and not str(args.get("text", "")).strip():
            return deny("What should I remind you about?")
        if len(store(context).upcoming()) >= MAX_ITEMS:
            return deny(f"There are already {MAX_ITEMS} timers and reminders.")
    return None


def _run(args: dict, context: ToolContext) -> ToolOutcome:
    items, now, wall = store(context), context.desktop.monotonic(), _now(context)
    action = args.get("action")
    if action == "list":
        upcoming = items.upcoming()
        if not upcoming:
            return ToolOutcome("empty", "You have no timers, alarms or reminders.")
        listed = "; ".join(_describe(i, now) for i in upcoming[:6])
        return ToolOutcome("ok", f"You have {listed}.", data={"count": len(upcoming)})
    if action == "cancel":
        kind, about = args.get("kind"), " ".join(str(args.get("text", "")).casefold().split())
        chosen = [i for i in items.upcoming() if (not kind or kind == "all" or i.kind == kind)
                  and (not about or about in i.text.casefold() or about in spoken_time(i.at).casefold())]
        if not chosen:
            return ToolOutcome("empty", "There is nothing to cancel." if kind in (None, "all") else
                               f"There is no {kind} to cancel.")
        if not args.get("all") and len(chosen) > 1 and kind != "all":
            chosen = chosen[:1]  # "cancel the timer": the next one.
        items.remove(chosen)
        what = _describe(chosen[0], now) if len(chosen) == 1 else f"{len(chosen)} timers and reminders"
        return ToolOutcome("ok", f"Cancelled {what}.", done=f"cancelled {what}")
    kind, text = args.get("kind") or "timer", " ".join(str(args.get("text", "")).split()).rstrip(".")[:200]
    if args.get("at"):
        at = parse_clock(str(args["at"]), wall)
        seconds = (at - wall).total_seconds()
        kind = "alarm" if kind == "timer" else kind
    else:
        seconds = float(args["seconds"])
        at = wall + timedelta(seconds=seconds)
    item = Item(kind, now + seconds, at, text, seconds if kind == "timer" else 0.0)
    items.add(item)
    if kind == "timer":
        done = f"started a {timer_length(seconds)} timer"
    elif kind == "alarm":
        done = f"set an alarm for {spoken_time(at)}"
    else:
        done = f"I'll remind you to {text} " + (f"at {spoken_time(at)}" if args.get("at") else
                                                f"in {spoken_duration(seconds)}")
    note = " (Noria has to stay running for it.)" if seconds > 6 * 3600 else ""
    return ToolOutcome("ok", done[:1].upper() + done[1:] + "." + note, done=done)


reminder = Tool(
    name="reminder", group="timers", tier=lambda args, _c: READ if args.get("action") == "list" else SAFE,
    description=("Timers, alarms and reminders, spoken when due. set: seconds (from now) or at (a clock time such as "
                 "7:30 am), kind timer/alarm/reminder, text (what to remind about). list. cancel: kind, text."),
    parameters={"type": "object", "properties": {
        "action": {"type": "string", "enum": ["set", "list", "cancel"]},
        "kind": {"type": "string", "enum": ["timer", "alarm", "reminder", "all"]},
        "seconds": {"type": "number", "minimum": 1, "maximum": MAX_SECONDS},
        "at": {"type": "string", "maxLength": 30, "description": "a clock time, e.g. 7 am, 18:30"},
        "text": {"type": "string", "maxLength": 200},
        "request": REQUEST_PARAMETER},
        "required": ["action", "request"]},
    run=_run, check=_check, describe=lambda args: f"{args.get('action')} a {args.get('kind') or 'timer'}")


# -- routes the words fully describe -----------------------------------------------------------------------------
_LEAD = r"^\W*(?:(?:hey\s+)?noria\W+)?(?:please\s+)?(?:(?:can|could|would)\s+you\s+(?:please\s+)?)?"
_END = r"(?:\s+(?:please|for\s+me|now))*\W*$"
_TIMER = (
    re.compile(_LEAD + r"(?:set|start|create|make|put\s+on)\s+(?:a\s+|an\s+|the\s+)?(?P<d>" + DURATION + r")\s+timer" + _END, re.I),
    re.compile(_LEAD + r"(?:set|start|create|make)\s+(?:a\s+|an\s+|the\s+)?timer\s+(?:for\s+)?(?P<d>" + DURATION + r")" + _END, re.I),
    re.compile(_LEAD + r"timer\s+(?:for\s+)?(?P<d>" + DURATION + r")" + _END, re.I),
    re.compile(_LEAD + r"(?P<d>" + DURATION + r")\s+timer" + _END, re.I),
)
_ALARM = re.compile(_LEAD + r"(?:set\s+(?:an?\s+|my\s+)?alarm|wake\s+me(?:\s+up)?)\s+(?:for|at|in)\s+(?P<t>.+?)" + _END, re.I)
_REMIND = (
    re.compile(_LEAD + r"remind\s+me\s+in\s+(?P<d>" + DURATION + r")\s+(?:to|that|about)\s+(?P<w>.+?)" + _END, re.I),
    re.compile(_LEAD + r"remind\s+me\s+at\s+(?P<t>" + CLOCK + r")\s+(?:to|that|about)\s+(?P<w>.+?)" + _END, re.I),
    re.compile(_LEAD + r"remind\s+me\s+(?:to|that|about)\s+(?P<w>.+?)\s+in\s+(?P<d>" + DURATION + r")" + _END, re.I),
    re.compile(_LEAD + r"remind\s+me\s+(?:to|that|about)\s+(?P<w>.+?)\s+at\s+(?P<t>" + CLOCK + r")" + _END, re.I),
)
_LIST = re.compile(r"\b(?:what|which|any|list|show)\b[^.?!]*\b(?:timers?|alarms?|reminders?)\b|"
                   r"\bhow\s+(?:long|much\s+time)\s+(?:is\s+)?(?:left|remaining)\b[^.?!]*\btimer\b|"
                   r"\bhow\s+long\s+(?:is\s+)?left\s+on\s+(?:the|my)\s+timer\b", re.I)
_CANCEL = re.compile(_LEAD + r"(?:cancel|stop|delete|remove|clear|turn\s+off)\s+(?P<all>all\s+(?:of\s+)?(?:my\s+|the\s+)?)?"
                     r"(?:the\s+|my\s+)?(?:(?P<which>[\w:. ]{1,20}?)\s+)?(?P<kind>timers?|alarms?|reminders?)"
                     r"(?:\s+(?:about|for|to)\s+(?P<about>.+?))?" + _END, re.I)


def _with(match, name):
    try:
        return match.group(name)
    except IndexError:
        return None


def reminder_route(text: str, now: datetime) -> dict | None:
    """reminder arguments when the words fully describe a timer, alarm, reminder, list or cancel; else None."""
    text = " ".join(text.replace("’", "'").split())
    for pattern in _TIMER:
        match = pattern.match(text)
        if match and parse_duration(match.group("d")):
            return {"action": "set", "kind": "timer", "seconds": parse_duration(match.group("d"))}
    match = _ALARM.match(text)
    if match:
        when = match.group("t")
        if re.match(r"^in\s", "in " + when) and parse_duration(when):
            return {"action": "set", "kind": "alarm", "seconds": parse_duration(when)}
        if parse_clock(when, now) is not None:
            return {"action": "set", "kind": "alarm", "at": when}
    for pattern in _REMIND:
        match = pattern.match(text)
        if not match:
            continue
        what = re.sub(r"^(?:to\s+)", "", match.group("w")).strip(" .")
        duration = _with(match, "d")
        if duration and parse_duration(duration):
            return {"action": "set", "kind": "reminder", "seconds": parse_duration(duration), "text": what}
        clock = _with(match, "t")
        if clock and parse_clock(clock, now) is not None:
            return {"action": "set", "kind": "reminder", "at": clock, "text": what}
    match = _CANCEL.match(text)
    if match:
        kind = match.group("kind").casefold().rstrip("s")
        about = (match.group("about") or match.group("which") or "").strip()
        about = "" if about.casefold() in {"the", "my", "this", "that", "current", "running"} else about
        if re.fullmatch(DURATION, about, re.I):
            about = ""  # "cancel the 5 minute timer": the timer, whichever length (one is usually running).
        everything = bool(match.group("all")) or match.group("kind").casefold().endswith("s")
        return {"action": "cancel", "kind": kind, **({"text": about} if about else {}),
                **({"all": True} if everything else {})}
    if _LIST.search(text) and not re.search(r"\b(?:set|start|remind\s+me|cancel)\b", text, re.I):
        return {"action": "list"}
    return None
