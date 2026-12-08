"""Routines: "when I say start work, open VS Code, open Spotify and turn on dark mode", then "start work" runs it.

A routine is a name and up to eight steps, each an ordinary request, kept in routines.json in Noria's data folder.
Running one replays the steps through the engine one by one, so every step gets exactly the checks it would get if
said alone (asking, refusing, two-step deletes); a step that asks something or fails stops the routine there.
Saving, listing and deleting routines are done by code from the words. A routine never runs another routine.
"""

import json
import re

from noria.agent.context import ToolContext
from noria.agent.policy import deny
from noria.agent.registry import READ, REQUEST_PARAMETER, SAFE, Tool, ToolOutcome

ROUTINES_FILE = "routines.json"
MAX_ROUTINES = 30
MAX_STEPS = 8
MAX_STEP = 150


def normal(name: str) -> str:
    return " ".join(re.sub(r"[^\w\s'-]", " ", str(name or "").casefold()).split())


def load(context: ToolContext) -> list[dict]:
    try:
        data = json.loads(context.data_path(ROUTINES_FILE).read_text(encoding="utf-8"))
    except (FileNotFoundError, OSError, ValueError):
        return []
    routines = []
    for item in data.get("routines", []) if isinstance(data, dict) else []:
        if isinstance(item, dict) and isinstance(item.get("name"), str) and isinstance(item.get("steps"), list):
            steps = [s for s in item["steps"] if isinstance(s, str) and s.strip()][:MAX_STEPS]
            if normal(item["name"]) and steps:
                routines.append({"name": item["name"], "steps": steps})
    return routines


def _save(context: ToolContext, routines: list[dict]) -> None:
    path = context.data_path(ROUTINES_FILE)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps({"routines": routines}, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def steps_of(args: dict) -> list[str]:
    """The steps of a save, given as one string separated by semicolons."""
    return [" ".join(s.split()).strip(" .") for s in str(args.get("steps") or "").split(";") if s.strip(" .")]


def find(context: ToolContext, name: str) -> dict | None:
    wanted = normal(name)
    return next((r for r in load(context) if normal(r["name"]) == wanted), None)


def _check(args: dict, context: ToolContext):
    action = args.get("action")
    if action == "save":
        name, steps = normal(args.get("name")), steps_of(args)
        if not 2 <= len(name) <= 40:
            return deny("Give the routine a short name, like 'start work'.")
        if not steps:
            return deny("Say what the routine should do, separated by commas.")
        if len(steps) > MAX_STEPS:
            return deny(f"A routine can have up to {MAX_STEPS} steps.")
        if any(len(s) > MAX_STEP for s in steps):
            return deny("Keep each step short, like 'open Spotify'.")
        if any(find(context, s) is not None or normal(s) == name for s in steps):
            return deny("A routine can't run another routine.")
        if find(context, name) is None and len(load(context)) >= MAX_ROUTINES:
            return deny(f"There are already {MAX_ROUTINES} routines.")
    if action == "delete" and find(context, str(args.get("name", ""))) is None:
        return deny(f"There is no routine called {args.get('name')}.")
    return None


def _run(args: dict, context: ToolContext) -> ToolOutcome:
    from noria.agent.registry import UndoRecord
    action, routines = args.get("action"), load(context)
    if action == "list":
        if not routines:
            return ToolOutcome("empty", "You have no routines yet. Say 'when I say start work, open VS Code and "
                                        "turn on dark mode' to make one.")
        listed = "; ".join(f"{r['name']}: {', '.join(r['steps'])}" for r in routines[:10])
        return ToolOutcome("ok", f"Your routines: {listed}.")
    name = " ".join(str(args.get("name", "")).split()).strip(" .\"'")
    if action == "delete":
        old = find(context, name)
        _save(context, [r for r in routines if normal(r["name"]) != normal(name)])

        def back() -> str:
            _save(context, [*load(context), old])
            return f"restored the {old['name']} routine"
        return ToolOutcome("ok", f"Deleted the {old['name']} routine.", done=f"deleted the {old['name']} routine",
                           undo=UndoRecord(f"deleted the {old['name']} routine", back))
    steps = steps_of(args)
    existed = find(context, name) is not None
    kept = [r for r in routines if normal(r["name"]) != normal(name)]
    try:
        _save(context, [*kept, {"name": name, "steps": steps}])
    except OSError:
        return ToolOutcome("failed", "The routine could not be saved.")
    listed = "; ".join(steps)
    return ToolOutcome("ok", f"{'Updated' if existed else 'Saved'} '{name}': {listed}. Say '{name}' to run it.",
                       done=f"{'updated' if existed else 'saved'} the {name} routine ({listed})")


routine = Tool(
    name="routine", group="routines", tier=lambda args, _c: READ if args.get("action") == "list" else SAFE,
    description=("The user's routines (a phrase that runs several requests): save (name, steps: ordinary requests "
                 "separated by '; ', such as 'open Spotify; turn on dark mode'), list, delete (name)."),
    parameters={"type": "object", "properties": {
        "action": {"type": "string", "enum": ["save", "list", "delete"]},
        "name": {"type": "string", "maxLength": 40},
        "steps": {"type": "string", "maxLength": MAX_STEPS * (MAX_STEP + 2)},
        "request": REQUEST_PARAMETER},
        "required": ["action", "request"]},
    run=_run, check=_check, describe=lambda args: f"{args.get('action')} the {args.get('name') or ''} routine".replace("  ", " "))


# -- routes ------------------------------------------------------------------------------------------------------
_LEAD = r"^\W*(?:(?:hey\s+)?noria\W+)?(?:please\s+)?(?:(?:can|could|would)\s+you\s+(?:please\s+)?)?"
_DEFINE = (
    re.compile(r"^\W*(?:(?:hey\s+)?noria\W+)?(?:from\s+now\s+on\s*,?\s+)?(?:when(?:ever)?|if)\s+i\s+say\s+"
               r"[\"'“]?(?P<name>[^,:;\"'”]{2,40}?)[\"'”]?\s*[,:;\-]\s*(?:(?:you\s+should|please|then|do\s+this|do)\s*:?\s+)?"
               r"(?P<steps>.+?)\W*$", re.I),
    re.compile(_LEAD + r"(?:create|make|add|save|set\s+up)\s+(?:a\s+|new\s+|a\s+new\s+)?routine\s+(?:called|named)\s+"
               r"[\"'“]?(?P<name>[^,:;\"'”]{2,40}?)[\"'”]?\s*(?:[,:;\-]|\s+that|\s+which|\s+to)\s*(?:will\s+|does\s+)?"
               r"(?P<steps>.+?)\W*$", re.I),
)
_LIST = re.compile(r"^\W*(?:(?:hey\s+)?noria\W+)?(?:what|which|list|show)\b[^.?!]*\broutines?\b(?:\s+do\s+i\s+have)?\W*$", re.I)
_DELETE = re.compile(_LEAD + r"(?:delete|remove|forget|get\s+rid\s+of)\s+(?:the\s+|my\s+)?(?:routine\s+(?:called|named)\s+"
                     r"(?P<a>.+?)|(?P<b>.+?)\s+routine)\W*$", re.I)
_RUN = re.compile(_LEAD + r"(?:run|start|do|activate|begin|launch)\s+(?:the\s+|my\s+)?(?P<name>.+?)(?:\s+routine)?\W*$", re.I)
_SPLIT = re.compile(r"\s*(?:,\s*(?:and\s+)?(?:then\s+)?|;\s*|\s+and\s+then\s+|\s+then\s+|\s+and\s+(?=(?:open|close|"
                    r"turn|switch|play|pause|set|start|launch|mute|unmute|search|go|show|lock|take|remind|toggle|"
                    r"put|read|tell|what|enable|disable|minimi[sz]e|maximi[sz]e|change|make|click|type)\b))", re.I)


def split_steps(text: str) -> list[str]:
    return [s.strip(" .") for s in _SPLIT.split(text) if s and s.strip(" .")]


def routine_route(text: str) -> dict | None:
    """routine arguments for defining, listing or deleting a routine; else None."""
    text = " ".join(text.replace("’", "'").split())
    for pattern in _DEFINE:
        match = pattern.match(text)
        if match:
            steps = split_steps(match.group("steps"))
            name = match.group("name").strip()
            if steps and not re.match(r"(?:it|that|this|something)$", name, re.I):
                return {"action": "save", "name": name, "steps": "; ".join(steps)}
    if _LIST.match(text):
        return {"action": "list"}
    match = _DELETE.match(text)
    if match:
        return {"action": "delete", "name": (match.group("a") or match.group("b")).strip(" \"'")}
    return None


def routine_to_run(text: str, context: ToolContext) -> dict | None:
    """The saved routine the whole utterance names ("start work", "run my start work routine"); else None."""
    if not context.data_path(ROUTINES_FILE).exists():
        return None
    said = normal(re.sub(r"^\W*(?:(?:hey\s+)?noria\W+)?(?:please\s+)?", "", text, flags=re.I))
    for item in load(context):
        if normal(item["name"]) == said:
            return item
    match = _RUN.match(" ".join(text.split()))
    return find(context, match.group("name")) if match else None
