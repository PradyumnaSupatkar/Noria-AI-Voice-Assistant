"""Quick toggles: "turn on dark mode", "turn off bluetooth", "is wifi on?", "toggle dark mode".

Dark mode, Bluetooth and Wi-Fi are switched for real and read back afterwards (a toggle that did not change is
reported, never claimed). Night light, do not disturb and airplane mode have no supported way for an app to
switch them, so their Settings page opens and the reply says so: honest, and one click away.
"""

import re

from noria.agent.context import ToolContext
from noria.agent.policy import deny
from noria.agent.registry import READ, REQUEST_PARAMETER, SAFE, Tool, ToolOutcome

SWITCHED = {"dark_mode": "dark mode", "bluetooth": "Bluetooth", "wifi": "Wi-Fi"}
PAGE_ONLY = {"night_light": ("ms-settings:nightlight", "Night light"),
             "do_not_disturb": ("ms-settings:notifications", "Do not disturb"),
             "airplane_mode": ("ms-settings:network-airplanemode", "Airplane mode")}
SETTINGS = (*SWITCHED, *PAGE_ONLY)


def _check(args: dict, context: ToolContext):
    if args.get("setting") not in SETTINGS:
        return deny(f"I can switch {', '.join(SWITCHED.values())}, and open the pages for night light, do not "
                    "disturb and airplane mode.")
    return None


def _run(args: dict, context: ToolContext) -> ToolOutcome:
    setting, state = args["setting"], args.get("state", "toggle")
    if setting in PAGE_ONLY:
        uri, name = PAGE_ONLY[setting]
        try:
            context.desktop.open_settings(uri)
        except (OSError, NotImplementedError):
            return ToolOutcome("failed", f"The {name} settings could not be opened.")
        return ToolOutcome("unverified", f"Windows doesn't let apps switch {name} directly, so I opened its settings; "
                                         "it's the switch at the top.")
    name = SWITCHED[setting]
    try:
        now = context.desktop.get_toggle(setting)
    except (OSError, NotImplementedError):
        now = None
    if state == "status":
        if now is None:
            return ToolOutcome("failed", f"I couldn't read whether {name} is on.")
        return ToolOutcome("ok", f"{name[:1].upper() + name[1:]} is {'on' if now else 'off'}.",
                           data={"on": now})
    wanted = (not now) if state == "toggle" else state == "on"
    if state == "toggle" and now is None:
        return ToolOutcome("failed", f"I couldn't read whether {name} is on, so I didn't toggle it. Say on or off.")
    if now is wanted:
        return ToolOutcome("ok", f"{name[:1].upper() + name[1:]} is already {'on' if wanted else 'off'}.",
                           data={"on": now})
    try:
        after = context.desktop.set_toggle(setting, wanted)
    except (OSError, NotImplementedError) as exc:
        reason = f" ({exc})" if str(exc) else ""
        return ToolOutcome("failed", f"{name[:1].upper() + name[1:]} could not be switched{reason}.")
    if after is None:
        return ToolOutcome("unverified", f"Turned {name} {'on' if wanted else 'off'}; I couldn't read it back.",
                           done=f"turned {name} {'on' if wanted else 'off'}")
    if after is not wanted:
        return ToolOutcome("failed", f"{name[:1].upper() + name[1:]} is still {'on' if after else 'off'}.")
    from noria.agent.registry import UndoRecord

    def back() -> str:
        context.desktop.set_toggle(setting, not wanted)
        return f"turned {name} {'off' if wanted else 'on'} again"
    return ToolOutcome("ok", f"Turned {name} {'on' if wanted else 'off'}.", done=f"turned {name} {'on' if wanted else 'off'}",
                       data={"on": after}, undo=UndoRecord(f"turned {name} {'on' if wanted else 'off'}", back))


quick_setting = Tool(
    name="quick_setting", group="toggles", tier=lambda args, _c: READ if args.get("state") == "status" else SAFE,
    description=("Switch dark_mode, bluetooth or wifi on/off/toggle, or read it (status); night_light, "
                 "do_not_disturb and airplane_mode open their Settings page."),
    parameters={"type": "object", "properties": {
        "setting": {"type": "string", "enum": list(SETTINGS)},
        "state": {"type": "string", "enum": ["on", "off", "toggle", "status"]},
        "request": REQUEST_PARAMETER},
        "required": ["setting", "state", "request"]},
    run=_run, check=_check, describe=lambda args: f"turn {args.get('setting', '').replace('_', ' ')} {args.get('state')}")


_NAMES = {"dark mode": "dark_mode", "dark theme": "dark_mode", "night mode": "dark_mode", "light mode": "dark_mode",
          "light theme": "dark_mode", "bluetooth": "bluetooth", "blue tooth": "bluetooth", "wifi": "wifi",
          "wi-fi": "wifi", "wi fi": "wifi", "wireless": "wifi", "night light": "night_light",
          "nightlight": "night_light", "blue light filter": "night_light", "do not disturb": "do_not_disturb",
          "dnd": "do_not_disturb", "focus mode": "do_not_disturb", "airplane mode": "airplane_mode",
          "flight mode": "airplane_mode", "aeroplane mode": "airplane_mode"}
_NAME = "(?P<name>" + "|".join(sorted((re.escape(n) for n in _NAMES), key=len, reverse=True)) + ")"
_LEAD = r"^\W*(?:(?:hey\s+)?noria\W+)?(?:please\s+)?(?:(?:can|could|would)\s+you\s+(?:please\s+)?)?"
_END = r"(?:\s+(?:please|for\s+me|now|again))*\W*$"
_ROUTES = (
    (re.compile(_LEAD + r"(?:turn|switch|put|set)\s+(?P<state>on|off)\s+(?:the\s+)?" + _NAME + _END, re.I), None),
    (re.compile(_LEAD + r"(?:turn|switch|put|set)\s+(?:the\s+)?" + _NAME + r"\s+(?P<state>on|off)" + _END, re.I), None),
    (re.compile(_LEAD + r"(?P<state>enable|disable|activate|deactivate|start|stop)\s+(?:the\s+)?" + _NAME + _END, re.I), None),
    (re.compile(_LEAD + r"toggle\s+(?:the\s+)?" + _NAME + _END, re.I), "toggle"),
    (re.compile(_LEAD + r"(?:switch|change|go)\s+to\s+" + _NAME + _END, re.I), "to"),
    (re.compile(r"^\W*(?:(?:hey\s+)?noria\W+)?(?:is|are)\s+(?:the\s+|my\s+)?" + _NAME + r"\s+(?:on|off|enabled|"
                r"disabled|turned\s+on|turned\s+off)\W*$", re.I), "status"),
)


def toggle_route(text: str) -> dict | None:
    text = " ".join(text.replace("’", "'").split())
    for pattern, fixed in _ROUTES:
        match = pattern.match(text)
        if not match:
            continue
        name = match.group("name").casefold()
        setting = _NAMES[name]
        if fixed in ("toggle", "status"):
            state = fixed
        elif fixed == "to":
            if setting != "dark_mode":
                continue
            state = "off" if name.startswith("light") else "on"
        else:
            word = match.group("state").casefold()
            state = "on" if word in {"on", "enable", "activate", "start"} else "off"
        if name.startswith("light") and fixed not in ("toggle", "status", "to"):
            state = "off" if state == "on" else "on"  # "turn on light mode" is dark mode off.
        return {"setting": setting, "state": state}
    return None
