"""Tools for the new action core. Windows effects go through tools.adapter."""

from noria.agent.registry import Registry


def build_registry(*, lookup: bool = True, wikipedia=None, memory: bool = True) -> Registry:
    """All milestone 1 and 2 tools; ``lookup=False`` leaves out the Wikipedia look_up and
    ``memory=False`` (--no-memory) the remember/forget/recall tools."""
    from .apps import close_app, force_quit_app, launch_app
    from .appcmd import app_command
    from .page import PAGE_TOOLS
    from .editline import edit_line
    from .files import FILE_TOOLS
    from .uninstall import uninstall_app
    from .input import type_text
    from .power import power
    from .settings import open_settings
    from .system import brightness, device_status, get_battery, get_time, lock_screen, media, volume
    from .undo import undo_last
    from .web import open_url, web_search
    from .ui import click, press_shortcut, read_window, scroll, set_field
    from .windows import list_windows, window_action
    from .youtube import youtube, youtube_latest
    from .browserpage import browser_page
    from .play import PLAY_TOOLS
    from .reminders import reminder
    from .notes import notes
    from .toggles import quick_setting
    from .text import TEXT_TOOLS
    from .routines import routine
    from .calc import calc_answer  # noqa: F401 - host-only (no tool); imported so a broken module fails early
    tools = [launch_app, type_text, undo_last, close_app, force_quit_app, list_windows, window_action,
             read_window, click, set_field, press_shortcut, scroll, get_time, get_battery, device_status, volume, media, brightness, lock_screen, power,
             open_url, web_search, youtube, open_settings, *FILE_TOOLS, uninstall_app, youtube_latest, app_command, *PAGE_TOOLS, edit_line,
             browser_page, *PLAY_TOOLS, reminder, notes, quick_setting, *TEXT_TOOLS, routine]
    if lookup:
        from .knowledge import make_look_up
        tools.append(make_look_up(wikipedia))
    if memory:
        from .memory import forget, recall, remember
        tools += [remember, forget, recall]
    return Registry(tools)
