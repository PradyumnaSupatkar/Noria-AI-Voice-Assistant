"""App control: "click X" in the app in front through UI Automation (Electron apps and the browser's own pages
included), the browser's own pages from a fixed list, and "play X" in one step."""

import json
import unittest

from noria.browser.fake import FakeBrowserBridge
from noria.tools.browserpage import allowed_url, browser_page_route, internal_page_in_front
from noria.tools.page import page_route
from noria.tools.play import allowed_uri, best_play_button, play_route
from noria.tools.ui import window_route

from action_core_helpers import make_engine

CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
DISCORD_UI = [{"control_type": "Button", "name": "Minimize"}, {"control_type": "Button", "name": "Close"},
              {"control_type": "Button", "name": "Add a Server"}, {"control_type": "Button", "name": "Mute"}]
CHROME_SETTINGS_UI = [{"control_type": "Button", "name": "Reset settings"},
                      {"control_type": "Hyperlink", "name": "Appearance"}]


def with_window(title, process, controls):
    engine, desktop, model = make_engine()
    window = desktop.add_window(title, process)
    desktop.controls[window.handle] = json.loads(json.dumps(controls))
    return engine, desktop, model


def clicks(desktop):
    return [effect[2] for effect in desktop.ui_effects if effect[0] == "click"]


class ClickRouteTests(unittest.TestCase):
    def test_click_words(self):
        self.assertEqual(window_route("click add a server"), ("click", {"control": "add a server"}))
        self.assertEqual(window_route("click the Mute button in Discord"),
                         ("click", {"control": "Mute", "role": "button", "window": "Discord"}))
        self.assertEqual(window_route("please tap on sign in"), ("click", {"control": "sign in"}))
        for text in ("click it", "click that", "click save and then close", "double-click the file"):
            with self.subTest(text=text):
                self.assertIsNone(window_route(text))

    def test_a_shown_control_is_clicked_without_the_model(self):
        engine, desktop, model = with_window("Discord", "discord.exe", DISCORD_UI)
        result = engine.respond("click add a server")
        self.assertEqual(clicks(desktop), ["Add a Server"])  # The name as the app shows it.
        self.assertEqual(model.requests, [])
        self.assertEqual(result.outcome, "action")

    def test_a_control_not_shown_is_left_to_the_model(self):
        engine, desktop, model = with_window("Discord", "discord.exe", DISCORD_UI)
        model.rounds += ["I can't see Voice Settings in Discord."] * 3
        engine.respond("click voice settings")  # Not on screen: the model may open a menu first.
        self.assertGreaterEqual(len(model.requests), 1)
        self.assertEqual(clicks(desktop), [])

    def test_risky_controls_still_ask(self):
        engine, desktop, _ = with_window("Settings - Google Chrome", "chrome.exe", CHROME_SETTINGS_UI)
        result = engine.respond("click reset settings")
        self.assertEqual(result.outcome, "confirm")
        self.assertEqual(clicks(desktop), [])

    def test_browser_own_page_uses_ui_automation_not_the_extension(self):
        engine, desktop, _ = with_window("Settings - Google Chrome", "chrome.exe", CHROME_SETTINGS_UI)
        bridge = FakeBrowserBridge()
        bridge.add_tab()
        engine.context.browser = bridge
        self.assertTrue(internal_page_in_front(engine.context))
        engine.respond("click appearance")
        self.assertEqual(clicks(desktop), ["Appearance"])
        self.assertFalse([e for e in bridge.effects if e.startswith("web:")])


class BrowserInFrontTests(unittest.TestCase):
    def test_other_apps_and_opening_are_not_page_clicks(self):
        # Live: with Brave in front, "click file in vscode" and "open spotify" clicked links on the web page.
        for text in ("click file in vscode", "click settings.json in vscode", "open spotify", "open spotify app",
                     "select all"):
            with self.subTest(text=text):
                self.assertIsNone(page_route(text, browser_in_front=True))
        for text, target in (("click get noria", "get noria"), ("click sign in", "sign in"),
                             ("click on sign up", "sign up"), ("open docs on this page", "docs")):
            with self.subTest(text=text):
                self.assertEqual(page_route(text, browser_in_front=True), ("click_page", {"target": target}))

    def test_copies_of_one_harmless_control_need_no_question(self):
        # Live: Spotify's Liked Songs is in the sidebar and the list; "which one?" then "first one" looped.
        engine, desktop, _ = with_window("Spotify Free", "spotify.exe", [
            {"control_type": "ListItem", "name": "Liked Songs"}, {"control_type": "ListItem", "name": "Liked Songs"}])
        engine.respond("click liked songs in spotify")
        self.assertEqual(clicks(desktop), ["Liked Songs"])


class BrowserPageTests(unittest.TestCase):
    def test_route_words(self):
        self.assertEqual(browser_page_route("open chrome settings"), {"page": "settings", "browser": "chrome"})
        self.assertEqual(browser_page_route("show me brave's extensions"), {"page": "extensions", "browser": "brave"})
        self.assertEqual(browser_page_route("open the downloads page in chrome"),
                         {"page": "downloads", "browser": "chrome"})
        self.assertEqual(browser_page_route("open my browsing history"), {"page": "history"})
        self.assertEqual(browser_page_route("open chrome privacy settings"), {"page": "privacy", "browser": "chrome"})
        for text in ("open downloads", "open settings", "open history", "open chrome"):
            with self.subTest(text=text):
                self.assertIsNone(browser_page_route(text))

    def test_opens_the_page_in_the_browser(self):
        engine, desktop, model = make_engine()
        result = engine.respond("open chrome history")
        self.assertEqual(desktop.browser_pages, [("chrome://history", "Google Chrome")])
        self.assertEqual(model.requests, [])
        self.assertIn("history", result.text.casefold())

    def test_password_pages_are_refused(self):
        engine, desktop, _ = make_engine()
        result = engine.respond("open chrome passwords")
        self.assertEqual(desktop.browser_pages, [])
        self.assertIn("password", result.text.casefold())

    def test_only_listed_addresses_for_the_matching_browser(self):
        self.assertTrue(allowed_url("chrome://settings/privacy", CHROME))
        for url in ("chrome://password-manager", "chrome://settings/passwords", "brave://settings",
                    "https://example.com", "chrome://settings/../flags"):
            with self.subTest(url=url):
                self.assertFalse(allowed_url(url, CHROME))
        self.assertFalse(allowed_url("chrome://settings", r"C:\Windows\System32\cmd.exe"))


class PlayTests(unittest.TestCase):
    def test_route_words(self):
        self.assertEqual(play_route("play lofi hip hop"), ("youtube_play", {"query": "lofi hip hop"}))
        self.assertEqual(play_route("put on bohemian rhapsody on spotify"),
                         ("spotify_search", {"query": "bohemian rhapsody"}))
        self.assertEqual(play_route("play the song Yellow by Coldplay on YouTube"),
                         ("youtube_play", {"query": "Yellow by Coldplay"}))
        for text in ("play", "play music", "play the video", "play it again", "play the latest MKBHD video",
                     "play song.mp3", "play the second one", "play something", "play next"):
            with self.subTest(text=text):
                self.assertIsNone(play_route(text))

    def test_youtube_search_and_first_result_in_one_step(self):
        engine, desktop, model = make_engine()
        bridge = FakeBrowserBridge()
        bridge.add_tab()
        engine.context.browser = bridge
        result = engine.respond("play lofi hip hop")
        self.assertEqual(model.requests, [])
        self.assertEqual([c[1] for c in bridge.calls], ["search", "play_result"])
        self.assertEqual(result.outcome, "action")

    def test_spotify_opens_its_own_search(self):
        engine, desktop, model = make_engine()
        engine.respond("play bohemian rhapsody on spotify")
        self.assertEqual(desktop.app_uris, ["spotify:search:bohemian%20rhapsody"])
        self.assertEqual(model.requests, [])

    def test_spotify_presses_play_on_the_matching_result(self):
        engine, desktop, _ = with_window("Spotify Free", "spotify.exe", [
            {"control_type": "Button", "name": "Play"},  # The player: resuming is not what was asked.
            {"control_type": "Button", "name": "Play Liked Songs"},
            {"control_type": "Button", "name": "Play Teeth by 5 Seconds of Summer"}])
        result = engine.respond("play teeth by 5 seconds of summer on spotify")
        self.assertEqual(clicks(desktop), ["Play Teeth by 5 Seconds of Summer"])
        self.assertIn("Spotify", result.text)

    def test_best_play_button(self):
        rows = [{"name": "Play", "key": "k0"}, {"name": "Play Liked Songs", "key": "k1"},
                {"name": "Play Teeth", "key": "k2"}, {"name": "Play Teeth by 5 Seconds of Summer", "key": "k3"}]
        self.assertEqual(best_play_button(rows, "teeth by 5 seconds of summer")["key"], "k3")
        self.assertEqual(best_play_button(rows, "teeth by 5secondssummer")["key"], "k2")
        self.assertIsNone(best_play_button(rows, "goosebumps"))

    def test_youtube_opens_in_the_chosen_browser_not_the_connected_one(self):
        # Live: "always open youtube in brave", then "play X" played it in Chrome (the connected browser).
        engine, desktop, _ = make_engine()
        bridge = FakeBrowserBridge()  # Connected in Chrome only.
        bridge.add_tab()
        engine.context.browser = bridge
        engine.context.preferred_browser = "Brave"
        engine.respond("play lofi hip hop")
        self.assertEqual(bridge.calls, [])
        self.assertTrue(desktop.opened_urls and "youtube.com/results" in desktop.opened_urls[0])

    def test_only_escaped_spotify_searches(self):
        self.assertTrue(allowed_uri("spotify:search:bohemian%20rhapsody"))
        for uri in ("spotify:search:", "spotify:user:me", "spotify:search:a b", "https://x", "spotify:search:%0Aevil"):
            with self.subTest(uri=uri):
                self.assertFalse(allowed_uri(uri))


if __name__ == "__main__":
    unittest.main()
