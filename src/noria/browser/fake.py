"""An in-memory browser bridge for tests and the YouTube benchmark. Nothing here touches a browser.

It answers like the extension's pageCommand(): the same result fields and error codes.
"""

from dataclasses import dataclass, field

from .bridge import BridgeError, BridgeUnavailable

QUALITIES = ("1080p", "720p", "480p", "360p", "240p", "144p")
RATES = (0.25, 0.5, 0.75, 1, 1.25, 1.5, 1.75, 2)


def effect(browser: str, action: str, args: dict, result: dict) -> str:
    """"youtube:<browser>:<action>[=<detail>]", e.g. youtube:brave:seek=55 (benchmark effects)."""
    detail = {
        "seek": result.get("position"), "speed": f"{result.get('rate', 0):g}", "quality": result.get("quality"),
        "volume": result.get("level"), "search": result.get("query"), "play_result": result.get("n"),
        "play_latest": result.get("query"),
        "fullscreen": "on" if result.get("on") else "off", "captions": "on" if result.get("on") else "off",
        "mute": "on" if result.get("on") else "off",
        "like": "on" if result.get("on") else "off", "dislike": "on" if result.get("on") else "off",
    }.get(action)
    return f"youtube:{browser}:{action}" + (f"={detail}" if detail is not None else "")


@dataclass
class FakeTab:
    browser: str
    last_accessed: float
    page: str = "watch"                 # watch | results | home
    title: str = "Lofi beats to study to"
    channel: str = "Lofi Girl"
    position: float = 65
    duration: float = 3600
    playing: bool = True
    rate: float = 1
    quality: str = "720p"
    qualities: tuple = QUALITIES
    captions: bool | None = False       # None: the video has no captions
    volume: int = 80
    muted: bool = False
    fullscreen: bool = False
    skip_button: bool = False
    liked: bool = False
    disliked: bool = False
    results: list = field(default_factory=list)  # (title, channel) on a results page
    query: str = ""
    # What YouTube lists for "play the latest ...": (title, channel, age text, age in seconds).
    uploads: list = field(default_factory=list)


class FakeBrowserBridge:
    def __init__(self, tabs=(), *, connected: bool = True, browsers=("chrome",)) -> None:
        self.tabs = list(tabs)
        self.is_connected = connected
        self.browsers = tuple(browsers)  # Browsers whose extension is connected (with or without a YouTube tab).
        self.calls: list[tuple[str, str, dict]] = []   # (browser, action, args)
        self.effects: list[str] = []                    # "youtube:pause", ... (actions that changed something)
        self.error: str | None = None
        self.uploads: list = []                         # Uploads YouTube lists when no tab has its own
        # Web pages (ability 1c): url (or a url prefix) -> {"title", "payment", "elements": [{"role", "name",
        # "href" (a url a click opens), "sensitive", "type"}]}; the front tab shows ``url``.
        self.pages: dict = {}
        self.url: str = ""
        self.filled: dict = {}

    def _page(self, url: str) -> dict:
        page = self.pages.get(url) or next((page for prefix, page in sorted(self.pages.items(), key=lambda kv: -len(kv[0]))
                                            if url.startswith(prefix)), None)
        if page is None:
            from urllib.parse import urlsplit
            page = {"title": urlsplit(url).hostname or url, "elements": []}
        return page

    def web(self, action: str, args: dict, *, prefer: str | None = None) -> dict:
        """Like the extension's web(): the front tab's page, with the same result fields and errors."""
        if not self.is_connected:
            raise BridgeUnavailable("not connected")
        browser = prefer if prefer in self.connected else (self.connected[0] if self.connected else "chrome")
        self.calls.append((browser, action, dict(args)))
        if action == "search":
            self.effects.append(f"web:{browser}:search={args.get('query')}")
            return {"done": "search", "query": args.get("query"), "url": "", "title": "", "browser": browser}
        if action == "navigate":
            self.url = str(args.get("url", ""))
            self.effects.append(f"web:{browser}:navigate={self.url}")
            return {"done": "navigate", "url": self.url, "title": self._page(self.url)["title"], "browser": browser}
        if not self.url:
            return {"error": "no_page", "browser": browser}
        page = self._page(self.url)
        rows = [{"id": str(index), **{k: v for k, v in row.items() if k in {"role", "name", "sensitive", "type"}},
                 **({"href": row["href"].split("://", 1)[-1][:120]} if row.get("href") else {})}
                for index, row in enumerate(page.get("elements", ()), 1)]
        info = {"url": self.url, "title": page.get("title", ""), "payment": bool(page.get("payment")), "browser": browser}
        if action == "read_page":
            return {"done": "read_page", **info, "elements": rows}
        if action == "scroll_page":
            self.effects.append(f"web:{browser}:scroll={args.get('direction')}")
            return {"done": "scroll_page", "direction": args.get("direction"), "moved": True, "browser": browser}
        target = next((row for row in page.get("elements", ()) if str(page["elements"].index(row) + 1) == str(args.get("id"))),
                      None) or next((row for row in page.get("elements", ())
                                     if row["name"].casefold() == str(args.get("target", "")).casefold()), None)
        if target is None:
            return {"error": "not_found", "browser": browser}
        if action == "click_page":
            self.effects.append(f"web:{browser}:click={target['name']}")
            if target.get("href"):
                self.url = target["href"]
                return {"done": "click_page", "name": target["name"], "url": self.url,
                        "title": self._page(self.url)["title"], "browser": browser}
            return {"done": "click_page", "name": target["name"], "browser": browser}
        if action == "fill_page":
            if target.get("role") != "field":
                return {"error": "not_a_field", "browser": browser}
            if target.get("sensitive") or page.get("payment"):
                return {"error": "sensitive", "browser": browser}
            self.filled[target["name"]] = str(args.get("text", ""))
            self.effects.append(f"web:{browser}:fill={target['name']}={args.get('text', '')}")
            return {"done": "fill_page", "name": target["name"], "matches": True, "browser": browser}
        raise BridgeError("unknown action")

    @property
    def connected(self) -> tuple[str, ...]:
        if not self.is_connected:
            return ()
        return tuple(dict.fromkeys((*self.browsers, *(tab.browser for tab in self.tabs))))

    def add_tab(self, browser: str = "chrome", last_accessed: float = 100, **fields) -> FakeTab:
        tab = FakeTab(browser, last_accessed, **fields)
        self.tabs.append(tab)
        return tab

    def _newest(self) -> FakeTab | None:
        return max(self.tabs, key=lambda tab: tab.last_accessed, default=None)

    def youtube(self, action: str, args: dict, *, prefer: str | None = None) -> dict:
        if not self.is_connected:
            raise BridgeUnavailable("not connected")
        if getattr(self, "outdated", False) and action in {"like", "dislike", "play_latest"}:
            from .bridge import BridgeOutdated
            raise BridgeOutdated(self.connected[0] if self.connected else "chrome")
        tab = self._newest()
        if action in ("search", "play_latest") and prefer and prefer in self.connected and (
                tab is None or tab.browser != prefer):
            # Like the extension in the preferred browser: the search opens there.
            tab = self.add_tab(prefer, max((t.last_accessed for t in self.tabs), default=0) + 1)
        browser = tab.browser if tab is not None else "chrome"
        self.calls.append((browser, action, dict(args)))
        result = self._run(tab, action, args)
        if tab is None and action in ("search", "play_latest"):
            tab = self._newest()
        if "done" in result and action != "now_playing":
            self.effects.append(effect(tab.browser if tab is not None else browser, action, args, result))
        return {**result, "browser": tab.browser if tab is not None else None}

    def _latest(self, tab: FakeTab | None, query: str) -> dict:
        """Like the extension: the youngest upload whose title or channel fits the words (by age, never
        by list order)."""
        if tab is None:
            tab = self.add_tab(self.connected[0] if self.connected else "chrome", 1000)
        words = [w for w in query.casefold().split() if w not in {"the", "a", "video", "videos", "new"}]
        uploads = tab.uploads or self.uploads
        # The channel whose whole name the user said ("Sidemen" for "sidemen sunday") wins, as in the extension.
        pool, source = [item for item in uploads if words and set(item[1].casefold().split()) <= set(words)], "channel"
        if not pool:
            pool = [item for item in uploads if words and all(w in f"{item[0]} {item[1]}".casefold() for w in words)]
            source = "upload_date"
        if not pool:
            return {"error": "no_result", "count": 0}
        title, channel, age, seconds = min(pool, key=lambda item: item[3])
        tab.page, tab.title, tab.channel, tab.position, tab.playing = "watch", title, channel, 0, True
        return {"done": "play_latest", "query": query, "title": title, "channel": channel, "age": age,
                "age_seconds": seconds, "source": source}

    def _now(self, tab: FakeTab) -> dict:
        return {"title": tab.title, "channel": tab.channel, "position": round(tab.position),
                "duration": round(tab.duration), "playing": tab.playing}

    def _run(self, tab: FakeTab | None, action: str, args: dict) -> dict:
        if action == "play_latest":
            return self._latest(tab, str(args.get("query", "")))
        if action == "search":
            if tab is None:
                tab = self.add_tab(self.connected[0] if self.connected else "chrome", 1000)
            tab.page, tab.query = "results", str(args.get("query", ""))
            if not tab.results:
                tab.results = [(f"{tab.query} - result {i}", f"Channel {i}") for i in range(1, 6)]
            return {"done": "search", "query": tab.query}
        if tab is None:
            return {"error": "no_tab"}
        if action == "now_playing":
            return {"done": "now_playing", **self._now(tab)} if tab.page == "watch" else {"error": "no_video"}
        if action == "play_result":
            if tab.page != "results":
                return {"error": "not_results"}
            n = int(args.get("n", 1))
            if n > len(tab.results):
                return {"error": "no_result", "count": len(tab.results)}
            tab.title, tab.channel = tab.results[n - 1]
            tab.page, tab.position, tab.playing = "watch", 0, True
            return {"done": "play_result", "n": n, "title": tab.title}
        if action == "skip_ad":
            if not tab.skip_button:
                return {"error": "no_skip_button"}
            tab.skip_button = False
            return {"done": "skip_ad"}
        if tab.page != "watch":
            return {"error": "no_video"}
        if action in ("play", "pause"):
            tab.playing = action == "play"
            return {"done": action, **self._now(tab)}
        if action == "seek":
            if "by" in args:
                target = tab.position + args["by"]
            elif "to" in args:
                target = args["to"]
            else:
                target = tab.duration * args.get("percent", 0) / 100
            tab.position = max(0, min(tab.duration - 1, target))
            return {"done": "seek", **self._now(tab)}
        if action in ("next", "previous"):
            tab.title, tab.position = f"{action} video", 0
            return {"done": action}
        if action == "fullscreen":
            tab.fullscreen = bool(args.get("on", True))
            return {"done": "fullscreen", "on": tab.fullscreen}
        if action == "captions":
            if tab.captions is None:
                return {"error": "no_captions"}
            tab.captions = bool(args.get("on", True))
            return {"done": "captions", "on": tab.captions}
        if action == "speed":
            if args.get("rate") not in RATES:
                return {"error": "unsupported_speed", "available": list(RATES)}
            tab.rate = args["rate"]
            return {"done": "speed", "rate": tab.rate}
        if action == "quality":
            wanted = str(args.get("quality", "")).lower()
            if wanted == "auto":
                return {"done": "quality", "quality": "auto", "available": list(tab.qualities)}
            if wanted not in tab.qualities:
                return {"error": "quality_unavailable", "available": list(tab.qualities)}
            tab.quality = wanted
            return {"done": "quality", "quality": wanted, "requested": wanted, "available": list(tab.qualities)}
        if action == "volume":
            tab.volume, tab.muted = int(args["level"]), int(args["level"]) == 0
            return {"done": "volume", "level": tab.volume}
        if action == "mute":
            tab.muted = bool(args.get("on", True))
            return {"done": "mute", "on": tab.muted}
        if action in ("like", "dislike"):
            on = bool(args.get("on", True))
            if action == "like":
                tab.liked, tab.disliked = on, tab.disliked and not on
            else:
                tab.disliked, tab.liked = on, tab.liked and not on
            return {"done": action, "on": on}
        raise BridgeError("unknown action")
