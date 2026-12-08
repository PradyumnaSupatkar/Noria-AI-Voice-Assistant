// Noria Browser Bridge: lets Noria on this PC control YouTube through the page's own player, and read and
// use ordinary web pages (links, buttons, fields) in the front tab. Noria's own Python policy decides every
// click and fill before it is sent; the page scripts below only ever read names, never what a field holds.
// Messages come only from Noria's native host (com.noria.browser_bridge); nothing here listens to
// web pages, and every command is checked against a fixed list before it runs.

"use strict";

const HOST = "com.noria.browser_bridge";
// Raised with each new command or action, so Noria can tell an extension that needs reloading.
const PROTOCOL = 3;
const YOUTUBE = "https://www.youtube.com/*";
const ACTIONS = new Set([
  "play", "pause", "seek", "next", "previous", "fullscreen", "captions", "speed", "quality",
  "volume", "mute", "search", "play_result", "now_playing", "skip_ad", "play_latest", "like", "dislike",
]);
const MAX_TEXT = 200;
const WEB_ACTIONS = new Set(["read_page", "click_page", "fill_page", "scroll_page", "navigate", "search"]);

// Connection lifetime. An open native port keeps the service worker running; the host itself
// waits for Noria (retrying its pipe), so start order does not matter. If the port fails (host not
// registered, host crashed), a chrome.alarms alarm wakes the worker to retry: alarms survive
// service-worker suspension, unlike setTimeout. The alarm exists only while disconnected and backs
// off from 30 s to 5 min, so a working connection costs nothing and a broken one very little.
const RETRY_ALARM = "noria-reconnect";
const RETRY_MINUTES = [0.5, 1, 2, 5];
let port = null;
let failures = 0;

function log(...parts) {
  console.info("[Noria bridge]", new Date().toISOString(), ...parts);
}

function connect(reason) {
  if (port) return;
  log(`connecting to ${HOST} (${reason})`);
  try {
    port = chrome.runtime.connectNative(HOST);
  } catch (error) {
    port = null;
    log("connectNative threw:", String(error && error.message || error));
    scheduleRetry();
    return;
  }
  port.onMessage.addListener(onMessage);
  port.onDisconnect.addListener(() => {
    const error = chrome.runtime.lastError;
    // "Specified native messaging host not found": run `noria setup-browser --browser <name>`.
    // "Access to the specified native messaging host is forbidden": the extension ID does not match.
    log("native host disconnected:", error ? error.message : "host exited");
    port = null;
    scheduleRetry();
  });
}

function scheduleRetry() {
  const minutes = RETRY_MINUTES[Math.min(failures, RETRY_MINUTES.length - 1)];
  failures += 1;
  chrome.alarms.create(RETRY_ALARM, {delayInMinutes: minutes});
  log(`retrying in ${minutes * 60} s (attempt ${failures})`);
}

function connected() {
  // The host answered something: the link works. Drop the retry alarm and reset the backoff.
  if (failures) log("connected");
  failures = 0;
  chrome.alarms.clear(RETRY_ALARM);
}

// Wake-ups: browser start, extension install/reload, the retry alarm, and tab activity (switching
// tabs, a page finishing loading). Each is a no-op when the port is already open.
chrome.runtime.onStartup.addListener(() => connect("browser started"));
chrome.runtime.onInstalled.addListener(() => connect("installed or reloaded"));
chrome.alarms.onAlarm.addListener((alarm) => { if (alarm.name === RETRY_ALARM) connect("retry alarm"); });
chrome.tabs.onActivated.addListener(() => connect("tab activated"));
chrome.tabs.onUpdated.addListener((_id, info) => { if (info.status === "complete") connect("page loaded"); });
connect("service worker started");

function reply(id, body) {
  if (port) port.postMessage({id, ...body});
}

async function onMessage(message) {
  const id = Number.isInteger(message && message.id) ? message.id : null;
  if (id === null) return;
  connected();
  log(`command ${message.cmd}${message.action ? " " + message.action : ""}`);
  try {
    if (message.cmd === "status") {
      reply(id, {ok: true, result: {tab: describe(await newestYouTubeTab()), protocol: PROTOCOL,
                                    version: chrome.runtime.getManifest().version}});
    } else if (message.cmd === "youtube") {
      reply(id, {ok: true, result: await youtube(String(message.action || ""), message.args || {})});
    } else if (message.cmd === "web") {
      reply(id, {ok: true, result: await web(String(message.action || ""), message.args || {})});
    } else {
      reply(id, {ok: false, error: "unknown command"});
    }
  } catch (error) {
    log("command failed:", String(error && error.message || error));
    reply(id, {ok: false, error: String(error && error.message || error).slice(0, MAX_TEXT)});
  }
}

// The most recently active YouTube tab in this browser (Noria compares browsers).
async function newestYouTubeTab() {
  const tabs = await chrome.tabs.query({url: YOUTUBE});
  let best = null;
  for (const tab of tabs) {
    const used = tab.active ? Math.max(tab.lastAccessed || 0, Date.now() - 1) : (tab.lastAccessed || 0);
    if (!best || used > best.used) best = {tab, used};
  }
  return best;
}

function describe(best) {
  if (!best) return null;
  return {id: best.tab.id, lastAccessed: best.used, title: String(best.tab.title || "").slice(0, MAX_TEXT)};
}

function searchUrl(query, byDate) {
  // sp=CAI%3D is YouTube's "sort by upload date" filter.
  return "https://www.youtube.com/results?search_query=" + encodeURIComponent(String(query).slice(0, 300)) +
    (byDate ? "&sp=CAI%253D" : "");
}

// Bring the tab's window to the front (restored if minimised), so the user sees what Noria opened or played.
async function showTab(tabId) {
  try {
    const tab = await chrome.tabs.update(tabId, {active: true});
    const win = await chrome.windows.get(tab.windowId);
    await chrome.windows.update(tab.windowId, win.state === "minimized" ? {state: "normal", focused: true} : {focused: true});
  } catch (error) {
    log("could not show the window:", String(error && error.message || error));
  }
}

function waitForLoad(tabId, timeout) {
  return new Promise((resolve) => {
    const finish = () => { chrome.tabs.onUpdated.removeListener(listener); clearTimeout(timer); resolve(); };
    const listener = (id, info) => { if (id === tabId && info.status === "complete") finish(); };
    chrome.tabs.onUpdated.addListener(listener);
    const timer = setTimeout(finish, timeout || 15000);
  });
}

async function openAndRead(tabId, url) {
  await chrome.tabs.update(tabId, {url, active: true});
  await waitForLoad(tabId);
  const [injection] = await chrome.scripting.executeScript({target: {tabId}, world: "MAIN", func: readVideos});
  return injection && injection.result ? injection.result : {videos: [], channels: []};
}

// "Play the latest X": find X's channel from a normal search and read the upload ages on its Videos
// tab; with no clear channel, search sorted by upload date and keep the videos whose title or channel
// fits X. Either way the youngest upload is played, so the page's order is never trusted on its own.
async function playLatest(best, query) {
  const words = significant(query);
  if (!words.length) return {error: "no_result", count: 0};
  let tab = best ? best.tab : null;
  if (!tab) {
    tab = await chrome.tabs.create({url: "https://www.youtube.com/", active: true});
    await waitForLoad(tab.id);
  }
  const found = await openAndRead(tab.id, searchUrl(query, false));
  const channel = pickChannel(found, words);
  let pool = [], source = "upload_date";
  if (channel) {
    const base = channel.href.replace(/\/(videos|featured|shorts|streams)\/?$/, "");
    const page = await openAndRead(tab.id, new URL(base + "/videos", "https://www.youtube.com").href);
    pool = page.videos.map((video) => ({...video, channel: video.channel || channel.name}));
    source = "channel";
  }
  if (!pool.some((video) => video.seconds !== null)) {
    const sorted = await openAndRead(tab.id, searchUrl(query, true));
    pool = sorted.videos.filter((video) => fits(video, words));
    source = "upload_date";
  }
  const dated = pool.filter((video) => video.seconds !== null);
  if (!dated.length) return {error: pool.length ? "no_age" : "no_result", count: pool.length};
  const newest = dated.reduce((a, b) => (b.seconds < a.seconds ? b : a));
  await chrome.tabs.update(tab.id, {url: "https://www.youtube.com/watch?v=" + newest.id});
  await showTab(tab.id);
  return {done: "play_latest", query: String(query).slice(0, 300), title: newest.title, channel: newest.channel,
          age: newest.age, age_seconds: newest.seconds, source};
}

function significant(text) {
  const skip = new Set(["the", "a", "an", "of", "on", "by", "from", "video", "videos", "episode", "new", "youtube"]);
  return String(text).toLowerCase().split(/[^\p{L}\p{N}]+/u).filter((word) => word && !skip.has(word));
}

function fits(video, words) {
  const text = (video.title + " " + video.channel).toLowerCase();
  return words.every((word) => text.includes(word));
}

// A channel whose whole name is made of words the user said ("Sidemen" for "sidemen sunday"): a channel
// card in the results, or the channel of at least two of the top videos.
function pickChannel(found, words) {
  const named = (name) => {
    const parts = significant(String(name).replace(/^@/, ""));
    return parts.length > 0 && parts.every((part) => words.includes(part));
  };
  const card = found.channels.find((channel) => named(channel.name));
  if (card) return card;
  const counts = new Map();
  for (const video of found.videos.slice(0, 8)) {
    if (video.channelHref && named(video.channel)) {
      const entry = counts.get(video.channelHref) || {name: video.channel, href: video.channelHref, count: 0};
      entry.count += 1;
      counts.set(video.channelHref, entry);
    }
  }
  const top = [...counts.values()].sort((a, b) => b.count - a.count)[0];
  return top && top.count >= 2 ? top : null;
}

async function youtube(action, args) {
  if (!ACTIONS.has(action)) throw new Error("unknown action");
  const best = await newestYouTubeTab();
  if (action === "play_latest") return playLatest(best, args.query || "");
  if (action === "search") {
    const url = searchUrl(args.query || "");
    const tab = best ? await chrome.tabs.update(best.tab.id, {url, active: true}) : await chrome.tabs.create({url});
    await showTab(tab.id);
    return {done: "search", query: String(args.query || "").slice(0, 300)};
  }
  if (!best) return {error: "no_tab"};
  const [injection] = await chrome.scripting.executeScript({
    target: {tabId: best.tab.id}, world: "MAIN", func: pageCommand, args: [action, args],
  });
  const result = injection ? injection.result : null;
  if (action === "play_result" && result && !result.error) await showTab(best.tab.id);  // A video the user asked for.
  if (result && result.fullscreen === "window") {
    // The page may not enter fullscreen without a click; fill the screen with the window instead.
    await chrome.windows.update(best.tab.windowId, {state: "fullscreen"});
  } else if (result && result.fullscreen === "window-off") {
    const win = await chrome.windows.get(best.tab.windowId);
    if (win.state === "fullscreen") await chrome.windows.update(best.tab.windowId, {state: "maximized"});
  }
  return result || {error: "no_result"};
}

// -- ordinary web pages ----------------------------------------------------------------------------------

async function frontTab() {
  const [tab] = await chrome.tabs.query({active: true, lastFocusedWindow: true});
  return tab || null;
}

async function web(action, args) {
  if (!WEB_ACTIONS.has(action)) throw new Error("unknown action");
  let tab = await frontTab();
  if (action === "search") {
    // The browser's own default search engine, in a new tab: the user's choice, not Noria's.
    const query = String(args.query || "").replace(/[\u0000-\u001f\u007f]/g, " ").trim().slice(0, 300);
    if (!query) return {error: "bad_query"};
    tab = await chrome.tabs.create({active: true});
    await chrome.search.query({text: query, tabId: tab.id});
    await waitForLoad(tab.id);
    await showTab(tab.id);
    const now = await chrome.tabs.get(tab.id);
    return {done: "search", query, url: String(now.url || "").slice(0, 500), title: String(now.title || "").slice(0, MAX_TEXT)};
  }
  if (action === "navigate") {
    const url = String(args.url || "");
    if (!/^https?:\/\//i.test(url)) return {error: "bad_url"};
    if (tab && !/^(chrome|brave|edge|about|devtools):/i.test(tab.url || "") ) await chrome.tabs.update(tab.id, {url});
    else tab = await chrome.tabs.create({url, active: true});
    await waitForLoad(tab.id);
    await showTab(tab.id);
    const now = await chrome.tabs.get(tab.id);
    return {done: "navigate", url: String(now.url || url).slice(0, 500), title: String(now.title || "").slice(0, MAX_TEXT)};
  }
  if (!tab || !/^https?:\/\//i.test(tab.url || "")) return {error: "no_page"};
  const before = tab.url;
  const [injection] = await chrome.scripting.executeScript({
    target: {tabId: tab.id}, world: "ISOLATED", func: pageAction, args: [action, args],
  });
  const result = injection ? injection.result : null;
  if (result && result.clicked) {
    // The click runs just after the script returned; wait for a new address (a full load or in-page routing).
    let now = await chrome.tabs.get(tab.id);
    for (let i = 0; i < 32 && (now.url === before || now.status !== "complete"); i++) {
      await new Promise((done) => setTimeout(done, 250));
      now = await chrome.tabs.get(tab.id);
    }
    if (now.url !== before) {
      await new Promise((done) => setTimeout(done, 600));  // The new page's title settles.
      now = await chrome.tabs.get(tab.id);
      result.url = String(now.url || "").slice(0, 500);
      result.title = String(now.title || "").slice(0, MAX_TEXT);
    }
    delete result.clicked;
  }
  return result || {error: "no_result"};
}

// Runs in the page (isolated world). Names of links, buttons, fields and headings only: never what a field
// holds. Sensitive fields (passwords, cards, codes, bank details) are never filled, here as in Noria's policy.
async function pageAction(action, args) {
  const LIMIT = 120, MAX = 150;
  const text = (value) => String(value == null ? "" : value).replace(/[\u0000-\u001f\u007f]/g, " ").replace(/\s+/g, " ").trim().slice(0, LIMIT);
  const sleep = (ms) => new Promise((done) => setTimeout(done, ms));
  const visible = (el) => {
    if (!el || !el.getClientRects().length) return false;
    const style = getComputedStyle(el);
    return style.visibility !== "hidden" && style.display !== "none";
  };
  const SENSITIVE = /pass(word|code)?|pwd|card|cc-|cvv|cvc|csc|security.?code|otp|one.?time|verification.?code|2fa|iban|swift|routing|account.?(number|no)|sort.?code|bank|\bpin\b|ssn|social.?security|expir/i;
  const sensitive = (el) => {
    if (!el || !/^(INPUT|TEXTAREA|SELECT)$/.test(el.tagName)) return false;
    const type = (el.getAttribute("type") || "").toLowerCase();
    if (type === "password") return true;
    const hints = [el.getAttribute("autocomplete"), el.name, el.id, el.getAttribute("aria-label"),
                   el.getAttribute("placeholder"), labelOf(el)].join(" ");
    return /^(cc-|one-time-code|current-password|new-password)/i.test(el.getAttribute("autocomplete") || "") ||
      SENSITIVE.test(hints);
  };
  function labelOf(el) {
    if (el.labels && el.labels.length) return text(el.labels[0].textContent);
    const by = el.getAttribute("aria-labelledby");
    if (by) return text(by.split(/\s+/).map((id) => (document.getElementById(id) || {}).textContent || "").join(" "));
    return "";
  }
  const nameOf = (el) => {
    const tag = el.tagName;
    if (/^(INPUT|TEXTAREA|SELECT)$/.test(tag)) {
      const type = (el.getAttribute("type") || "").toLowerCase();
      if (/^(submit|button|reset)$/.test(type)) return text(el.value || el.getAttribute("aria-label"));  // a button's caption
      return text(el.getAttribute("aria-label") || labelOf(el) || el.getAttribute("placeholder") || el.name || el.id);
    }
    return text(el.getAttribute("aria-label") || el.innerText || el.getAttribute("title") || el.getAttribute("alt"));
  };
  const roleOf = (el) => {
    const tag = el.tagName, role = el.getAttribute("role");
    if (/^H[1-3]$/.test(tag)) return "heading";
    if (tag === "A") return "link";
    if (tag === "SELECT") return "select";
    if (tag === "TEXTAREA") return "field";
    if (tag === "INPUT") {
      const type = (el.getAttribute("type") || "text").toLowerCase();
      if (/^(submit|button|reset|image)$/.test(type)) return "button";
      if (/^(checkbox|radio)$/.test(type)) return type;
      if (/^(hidden|file)$/.test(type)) return "";
      return "field";
    }
    if (tag === "BUTTON" || role === "button") return "button";
    if (role === "link") return "link";
    if (role === "textbox" || role === "searchbox" || role === "combobox" || el.isContentEditable) return "field";
    return "";
  };
  // Every match in the page, open shadow roots included (YouTube and other component sites put controls there).
  const deepAll = (selector) => {
    const out = [];
    const walk = (root) => {
      out.push(...root.querySelectorAll(selector));
      for (const el of root.querySelectorAll("*")) if (el.shadowRoot) walk(el.shadowRoot);
    };
    walk(document);
    return out;
  };
  const byNoriaId = (id) => deepAll('[data-noria-id="' + String(id).replace(/[^0-9]/g, "") + '"]')[0] || null;
  const inView = (el) => {
    const r = el.getBoundingClientRect();
    return r.bottom > 0 && r.right > 0 && r.top < innerHeight && r.left < innerWidth;
  };
  // All named elements, then at most MAX of them: those naming what was asked for first, then those on screen,
  // each in page order. A long page (a YouTube watch page) no longer hides its own controls past the cap.
  const collect = (want) => {
    const out = [], seen = new Set(), SCAN = 3000;
    const nodes = deepAll('a[href], button, input, textarea, select, [role=button], [role=link], ' +
                          '[role=textbox], [role=searchbox], [role=combobox], h1, h2, h3');
    for (const el of nodes) {
      if (out.length >= SCAN) break;
      const role = roleOf(el);
      if (!role || !visible(el) || el.closest("[aria-hidden=true]")) continue;
      const name = nameOf(el);
      if (!name || seen.has(role + name)) continue;
      seen.add(role + name);
      if (!el.dataset.noriaId) el.dataset.noriaId = String(Math.random()).slice(2, 10);
      const row = {id: el.dataset.noriaId, role, name};
      if (role === "field") { row.sensitive = sensitive(el); row.type = (el.getAttribute("type") || el.tagName).toLowerCase(); }
      if (role === "link") {
        try { const url = new URL(el.href, location.href); row.href = (url.host + url.pathname).slice(0, 120); } catch (e) {}
      }
      row.rank = (want && name.toLowerCase().includes(want) ? 0 : 2) + (inView(el) ? 0 : 1);
      out.push(row);
    }
    out.sort((a, b) => a.rank - b.rank);  // Stable: page order within each rank.
    return out.slice(0, MAX).map(({rank, ...row}) => row);
  };
  const page = () => {
    const words = (location.host + location.pathname + " " + document.title).toLowerCase();
    const cardFields = [...document.querySelectorAll("input")].some((el) => visible(el) && sensitive(el) &&
      /card|cc-|cvv|cvc|iban|account/i.test([el.getAttribute("autocomplete"), el.name, el.id, el.getAttribute("placeholder")].join(" ")));
    return {url: location.href.slice(0, 500), title: text(document.title),
            payment: cardFields || /checkout|payment|\bpay\b|billing|\bbank|netbanking|banking|wallet/.test(words)};
  };
  const findTarget = async () => {
    const want = text(args.target).toLowerCase();
    for (let i = 0; i < 20; i++) {
      const byId = args.id ? byNoriaId(args.id) : null;
      if (byId) return byId;
      const rows = collect(want);
      const exact = rows.find((row) => row.name.toLowerCase() === want);
      const loose = exact || rows.find((row) => want && row.name.toLowerCase().includes(want));
      if (loose) return byNoriaId(loose.id);
      await sleep(250);
    }
    return null;
  };

  if (action === "read_page") {
    const want = text(args.wait).toLowerCase();
    let rows = collect(want);
    for (let i = 0; i < 8 && rows.filter((row) => row.role !== "heading").length < 3; i++) {  // Pages render late.
      await sleep(250);
      rows = collect(want);
    }
    if (want) {
      for (let i = 0; i < 16 && !rows.some((row) => row.name.toLowerCase().includes(want)); i++) {
        await sleep(250);
        rows = collect(want);
      }
    }
    return {done: "read_page", ...page(), elements: rows, truncated: rows.length >= MAX};
  }
  if (action === "scroll_page") {
    const before = window.scrollY;
    const step = Math.round(window.innerHeight * 0.85) * (args.direction === "up" ? -1 : 1);
    window.scrollBy({top: step, behavior: "instant"});
    await sleep(150);
    return {done: "scroll_page", direction: args.direction === "up" ? "up" : "down", moved: window.scrollY !== before};
  }
  const target = await findTarget();
  if (!target) return {error: "not_found"};
  const name = nameOf(target), role = roleOf(target);
  if (action === "click_page") {
    target.scrollIntoView({block: "center"});
    // Clicked after this script returns: a link that leaves the page would otherwise end the script first.
    setTimeout(() => target.click(), 30);
    return {done: "click_page", name, role, clicked: true};
  }
  if (action === "fill_page") {
    if (role !== "field") return {error: "not_a_field", name};
    if (sensitive(target) || page().payment) return {error: "sensitive", name};
    const value = String(args.text || "").slice(0, 500);
    target.focus();
    if (target.isContentEditable) {
      target.textContent = value;
    } else {
      const setter = Object.getOwnPropertyDescriptor(Object.getPrototypeOf(target), "value").set;
      setter.call(target, value);
    }
    target.dispatchEvent(new Event("input", {bubbles: true}));
    target.dispatchEvent(new Event("change", {bubbles: true}));
    const now = target.isContentEditable ? target.textContent : target.value;
    return {done: "fill_page", name, matches: now === value};
  }
  return {error: "unknown action"};
}

// Runs inside a YouTube results or channel page: the videos listed, with their upload age. Self-contained:
// it cannot use anything defined outside this function.
async function readVideos() {
  const LIMIT = 200;
  const text = (value) => String(value == null ? "" : value).replace(/[\u0000-\u001f\u007f]/g, " ").trim().slice(0, LIMIT);
  const sleep = (ms) => new Promise((done) => setTimeout(done, ms));
  const UNITS = {second: 1, minute: 60, hour: 3600, day: 86400, week: 604800, month: 2592000, year: 31536000};
  const header = document.querySelector("ytd-channel-name#channel-name #text, yt-dynamic-text-view-model h1, " +
                                        "#channel-header #channel-name");
  const pageChannel = text(header ? header.textContent : "");
  const read = () => {
    const videos = [], seen = new Set();
    for (const link of document.querySelectorAll('a[href*="/watch?v="]')) {
      const id = ((link.getAttribute("href") || "").match(/[?&]v=([\w-]{11})/) || [])[1];
      if (!id || seen.has(id)) continue;
      const box = link.closest("ytd-video-renderer, ytd-rich-item-renderer, ytd-grid-video-renderer, " +
                               "yt-lockup-view-model, ytd-compact-video-renderer");
      if (!box || box.closest("ytd-reel-shelf-renderer, ytd-rich-shelf-renderer")) continue;  // Shorts shelves
      const titleNode = box.querySelector("#video-title, a#video-title-link, h3 a, h3");
      const title = text((titleNode && (titleNode.getAttribute("title") || titleNode.textContent)) ||
                         link.getAttribute("title"));
      if (!title) continue;
      const age = (box.innerText.match(/(?:streamed\s+)?\d+\s+(?:second|minute|hour|day|week|month|year)s?\s+ago/i) || [""])[0];
      const unit = age.match(/(\d+)\s+(second|minute|hour|day|week|month|year)/i);
      const channelLink = box.querySelector('a[href^="/@"], a[href^="/channel/"], a[href^="/c/"], a[href^="/user/"]');
      seen.add(id);
      videos.push({id, title, age: text(age), seconds: unit ? Number(unit[1]) * UNITS[unit[2].toLowerCase()] : null,
                   channel: text(channelLink ? channelLink.textContent : pageChannel),
                   channelHref: channelLink ? channelLink.getAttribute("href") : ""});
    }
    const channels = [...document.querySelectorAll("ytd-channel-renderer")].map((card) => {
      const link = card.querySelector('a[href^="/@"], a[href^="/channel/"], a[href^="/c/"], a[href^="/user/"]');
      const name = card.querySelector("#channel-title #text, #channel-title, ytd-channel-name #text");
      return {name: text(name ? name.textContent : ""), href: link ? link.getAttribute("href") : ""};
    }).filter((channel) => channel.name && channel.href);
    return {videos: videos.slice(0, 30), channels: channels.slice(0, 5)};
  };
  let found = read();
  for (let i = 0; i < 30 && !found.videos.length; i++) {  // Results render a moment after loading.
    await sleep(250);
    found = read();
  }
  return found;
}

// Runs inside the YouTube page (MAIN world) and uses the page's own player API.
// Self-contained: it cannot use anything defined outside this function.
async function pageCommand(action, args) {
  const LIMIT = 200;
  const text = (value) => String(value == null ? "" : value).replace(/[\u0000-\u001f\u007f]/g, " ").slice(0, LIMIT);
  const sleep = (ms) => new Promise((done) => setTimeout(done, ms));
  const player = document.getElementById("movie_player");
  const video = document.querySelector("video.html5-main-video") || document.querySelector("video");
  const has = (name) => player && typeof player[name] === "function";
  const QUALITY = {tiny: "144p", small: "240p", medium: "360p", large: "480p", hd720: "720p",
                   hd1080: "1080p", hd1440: "1440p", hd2160: "2160p", highres: "4320p"};
  const now = () => {
    const data = has("getVideoData") ? player.getVideoData() : {};
    const state = has("getPlayerState") ? player.getPlayerState() : (video && !video.paused ? 1 : 2);
    return {
      title: text(data.title || document.title.replace(/ - YouTube$/, "")),
      channel: text(data.author),
      position: Math.round(has("getCurrentTime") ? player.getCurrentTime() : (video ? video.currentTime : 0)),
      duration: Math.round(has("getDuration") ? player.getDuration() : (video ? video.duration || 0 : 0)),
      playing: state === 1,
    };
  };
  const visible = (el) => el && el.offsetParent !== null && getComputedStyle(el).visibility !== "hidden";

  if (action === "now_playing") {
    if (!player && !video) return {error: "no_video"};
    return {done: "now_playing", ...now()};
  }
  if (action === "play_result") {
    const n = Math.max(1, Math.min(20, Number(args.n) || 1));
    let links = [];
    for (let i = 0; i < 25 && links.length < n; i++) {  // Results render a moment after loading.
      links = [...document.querySelectorAll("ytd-search ytd-video-renderer a#video-title")]
        .filter((a) => (a.getAttribute("href") || "").startsWith("/watch"));
      if (links.length < n) await sleep(200);
    }
    if (!location.pathname.startsWith("/results")) return {error: "not_results"};
    if (links.length < n) return {error: "no_result", count: links.length};
    const link = links[n - 1];
    const title = text(link.getAttribute("title") || link.textContent.trim());
    location.assign(new URL(link.getAttribute("href"), location.origin).href);  // Same origin only.
    return {done: "play_result", n, title};
  }
  if (action === "skip_ad") {
    const button = [...document.querySelectorAll(
      ".ytp-skip-ad-button, .ytp-ad-skip-button, .ytp-ad-skip-button-modern")].find(visible);
    if (!button) return {error: "no_skip_button"};
    button.click();
    return {done: "skip_ad"};
  }
  if (!player && !video) return {error: "no_video"};
  switch (action) {
    case "play":
      has("playVideo") ? player.playVideo() : await video.play();
      return {done: "play", ...now()};
    case "pause":
      has("pauseVideo") ? player.pauseVideo() : video.pause();
      return {done: "pause", ...now()};
    case "seek": {
      const duration = has("getDuration") ? player.getDuration() : video.duration;
      const current = has("getCurrentTime") ? player.getCurrentTime() : video.currentTime;
      let target = current;
      if (typeof args.by === "number") target = current + args.by;
      else if (typeof args.to === "number") target = args.to;
      else if (typeof args.percent === "number") target = duration * args.percent / 100;
      target = Math.max(0, Math.min(duration ? duration - 1 : target, target));
      has("seekTo") ? player.seekTo(target, true) : (video.currentTime = target);
      return {done: "seek", ...now(), position: Math.round(target)};
    }
    case "next":
      if (!has("nextVideo")) return {error: "unsupported"};
      player.nextVideo();
      return {done: "next"};
    case "previous":
      if (has("previousVideo")) player.previousVideo(); else history.back();
      return {done: "previous"};
    case "fullscreen": {
      const on = args.on !== false;
      if (!on) {
        if (document.fullscreenElement) await document.exitFullscreen().catch(() => {});
        return {done: "fullscreen", on: false, fullscreen: "window-off"};
      }
      if (document.fullscreenElement) return {done: "fullscreen", on: true};
      const button = document.querySelector(".ytp-fullscreen-button");
      if (button) button.click();
      await sleep(400);
      // Browsers only allow page fullscreen after a real click; otherwise fill the screen with the window.
      return {done: "fullscreen", on: true, fullscreen: document.fullscreenElement ? "page" : "window"};
    }
    case "captions": {
      const button = document.querySelector(".ytp-subtitles-button");
      if (!visible(button)) return {error: "no_captions"};
      const on = args.on !== false;
      if ((button.getAttribute("aria-pressed") === "true") !== on) button.click();
      return {done: "captions", on};
    }
    case "speed": {
      const rates = has("getAvailablePlaybackRates") ? player.getAvailablePlaybackRates() : [0.25, 0.5, 0.75, 1, 1.25, 1.5, 1.75, 2];
      const wanted = Number(args.rate);
      if (!rates.includes(wanted)) return {error: "unsupported_speed", available: rates};
      has("setPlaybackRate") ? player.setPlaybackRate(wanted) : (video.playbackRate = wanted);
      return {done: "speed", rate: wanted};
    }
    case "quality": {
      if (!has("getAvailableQualityLevels")) return {error: "unsupported"};
      const levels = player.getAvailableQualityLevels().filter((q) => q !== "auto");
      const labels = levels.map((q) => QUALITY[q] || q);
      const wanted = String(args.quality || "").toLowerCase().replace(/\s+/g, "");
      if (wanted === "auto") {
        if (has("setPlaybackQualityRange")) player.setPlaybackQualityRange("auto", "auto");
        return {done: "quality", quality: "auto", available: labels};
      }
      const level = levels.find((q) => (QUALITY[q] || q) === wanted);
      if (!level) return {error: "quality_unavailable", available: labels};
      if (has("setPlaybackQualityRange")) player.setPlaybackQualityRange(level, level);
      else if (has("setPlaybackQuality")) player.setPlaybackQuality(level);
      await sleep(300);
      const current = has("getPlaybackQuality") ? player.getPlaybackQuality() : level;
      return {done: "quality", quality: QUALITY[current] || current, requested: wanted, available: labels};
    }
    case "volume": {
      const level = Math.max(0, Math.min(100, Math.round(Number(args.level))));
      if (Number.isNaN(level)) return {error: "bad_level"};
      if (has("setVolume")) { player.setVolume(level); if (level > 0 && player.isMuted()) player.unMute(); }
      else { video.volume = level / 100; video.muted = level === 0; }
      return {done: "volume", level};
    }
    case "like":
    case "dislike": {
      // The page's own Like / Dislike toggle buttons; on: true sets it, false clears it.
      // YouTube renders several copies (live: three, the first hidden): use the one on screen.
      const pick = (name) => [...document.querySelectorAll(name + " button, #segmented-" + name.replace("-view-model", "") +
                                                           " button, ytd-toggle-button-renderer#" + name + " button")]
        .find(visible) || null;
      const button = action === "like" ? pick("like-button-view-model") : pick("dislike-button-view-model");
      if (!button) return {error: "unsupported"};
      const on = args.on !== false;
      if ((button.getAttribute("aria-pressed") === "true") !== on) button.click();
      await sleep(300);
      return {done: action, on: button.getAttribute("aria-pressed") === "true"};
    }
    case "mute": {
      const on = args.on !== false;
      if (has("mute")) { on ? player.mute() : player.unMute(); } else { video.muted = on; }
      return {done: "mute", on};
    }
  }
  return {error: "unknown action"};
}
