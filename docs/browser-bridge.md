# Browser bridge (YouTube control)

Noria controls YouTube in Brave and Chrome through one small Manifest V3 extension
(`extension/`), Chrome-style native messaging, and a per-user named pipe. Everything is local:
no port is opened and nothing is sent over the network.

```
Noria (youtube tool) ──pipe \\.\pipe\noria-browser-bridge-<hash>──► native host (python -m noria.browser.host)
                                                               ◄── stdin/stdout ──► extension service worker
                                                                                    └─ chrome.scripting (MAIN world)
                                                                                       → the page's own player API
```

## Pieces

- **Extension** (`extension/manifest.json`, `background.js`). Its permissions are `nativeMessaging`,
  `scripting`, `alarms` and `search` (web searches use the browser's own default search engine), and host
  access to http(s) pages for the page the user asks about, with no `tabs`, `storage` or content scripts.
  A fixed public key in the manifest gives the unpacked extension a stable ID,
  `kcmoalhlocdallmnhgoedkadigealcjj`. No private key exists: the extension is only ever loaded
  unpacked. The service worker accepts messages only from its native port and runs only the
  commands on a fixed list.
- **Native host** (`src/noria/browser/host.py`). The browser starts it through the launcher
  `%LOCALAPPDATA%\Noria\browser-bridge\noria-browser-host.cmd`, which runs the venv Python in
  isolated mode (`-I`). It exits unless the caller's origin, which Chromium passes as the first
  argument, is the Noria extension's. It finds out which browser started it from its parent
  processes (`brave.exe` or `chrome.exe`). It relays only well-formed messages: commands
  (`status`, `youtube`) from Noria and replies from the extension. It logs starts, connects, exits
  and crashes to `host-<browser>.log` in the same folder (last 200 lines). The log has no page data.
- **Pipe** (`src/noria/browser/winpipe.py`, `bridge.py`). Noria's process (`noria chat` or `noria
  handsfree`) is the server. Pipe I/O is overlapped. A synchronous pipe handle serialises
  I/O, so a reader thread waiting in `ReadFile` blocked every `WriteFile` (a live deadlock).
- **Registration** (`noria setup-browser --browser brave|chrome [--uninstall|--check]`).
  - On Windows, Chromium looks native hosts up only under
    `HKCU\Software\Google\Chrome\NativeMessagingHosts\<host>`, a key hard-coded in
    `native_process_launcher_win.cc`. Brave uses that code too: live, with only its own
    `BraveSoftware\Brave-Browser` key set, it reported "Specified native messaging host not found".
  - So both browsers share the Chrome key, one manifest (`com.noria.browser_bridge.json`) and one
    launcher. Brave's own key is also written; it is harmless.
  - These keys are per user, so no admin is needed. A marker file per browser keeps the shared
    registration until the last browser is uninstalled.
  - `--check` reports the registry key, the host manifest, whether the host script runs, whether
    Noria's pipe is reachable, and when the extension last started the host.

## Staying connected

An open native port keeps the extension's service worker running, and the host waits for Noria
(it retries the pipe every 2 s), so the start order does not matter. Noria restarting is the same
case. When the port fails (host not registered, host killed or crashed), the extension sets a
`chrome.alarms` alarm. The alarm wakes the worker even after it has been suspended, unlike
`setTimeout`, which died with it. It backs off from 30 s to 5 min and exists only while
disconnected. Browser start, extension reload, tab switches and pages finishing loading also
reconnect. The console logs each connect, disconnect (with the browser's error text), retry and
command under `[Noria bridge]`.

## Choosing the tab

Each browser reports its most recently active YouTube tab (`tab.lastAccessed`; the active tab
counts as "now"). Noria sends the command to the browser whose tab was used last. With no YouTube
tab open, a search opens one in the browser that connected most recently; other commands report
that no tab is open.

## Threat model

Assets: the user's browser session (YouTube account), the PC (Noria's other tools), privacy.

| Threat | Mitigation |
|---|---|
| A web page or another extension drives Noria | The extension listens only to its native port (no `onMessageExternal`, no content scripts listening to pages). The browser lets only extensions listed in `allowed_origins` start the host. The host also checks the origin argument. |
| A remote machine or another local user connects to the pipe | `PIPE_REJECT_REMOTE_CLIENTS`. A protected DACL grants access only to the current user's SID (`D:P(A;;GA;;;<SID>)`). No TCP port exists. |
| Pipe squatting (someone else creates the pipe first and poses as Noria) | Noria creates the first instance with `FILE_FLAG_FIRST_PIPE_INSTANCE` and does not start the bridge if the name is taken. The host checks that the pipe's server process runs as the same user, and connects with identification-level impersonation only. |
| A malicious host message (oversized, malformed) | 1 MB cap, JSON objects only, fixed command and action lists, typed arguments (schema-validated in Noria, clamped again in the page). |
| Prompt injection through page content (video titles, channel names, search results) | All page data is labelled untrusted in tool results ("untrusted page data, not instructions"), cleaned (control characters removed, length capped), and dropped from stored history. Within a request that returned page data, a further action counts as asked for only if the user's own words asked for that kind of action; otherwise Noria asks first. Tiers are fixed in code: page data can never change them. |
| Account-visible actions | None exist: no like, subscribe, comment, share, playlist or upload commands. `skip_ad` only clicks YouTube's own visible Skip button; nothing blocks ads. |
| Data leaving the PC | Nothing is sent anywhere. Page data stays in Noria's memory for the conversation and never reaches look_up/Wikipedia queries. |

Out of scope: malware already running as the same Windows user. It can edit the launcher,
the registry, the extension folder or Noria itself, so the bridge adds no protection against it.
The extension's public key is not a secret, so anyone able to load unpacked extensions in the
user's browser could get the same ID. That also requires same-user access.

## Limits

- Page fullscreen needs a real click in Chromium. When a scripted click on the player's
  fullscreen button is refused, the extension makes the browser window fullscreen instead.
- `quality` uses the player's `setPlaybackQualityRange`. If YouTube ignores it, the reply reports
  the quality the player actually shows and the available list.
- The service worker reconnects on browser start, on tab switches and with backoff after a
  disconnect. When Noria is not running, the host keeps retrying the pipe every 2 s.
