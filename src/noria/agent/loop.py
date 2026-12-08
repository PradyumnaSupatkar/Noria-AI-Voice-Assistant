"""The single agent loop: select tools, let the model propose, enforce, run, repeat.

request -> select tool groups -> model proposes call -> schema check -> policy
-> run -> verify -> result to model -> ... -> the model answers in words.
"""

from dataclasses import dataclass, field, replace
from datetime import datetime
import json
import re
from time import perf_counter

from noria.brain.conversation import Conversation
from noria.brain.filtering import AnswerChannelGuard
from noria.brain.ollama import ChatEvent, GenerationSettings, OllamaError, OllamaProtocolError
from noria.tools.knowledge import topic_query

from .confirm import SECOND_STEP_SECONDS, ConfirmationGate, PendingAction, classify_reply
from .context import ToolContext
from .countdown import is_cancel
from .guards import DEFAULT_GUARDS, Guards
from .howto import how_to_answer, is_refusal
from .interpret import Interpretation, already_plain, bare_reference, denied_tool, grounded, interpret, may_be_corrected, own_words, \
    tool_vocabulary, without_denial
from .recency import beyond_model_memory, claims_not_happened
from .policy import CLARIFY, CONFIRM, DENY, Policy
from .prompt import SYSTEM_PROMPT, user_message
from .registry import SAFE, Registry, SchemaError, ToolOutcome, validate_arguments
from .selection import (FILE_HINTS, MAX_VISIBLE_TOOLS, OPENING_TOOLS, TOOL_HINTS, asks_question, direct_command, matched_groups, replay_groups, replay_request,
                        select_tools, selected_groups, speculates, spoken_core, wants_explanation,
                        wants_memory, wants_no_action)

MAX_OPERATIONS = 12
MAX_DECISIONS = 14

_EMOJI = re.compile(
    "[\U0001F000-\U0001FAFF\U00002600-\U000027BF\U0001F1E6-\U0001F1FF\U00002B00-\U00002BFF"
    "\U0000FE0F\U0000200D\U000020E3]")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
_SENTENCE_BREAK = re.compile(r"[.!?]+[\"')\]]*\s+")  # End of a sentence while streaming
# Statuses of operations that actually ran; only these count toward MAX_OPERATIONS.
_EXECUTED = frozenset({"ok", "unverified", "failed", "empty"})

# Past-tense action claims and the tools whose results can back them up. Used
# only to catch a reply that says something happened when no tool did it; it
# never authorizes or blocks an action.
_ACTION_CLAIMS = (
    (re.compile(r"\b(?:opened|launched|started|brought)\b|\b(?:is|are)\s+now\s+open\b", re.I),
     {"launch_app", "window_action", "open_url", "web_search", "youtube", "open_settings"}),
    (re.compile(r"\b(?:typed|wrote|written|entered|pasted)\b|\b(?:text|poem|email|list|draft|note|message)\s+"
                r"(?:is|has\s+been)\s+(?:now\s+)?(?:in|inside|added|inserted)\b", re.I), {"type_text"}),
    (re.compile(r"\b(?:muted|unmuted|lowered|raised|increased|decreased|turned\s+(?:the\s+)?(?:volume|sound|it)|"
                r"set\s+the\s+volume|volume\s+(?:is|has\s+been)\s+(?:now|set|turned))\b|"
                r"\b(?:i|i've|i\s+have|have|has|been|already)\s+(?:(?:already|just|now|been)\s+)*(?:adjusted|reduced|darkened|"
                r"quieted)\b", re.I), {"volume", "brightness", "youtube"}),
    (re.compile(r"\b(?:paused|resumed|skipped)\b", re.I), {"media", "youtube"}),
    (re.compile(r"\b(?:fullscreen|full\s+screen|captions|subtitles|playback\s+speed|quality)\b[^.?!]*"
                r"\b(?:on|off|set|now|changed|turned)\b|\b(?:rewound|fast-forwarded|jumped\s+to|moved\s+the\s+video|"
                r"restarted|replayed)\b",
                re.I), {"youtube"}),
    (re.compile(r"\blocked\b", re.I), {"lock_screen"}),
    (re.compile(r"\b(?:minimi[sz]ed|maximi[sz]ed|restored|focused|switched)\b", re.I), {"window_action", "undo_last"}),
    (re.compile(r"\b(?:undid|undone|reverted|put\s+\w+\s+back)\b", re.I), {"undo_last"}),
    (re.compile(r"\bclosed\b", re.I), {"close_app", "undo_last", "force_quit_app"}),
    (re.compile(r"\b(?:force[- ]quit|killed|terminated|ended)\b", re.I), {"force_quit_app"}),
    (re.compile(r"\b(?:brightness\s+(?:is|has\s+been)\s+(?:now|set|turned)|dimmed|brightened)\b", re.I), {"brightness"}),
    (re.compile(r"\b(?:restarting|shutting\s+down|signing\s+(?:you\s+)?out|signed\s+out|going\s+to\s+sleep|"
                r"put\s+(?:the\s+)?(?:computer|pc)\s+to\s+sleep)\b", re.I), {"power"}),
    (re.compile(r"\bsearched\b", re.I), {"web_search", "youtube"}),
    (re.compile(r"\b(?:remembered|memori[sz]ed|saved|noted|stored|forgotten|forgot|erased)\b|"
                r"\bwill\s+(?:remember|keep\s+in\s+mind)\b|\bi'?ll\s+(?:remember|keep\s+in\s+mind)\b", re.I),
     {"remember", "forget"}),
)
_STATE_CLAIMS = (
    # Device state must come from a live reading this turn, never from earlier turns.
    (re.compile(r"\bbattery\b[^.?!]*\b\d{1,3}\s?(?:%|percent)|\b\d{1,3}\s?(?:%|percent)[^.?!]*\bbattery\b|"
                r"\b(?:is|are|it's)\s+(?:currently\s+|still\s+)?(?:charging|plugged\s+in|on\s+battery)\b|"
                r"\b\d{1,3}\s?(?:%|percent)[^.?!]*\b(?:charging|charged|plugged\s+in)\b", re.I),
     {"get_battery"}),
    (re.compile(r"\bvolume\b[^.?!]*\b(?:is|at|of)\b[^.?!]*\d{1,3}\s?(?:%|percent)|\b(?:sound|audio|volume)\s+is\s+"
                r"(?:currently\s+)?(?:muted|on|off)\b", re.I), {"device_status", "volume"}),
    (re.compile(r"\bbrightness\b[^.?!]*\b(?:is|at|of)\b[^.?!]*\d{1,3}\s?(?:%|percent)", re.I),
     {"device_status", "brightness"}),
    (re.compile(r"\b(?:music|song|track|video|playback|media|something)\b[^.?!]*\b(?:is|are)\s+(?:currently\s+|still\s+)?"
                r"(?:playing|paused|stopped)\b|\bnothing\s+is\s+playing\b|\bnow\s+playing\b", re.I),
     {"device_status", "media", "youtube"}),
    (re.compile(r"\b(?:open\s+windows\s+are|windows\s+(?:that\s+are\s+)?open\s+(?:are|include))\b", re.I),
     {"list_windows"}),
)
# Answer text that is really a tool call written out; it is never spoken.
_TOOL_TEXT = ("<tool_call>", '{"name"', "{ \"name\"")
# Tools whose results are facts for the reply, not actions; their turns skip the claim check.
_KNOWLEDGE_TOOLS = frozenset({"look_up"})
# Tool result keys holding window titles and app names, kept for the look_up privacy guard.
_OBSERVED_KEYS = ("app", "window", "title", "process")
_NUDGE = ("[Noria host: no tool was called for that, so it has not happened. If the user asked for an action, "
          "call the tool now. If you cannot, say plainly that you did not do it.]")
# The same for a question about an effect ("lower volume, better sleep?"): nothing was asked for, so nothing is done.
_QUESTION_NUDGE = ("[Noria host: the user only asked a question. Nothing was changed and nothing should be. Answer the "
                   "question in one or two sentences, without saying that anything was, is being or will be changed.]")
_UNCHANGED = "I haven't changed anything."
# "I'll open Notepad for you" with no tool call: a promise is not an action.
_PROMISE = re.compile(
    r"\b(?:i'?ll|i\s+will|let\s+me|i'?m\s+going\s+to|i\s+am\s+going\s+to|i\s+can(?!['’]t|not)(?:\s+also)?)\b[^.?!]{0,40}?"
    r"\b(?:open|launch|start|type|write|put|mute|unmute|turn|set|lock|close|quit|minimi[sz]e|maximi[sz]e|restore|"
    r"bring|switch|pause|play|resume|skip|search|undo|adjust|raise|lower|reduce|increase|dim|brighten|do\s+that|"
    r"remember|forget|save|note|"
    r"do\s+it)\b|"
    # "Opening Notepad now." with no call is the same empty promise.
    r"^\W*(?:opening|launching|starting|closing|typing|muting|unmuting|locking|pausing|playing|turning|switching|"
    r"minimi[sz]ing|maximi[sz]ing)\b[^.?!]{0,40}(?:\bnow\b|\.{3}|…|\bfor\s+you\b)", re.I)
_DICTATED = re.compile(r"^(?:write|type|dictate|enter|jot\s+down|note\s+down|put\s+down)\s+(?P<text>\S.{2,}?)"
                       r"(?:\s+(?:in|into|on|to)\s+(?:the\s+|my\s+)?[\w .+-]{2,30})?$", re.I)
TOO_LONG = "That's too long for me. Try a shorter request."
_PAST_VERB = {"delete": "deleted", "uninstall": "uninstalled", "unsubscribe": "unsubscribed"}
# A bare "Done." says nothing went wrong; after a turn where no action worked it is never the reply.
_BARE_DONE = re.compile(r"^\W*(?:all\s+)?(?:done|set|finished|complete|completed|there\s+you\s+go)\W*$", re.I)
# A vague promise ("I'll open a note-taking app for you") that the offer round still named no action for:
# ask, never a bare "Okay." (benchmark: "I'd like somewhere to jot down a few thoughts." got "Okay.").
_ASK_WHAT = "What would you like me to do?"
# Short spoken confirmations for host-handled actions (the printed reply stays complete).
_SHORT = {"paused": "Paused.", "played": "Playing.", "resumed": "Resumed.", "muted": "Muted.", "unmuted": "Unmuted.",
          "closed": "Closed.", "opened": "Opened.", "showed": "Done.", "moved": "Moved.", "copied": "Copied.",
          "renamed": "Renamed.", "created": "Created.", "liked": "Liked.", "disliked": "Disliked.",
          "skipped": "Skipped.", "locked": "Locked.", "clicked": "Done.", "pressed": "Done.", "scrolled": "Done.",
          "restarted": "Restarted.", "minimised": "Done.", "minimized": "Done.", "maximised": "Done.",
          "maximized": "Done.", "restored": "Done.", "brought": "Done.", "typed": "Typed.", "searched": "Searching."}


def short_confirmation(reply: str, operations) -> str | None:
    """"Paused." for "Paused the video." when every step worked and the reply is longer than a few words; None
    keeps the full reply (numbers, questions, several different steps, or anything not plainly done)."""
    words = reply.split()
    if len(words) <= 2 or "?" in reply or any(ch.isdigit() for ch in reply):
        return None
    if any(op.status not in {"ok", "unverified", "duplicate"} for op in operations):
        return None
    first = words[0].strip(",.").casefold()
    if first not in _SHORT or " and " in reply.casefold():
        return None
    return _SHORT[first]


def _same_request(earlier: str, now: str) -> bool:
    """The same request again, whatever the punctuation, case or a leading "hey noria" / "please"."""
    def norm(text: str) -> str:
        words = re.findall(r"[a-z0-9']+", text.casefold().replace("\u2019", "'"))
        while words and words[0] in {"hey", "noria", "please", "ok", "okay"}:
            words.pop(0)
        return " ".join(words)
    return bool(norm(earlier)) and norm(earlier) == norm(now)
# "pause", "paws the music", "resume the video", "play it": playback commands that always run a tool.
_PLAY_PAUSE = re.compile(r"^(?:hey\s+)?(?:noria\s+)?(?:please\s+)?(?P<verb>pause|paws|resume|unpause|play)(?:\s+(?:the|my|this))?"
                         r"(?:\s+(?P<what>music|song|video|youtube(?:\s+video)?|it|playback|track|audio|spotify))?"
                         r"(?:\s+please)?$")
# "like this video", "unlike the video", "dislike it", "remove my like".
_LIKE = re.compile(r"^(?:please\s+)?(?P<un>un-?|remove\s+(?:my|the)\s+)?(?P<kind>like|dislike)(?:\s+(?:this|the|it))?"
                   r"(?:\s+(?:video|song|one))?(?:\s+please)?$")
_CLOSE_ALL = re.compile(r"^\W*(?:please\s+)?close\s+(?:all|everything)(?:\s+(?:the\s+)?(?:apps|windows|programs|tabs))?\W*$",
                        re.I)
_CLOSE_APP = re.compile(r"^\W*(?:please\s+)?close\s+(?:all\s+(?:the\s+|of\s+)?|the\s+|my\s+)?(?P<app>[\w .+-]{2,40}?)"
                        r"(?:\s+(?:tabs?|windows?|app|browser))?(?:\s+please)?\W*$", re.I)
_PROMISE_NUDGE = ("[Noria host: you said you would do it, but no tool was called, so nothing happened. If the user "
                  "asked for it, call the tool now with request \"asked\". Otherwise answer without promising an "
                  "action.]")
# The model offered an action itself ("Would you like me to ...?"). The host turns the
# offer into a real pending confirmation instead of letting the model act on it.
_ASKS_PERMISSION = re.compile(r"\b(?:would|do)\s+you\s+(?:like|want)\s+(?:me\s+)?to\b|\bshall\s+i\b|\bshould\s+i\b|"
                              r"\bwant\s+me\s+to\b|\bgo\s+ahead\?|\bproceed\?|\bshall\s+we\b|"
                              r"\b(?:is\s+that|that's|sound|does\s+that\s+sound)\s+(?:ok|okay|alright|all\s+right|good|fine)\?|"
                              r"\b(?:ok|okay)\?\s*$|\bready\?\s*$", re.I)
_OFFER_NOTE = ("[Noria host: the user has not answered your question yet. If it offers one specific action, call "
               "that tool now with request \"unsure\": Noria asks the user and only acts on a yes. If it offers no "
               "specific action, repeat your answer.]")
_QUESTION = re.compile(r"[^.!?]*\?\s*")
# The host's own confirmation phrasing. In a model reply it is a dead question: nothing is pending,
# so a "yes" would get "There's nothing waiting for a yes." (live, after an earlier real one).
_HOST_ASK = re.compile(r"\b(?:please\s+)?(?:say|answer|reply)\s+(?:with\s+)?(?:a\s+)?yes\s+or\s+(?:a\s+)?no\b", re.I)
_HOST_ASK_SENTENCE = re.compile(r"[^.!?]*\b(?:say|answer|reply)\s+(?:with\s+)?(?:a\s+)?yes\s+or\s+(?:a\s+)?no\b"
                                r"[^.!?]*[.!?]*\s*", re.I)
_HOST_ASK_NUDGE = ("[Noria host: you asked the user yourself, but nothing is waiting for their answer, so a yes "
                   "would do nothing. Only Noria asks for a yes. The user asked for this: call the tool now with "
                   "request \"asked\"; Noria asks the user itself when the action needs it.]")


# Whole requests asking what Noria remembers: the host lists the store itself (no model call).
_RECALL_PHRASES = frozenset({
    "what do you remember", "what do you remember about me", "what do you know about me", "what do you know",
    "what do you remember of me", "what have you remembered", "what have you remembered about me",
    "what did you remember", "what did you remember about me", "tell me what you remember",
    "tell me what you know about me", "list memories", "list my memories", "list your memories", "list memory",
    "show memories", "show my memories", "show your memories", "show memory", "show me my memories",
    "show me what you remember", "memory list", "my memories", "memories", "/memory", "memory",
    "what's in your memory", "what is in your memory", "what do you have in memory"})
_LEADING = re.compile(r"^(?:(?:hey|hi|ok|okay)\s+)?(?:noria\s+)?(?:please\s+|can\s+you\s+|could\s+you\s+)*")


def command_words(text: str) -> str:
    """A short request reduced for matching fixed phrases: lower case, no greeting or "please",
    no punctuation except "/" and "'" ("Hey Noria, what do you remember about me?" -> "what do you
    remember about me")."""
    words = " ".join(re.findall(r"[a-z0-9/']+", text.casefold().replace("’", "'")))
    return _LEADING.sub("", words).strip()


# A CLI line typed into chat: "noria memory list", "python -m noria memory forget f2", "--no-memory".
_MEMORY_CLI = re.compile(r"^\s*(?:python\s+-m\s+)?noria\s+memory\s+(?P<action>list|forget|clear)(?:\s+(?P<id>\S+))?"
                         r"(?:\s+--yes)?\s*$", re.I)
_FLAG = re.compile(r"^\s*(?:(?:python\s+-m\s+)?noria\s+(?:chat|voice-chat|handsfree)\s+)?(?P<flags>--[a-z][\w-]*"
                   r"(?:\s+(?:--)?[\w-]+)*)\s*$", re.I)
# A reply recalling something about the user ("I remember that your WiFi password is ...", "you told
# me ..."): its content must be in the memory store (or said in this session), else the host lists the store.
_MEMORY_CLAIM = re.compile(
    r"\b(?:i\s+(?:do\s+|still\s+)?remember|i\s+recall|i\s+(?:have|'ve)\s+(?:it\s+)?(?:saved|stored|noted|remembered)|"
    r"you\s+(?:have\s+|'ve\s+)?(?:told|mentioned\s+to|said\s+to)\s+me|you\s+(?:once\s+)?mentioned|"
    r"from\s+what\s+you\s+(?:told|said)|i\s+know\s+(?:that\s+)?your)\b", re.I)
_CLAIM_FILLER = frozenset("""that the a an is are was were your you you're my i me it its of in on at to for and or
with from so this these those about earlier before once said told mentioned remember recall know saved stored
noted have has had be been also just still do does did""".split())


def memory_claim_words(sentence: str) -> list[str]:
    """Content words a sentence claims to remember ("I remember that your WiFi password is test123"
    -> ["wifi", "password", "test123"]); [] when it claims nothing."""
    match = _MEMORY_CLAIM.search(sentence.replace("’", "'"))
    if not match:
        return []
    tail = sentence[match.end():]
    return [w for w in re.findall(r"[a-z0-9:\\]+", tail.casefold()) if w not in _CLAIM_FILLER and len(w) >= 2]


# Whole requests that are a plain "forget": the most recent memory, or everything (asked first).
_FORGET_PHRASE = {phrase: "last" for phrase in (
    "forget that", "forget it", "forget this", "forget what i just said", "forget what i said", "please forget that",
    "noria forget that", "forget the last thing", "forget that please", "never mind forget that")} | {
    phrase: "all" for phrase in (
        "forget everything", "forget everything you know about me", "forget everything you remember",
        "forget everything you remember about me", "forget all of it", "forget all memories", "clear your memory",
        "please forget everything", "forget everything about me", "wipe your memory")}


def without_host_ask(text: str) -> str:
    """The text without its "Say yes or no." sentences."""
    return " ".join(_HOST_ASK_SENTENCE.sub(" ", text).split())


# Matching a model-written yes/no question to a tool's own phrase ("Put the PC to sleep?" ->
# power sleep, "put the computer to sleep"): content words, crude stems, a few spoken synonyms.
_ASK_STOP = frozenset({"the", "a", "an", "to", "of", "in", "on", "for", "your", "my", "it", "and", "now", "this",
                       "that", "you", "me", "i", "should", "shall", "want", "would", "like", "do", "can", "go"})
_ASK_SYNONYMS = {"pc": "computer", "laptop": "computer", "reboot": "restart", "replay": "restart",
                 "replaying": "restart", "quieter": "down", "louder": "up"}


def _ask_words(text: str) -> list[str]:
    words = re.findall(r"[a-z]+", text.casefold().replace("’", "'"))
    return [_ASK_SYNONYMS.get(w, w) for w in words if w not in _ASK_STOP]


def _says(question: list[str], word: str) -> bool:
    stem = word[:-1] if len(word) > 3 and word.endswith("e") else word
    return any(q == word or (len(stem) >= 3 and q.startswith(stem)) for q in question)


def _unsaid(text: str, spoken: str) -> str:
    """The part of ``text`` not already spoken (the streamed start of the same reply)."""
    said, text = " ".join(spoken.split()), " ".join(text.split())
    if not said:
        return text
    if text.startswith(said):
        return text[len(said):].strip()
    return " ".join(s for s in _SENTENCE_END.split(text) if s.strip() and s.strip() not in said)
# "I cannot jump to a specific time as that is not a function available to me" for a command a
# shown tool can do (live: "jump to one minute thirty", 0 tools): a capability denial, nudged once.
_DENIAL = re.compile(
    r"\bi\s+(?:cannot|can't|can\s+not|am\s+unable\s+to|am\s+not\s+able\s+to|"
    r"(?:do\s+not|don't)\s+have\s+(?:the\s+)?(?:ability|capability|a\s+(?:tool|function|way)|access))\b|"
    r"\bi'm\s+(?:unable|not\s+able)\s+to\b|"
    r"\bnot\s+(?:a\s+)?(?:function|tool|feature|capability)\s+(?:that\s+is\s+|that's\s+)?available\b|"
    r"\b(?:function|tool|feature|capability)\s+(?:is\s+)?not\s+available\b|"
    r"\bno\s+(?:tool|function)\s+(?:is\s+)?(?:available|for\s+(?:that|this))\b|"
    r"\b(?:available\s+)?(?:tools?|functions?)\s+(?:do\s+not|don't|does\s+not|doesn't|cannot|can't)\s+"
    r"(?:support|allow|let\s+me|provide)\b|\bnot\s+supported\s+by\s+(?:the\s+|my\s+)?(?:available\s+)?tools?\b|"
    r"\bno\s+(?:available\s+)?(?:tool|function|way)\s+(?:to|that)\b", re.I)


# A claim about the toolset itself ("the available tools do not support scrolling"), rejected when a
# tool for it exists; a plain limitation ("I can't mute that app on its own") is left as said.
_NO_TOOL_CLAIM = re.compile(
    r"\b(?:available\s+)?(?:tools?|functions?)\s+(?:do\s+not|don't|does\s+not|doesn't|cannot|can't)\s+"
    r"(?:support|allow|let\s+me|provide)\b|\bnot\s+supported\s+by\s+(?:the\s+|my\s+)?(?:available\s+)?tools?\b|"
    r"\bno\s+(?:available\s+)?(?:tool|function)\s+(?:to|that|for|is\s+available)\b|"
    r"\bno\s+(?:scrolling|clicking|typing)\s+(?:action|tool|function)\b", re.I)


def _denial_nudge(tools: list[str]) -> str:
    return (f"[Noria host: you do have a tool for this: {', '.join(tools)}. If it does what the user asked, call "
            "it now with request \"asked\". If it really cannot, say plainly which part you could not do.]")


def statement_part(text: str) -> str:
    """The reply without its questions ("Spotify is popular. Want me to open it?" -> "Spotify is popular.")."""
    return " ".join(_QUESTION.sub(" ", text).split())


def without_unbacked_claims(text: str, succeeded: set[str]) -> str:
    """The text without sentences claiming an action no tool of this request performed, e.g. an
    earlier turn's "I have typed 'this is a test' into Notepad" recapped as if it were new. A question
    claims nothing ("Would you like me to open VS Code to get started?" stays)."""
    kept = [s for s in _SENTENCE_END.split(" ".join(text.split()))
            if s and (s.rstrip().endswith("?") or not unsupported_claim(s, succeeded))]
    return " ".join(kept)


def _names_request(raw_args) -> bool:
    if isinstance(raw_args, str):
        try:
            raw_args = json.loads(raw_args) if raw_args.strip() else {}
        except ValueError:
            return True  # Malformed: the schema check reports it.
    return not isinstance(raw_args, dict) or raw_args.get("request") not in (None, "")


def _with_request(raw_args, value: str):
    """Model arguments with request set to ``value``."""
    if isinstance(raw_args, str):
        try:
            raw_args = json.loads(raw_args) if raw_args.strip() else {}
        except ValueError:
            return raw_args  # Left for the schema check to report.
    if not isinstance(raw_args, dict):
        return raw_args
    return {**raw_args, "request": value}


def _with_unsure(raw_args):
    """Model arguments with request forced to "unsure" (an offer is never a direct request)."""
    if isinstance(raw_args, str):
        try:
            raw_args = json.loads(raw_args) if raw_args.strip() else {}
        except ValueError:
            return raw_args  # Left for the schema check to report.
    if not isinstance(raw_args, dict):
        return raw_args
    return {**raw_args, "request": "unsure"}
# Citing a source that was never consulted is a false claim too.
_WIKI_CLAIM = re.compile(r"\b(?:according\s+to|from|on)\s+wikipedia\b,?\s*|\bwikipedia\s+(?:says|states|reports|lists)"
                         r"\b(?:\s+that)?,?\s*", re.I)
_WIKI_NUDGE = ("[Noria host: you did not call look_up, so you have not checked Wikipedia. Call look_up now and answer "
               "from its result, or answer without mentioning Wikipedia.]")


def _recent_nudge(now: datetime) -> str:
    return (f"[Noria host: today is {now:%A} {now.day} {now:%B %Y}. This is about something after your training data, "
            "and it may well have happened already. Call look_up now with a short query and answer from its result.]")


_UI_NUDGE = ("[Noria host: the user also asked you to {}, and it is not done yet. Call the tool for it now (the "
             "host still asks the user when needed), or say plainly why not.]")
_READ_NUDGE = ("[Noria host: you have not read the window, so you cannot know what it shows. Call read_window now "
               "and answer only from its result.]")
# Questions about what is on the screen or in a window ("what's on my screen", "what does this
# window say", "what buttons are there", "what can you see in Notepad").
_SCREEN_QUESTION = re.compile(
    r"\bon\s+(?:my|the|this)\s+screen\b|\bwhat(?:'s|\s+is|\s+are)\s+(?:on|in)\s+(?:my|the|this)\s+"
    r"(?:screen|window|dialog|app|page)\b|\bwhat\s+(?:can|do)\s+you\s+see\b|"
    r"\bwhat\s+does\s+(?:this|the|my|that)\s+(?:[\w'&-]+\s+){0,3}(?:window|screen|dialog|app|page|box|message)\s+"
    r"(?:say|show)\b|"
    r"\b(?:what|which)\s+(?:buttons|controls|options|menus|tabs|fields|settings)\s+(?:are|does|do|is|can)\b|"
    r"\bwhat\s+buttons\b|\bdescribe\s+(?:the|my|this|that)\s+(?:window|screen|controls|dialog)|"
    r"\bdescribe\s+the\s+controls\b|\bread\s+(?:the|this|my|that)\s+(?:window|screen|dialog)\b", re.I)
_PLAIN_NUDGE = ("[Noria host: No tool can be called for this. Answer the user in plain words, in one or two "
                "sentences, without writing any tool call.]")
_TEXT_CALL = re.compile(r"^\s*(?:<tool_call>\s*)?(\{.*\})\s*(?:</tool_call>)?\s*$", re.S)


def looks_like_tool_text(content: str) -> bool:
    """A reply that is (or contains) a written-out tool call; never displayed or spoken."""
    text = (content or "").lstrip()
    return "<tool_call>" in text or "</tool_call>" in text or text.startswith(_TOOL_TEXT)


def parse_text_tool_call(content: str, visible: tuple[str, ...]) -> dict | None:
    """Qwen sometimes writes a tool call as plain JSON instead of a native call.
    Accept only a whole-reply JSON object naming a tool shown for this request."""
    content = content or ""
    if "<tool_call>" in content:
        content = content[content.index("<tool_call>"):]  # "Sure. <tool_call>{...}": the call part.
    match = _TEXT_CALL.match(content)
    if not match:
        return None
    try:
        value = json.loads(match.group(1))
    except ValueError:
        return None
    if not isinstance(value, dict) or set(value) - {"name", "arguments", "parameters"}:
        return None
    name, arguments = value.get("name"), value.get("arguments", value.get("parameters", {}))
    if name not in visible or not isinstance(arguments, dict):
        return None
    return {"function": {"name": name, "arguments": arguments}}


_NEGATION = re.compile(r"\b(?:not|never|no|nothing|cannot|unable|failed|blocked)\b|n't\b", re.I)


# An action claim is about the user's PC: Noria speaking ("I opened ..."), a state change
# ("has been muted", "is now open"), or the PC, a device part or an app named. "Jane Austen
# wrote Pride and Prejudice" is a fact, not a claim.
_ON_PC = re.compile(
    r"\b(?:i|i've|i'd|i'm|we|noria|you|windows)\b|\b(?:has|have)\s+been\b|\bis\s+now\b|"
    r"\b(?:your|the|my)\s+(?:computer|pc|laptop|screen|desktop|volume|sound|audio|brightness|window|windows|browser|"
    r"music|media|playback|song|track|app|apps|file|files|text)\b|"
    r"\b(?:notepad|chrome|spotify|calculator|vs\s+code|visual\s+studio|edge|file\s+explorer|word|excel|paint|"
    r"youtube|settings)\b", re.I)


def unsupported_claim(reply: str, succeeded: set[str]) -> bool:
    """True when a sentence of the reply claims something no successful tool call this turn
    backs. Negated sentences ("couldn't open it", "nothing was typed") are not claims, and an
    action verb counts only in a sentence about the user's PC."""
    for sentence in _SENTENCE_END.split(" ".join(reply.split())):
        if any(pattern.search(sentence) and not (tools & succeeded) for pattern, tools in _STATE_CLAIMS):
            return True  # Device state ("nothing is playing" too) always needs a reading.
        if _NEGATION.search(sentence):
            continue
        on_pc = bool(_ON_PC.search(sentence))
        if on_pc and any(pattern.search(sentence) and not (tools & succeeded) for pattern, tools in _ACTION_CLAIMS):
            return True
    return False


# The tools' own "request" argument repeated in words ("... restart the PC now? (request: asked)") is never spoken.
_REQUEST_NOTE = re.compile(r"\s*[(\[]\s*request\s*[:=]?\s*[\"']?(?:asked|unsure)[\"']?\s*[)\]]", re.I)


def strip_emoji(text: str) -> str:
    return _REQUEST_NOTE.sub("", _EMOJI.sub("", text))


_UNABLE = re.compile(r"\b(?:can't|cannot|can\s+not|couldn't|could\s+not|unable|not\s+able|no\s+tool|don't\s+have|"
                     r"isn't\s+something|is\s+not\s+something|not\s+allowed|blocked)\b", re.I)


def with_unable_part(reply: str, content: str) -> str:
    """The one-sentence reply plus the first later sentence saying what could not be done."""
    if _UNABLE.search(reply):
        return reply
    sentences = _SENTENCE_END.split(" ".join(strip_emoji(content).split()))
    extra = next((sentence for sentence in sentences[1:] if _UNABLE.search(sentence)), "")
    return f"{reply} {extra}".strip() if extra else reply


def first_sentence(text: str) -> str:
    return first_sentences(text, 1)


def first_sentences(text: str, count: int) -> str:
    text = " ".join(strip_emoji(text).split())
    return " ".join(_SENTENCE_END.split(text, count)[:count]).strip() if text else ""


def _steps(outcome: ToolOutcome) -> int:
    steps = outcome.data.get("steps", 1) if isinstance(outcome.data, dict) else 1
    return steps if isinstance(steps, int) and 1 <= steps <= 4 else 1


# Steps a request asks for, counted generously (clauses and action verbs), so the host writes
# the reply only when the tool calls clearly covered all of them; otherwise the model answers.
_CLAUSE = re.compile(r"\s*(?:[,;]|\band\s+then\b|\bthen\b|\band\b|\balso\b|\bafter\s+that\b|\bplus\b)\s*", re.I)
_STEP_VERB = re.compile(
    r"\b(?:open|launch|start|lock|mute|unmute|turn|set|close|quit|exit|minimi[sz]e|maximi[sz]e|restore|bring|"
    r"switch|pause|play|resume|skip|search|undo|raise|lower|dim|brighten|increase|decrease|type|write|put|show|go|"
    r"delete|remove|send|email|call|move|copy|save|download|install|read|tell|check|find|look|schedule|remind|"
    r"sleep|restart|reboot|shut|sign|log|force|kill|focus|snap)\b", re.I)


# Words in the user's own request that ask for each YouTube action. After page text arrived in a
# request, an action whose words the user did not say is asked about first (it may be injected).
_YOUTUBE_ASKS = {action: re.compile(pattern, re.I) for action, pattern in {
    "play": r"\b(?:play|resume|unpause|continue|start)\b",
    "pause": r"\b(?:pause|stop|hold)\b",
    "seek": r"\b(?:seek|skip|forward|back|rewind|jump|go\s+to|minutes?|seconds?|percent|halfway|beginning)\b|"
            r"\d+:\d\d|%",
    "next": r"\b(?:next|skip)\b",
    "previous": r"\b(?:previous|last|back)\b",
    "fullscreen": r"\bfull\s?screen\b",
    "captions": r"\b(?:captions?|subtitles?|cc)\b",
    "speed": r"\b(?:speed|faster|slower)\b|\b\d(?:\.\d+)?\s?x\b",
    "quality": r"\b(?:quality|resolution|4k|hd|\d{3,4}\s?p)\b",
    "volume": r"\b(?:volume|louder|quieter|softer)\b",
    "mute": r"\b(?:mute|unmute|silence)\b",
    "search": r"\b(?:search|find|look\s+(?:up|for))\b",
    "play_result": r"\b(?:play|first|second|third|fourth|fifth|one|result|number)\b",
    "skip_ad": r"\b(?:ads?|advert|skip)\b",
    "restart": r"\b(?:replay|rewatch|restart|over|again|beginning|start)\b",
}.items()}
_NOW_PLAYING = re.compile(r"\bwhat(?:'s|\s+is|\s+was)\s+(?:this\s+|currently\s+|now\s+)?(?:playing|on)\b|"
                          r"\bnow\s+playing\b|\bwhat\s+(?:video|song|track)\s+is\s+(?:this|playing|on)\b|"
                          r"\bwho(?:'s|\s+is)\s+(?:this|the\s+channel|playing)\b", re.I)
_OPEN_VERB = re.compile(r"\b(?:open|launch|start|run|bring\s+up|fire\s+up)\b", re.I)


def steps_asked(request: str) -> int:
    clauses = [part for part in _CLAUSE.split(request) if part.strip()]
    return max(len(clauses), len(_STEP_VERB.findall(request)), 1)


def host_summary(phrases: list[str]) -> str:
    """["opened Brave", "opened YouTube"] -> "Opened Brave and YouTube." (a repeated verb is said once)."""
    merged, last, opened = [], None, set()
    for phrase in (p for p in phrases if p):
        head, into, place = phrase.rpartition(" into ")
        if into and place.casefold() in opened:
            phrase = head  # "opened Notepad and typed your text", not "... into Notepad".
        if phrase.startswith("opened "):
            opened.add(phrase[len("opened "):].casefold())
        verb, _, rest = phrase.partition(" ")
        merged.append(rest if verb == last and rest else phrase)
        last = verb
    return join_phrases(merged)


# Sites and browsers a web reply may name; each must match what the tools reported.
_WEB_NAMES = re.compile(r"\b(you\s?tube|google|wikipedia|amazon|git\s?hub|duckduckgo|chrome|brave|firefox|"
                        r"microsoft\s+edge|opera|vivaldi)\b", re.I)


def web_mismatch(reply: str, operations) -> bool:
    """The reply names a site or browser that the web tools did not use ("searched on YouTube"
    when the search went to DuckDuckGo)."""
    if not any(op.tool in {"open_url", "web_search"} and op.status == "ok" for op in operations):
        return False
    facts = " ".join(f"{op.message} {op.done}" for op in operations
                     if op.status in {"ok", "unverified", "duplicate"}).casefold().replace(" ", "")
    return any(name.casefold().replace(" ", "") not in facts for name in _WEB_NAMES.findall(reply))


def join_phrases(phrases: list[str]) -> str:
    """["opened Notepad", "typed your text"] -> "Opened Notepad and typed your text." """
    phrases = [p for p in phrases if p]
    if not phrases:
        return ""
    text = phrases[0] if len(phrases) == 1 else ", ".join(phrases[:-1]) + " and " + phrases[-1]
    return text[0].upper() + text[1:] + "."


@dataclass(frozen=True, slots=True)
class Operation:
    tool: str
    args: dict
    status: str                 # ok | unverified | failed | empty | denied | invalid | not_run
    message: str = ""
    done: str = ""
    steps: int = 1              # Request steps this call covered ("open youtube and search X" = 2)
    effect: bool = False        # A failed call that still changed something (e.g. garbled typing)


@dataclass(frozen=True, slots=True)
class AgentTask:
    request: str
    decisions: int = 0
    operations: tuple[Operation, ...] = ()
    status: str = "running"
    stop_reason: str | None = None

    @property
    def completed_operations(self):
        return tuple(op for op in self.operations if op.status in {"ok", "empty"})

    @property
    def failed_operations(self):
        return tuple(op for op in self.operations if op.status in {"failed", "denied", "invalid", "not_run"})

    @property
    def unknown_operations(self):
        return tuple(op for op in self.operations if op.status == "unverified")


@dataclass(frozen=True, slots=True)
class AgentTurnResult:
    """One engine turn, as the chat and hands-free front ends render it."""
    ok: bool
    text: str
    outcome: str                # answer | action | confirm | clarify | declined | limit | error
    requests: int
    total_seconds: float
    first_token_seconds: float | None
    completion: ChatEvent | None
    stage: str
    error: str | None = None
    task: AgentTask | None = None
    tool_result: None = None
    detail: str | None = None   # Shown on screen after the reply, never spoken (e.g. text to type).
    quiet: bool = False         # A finished action with nothing to tell: printed, but not spoken (quiet_actions).

    @property
    def asked_question(self) -> bool:
        return self.outcome in {"confirm", "clarify"}


@dataclass(slots=True)
class _Turn:
    request: str
    tool_names: tuple
    messages: list
    decisions: int = 0
    operations: list = field(default_factory=list)
    start: int = 0              # Index of this request's first tool exchange in ``messages``.
    reviews: list = field(default_factory=list)  # (tool, outcome) whose results check the final reply
    offer_mode: bool = False    # The model is naming the tool for its own offer; calls become "unsure".
    groups: tuple = ()          # Keyword groups used for this request (inherited by follow-ups).
    explain: bool = False       # An explanation-only question: action tools hidden, offers still allowed.
    detail: str = ""            # Display-only text for the host question this request ended in.
    tainted: bool = False       # A tool returned untrusted page text (YouTube titles) this request.
    reading: Interpretation | None = None  # What the request was understood as; it only limits what may run.
    words: str = ""             # The request in plain words (the faithful reading, else the user's own).
    gated: bool = False         # The model's calls of this turn pass _confident_args (host-chosen calls do not need it).

    def __post_init__(self) -> None:
        self.words = self.words or self.request


class AgentEngine:
    def __init__(self, client, *, model: str, settings: GenerationSettings, registry: Registry,
                 context: ToolContext, conversation: Conversation | None = None,
                 clock=perf_counter, now=None, guards: Guards = DEFAULT_GUARDS, interpreting: bool = False,
                 confident: bool = False) -> None:
        self.client, self.model, self.settings = client, model, settings
        self.interpreting = interpreting  # Understand the request first (agent.interpret).
        self.confident = confident and interpreting  # Act only when confident (_confident_args).
        self.last_reading: Interpretation | None = None
        self.guards = guards  # Host guards; all on outside evaluation runs.
        self.registry, self.context = registry, context
        self.conversation = conversation if conversation is not None else Conversation(system_prompt=SYSTEM_PROMPT)
        self.gate = ConfirmationGate()
        self._held_speech: list | None = None  # Whole replies held until the turn ends (respond quiet_actions).
        self._last_groups: tuple = ()  # A follow-up with no keyword ("check again") reuses these.
        self._asked_after: tuple = ()  # Requests that ended in a question from Noria (newest last).
        self._text_result: str | None = None  # The last rewrite or translation ("paste it" puts it back).
        self._last_outcome = None  # What the last tool run returned (its data, for host routes that use it).
        self._awaiting_text: str | None = None  # Dictation waiting for the answer to "Which app?".
        self.last_memory: tuple[str, ...] = ()  # Memory facts given to the model for the last request (--diagnostics).
        self.clock = clock
        self.now = now if now is not None else (lambda: datetime.now().astimezone())
        self.context.now_fn = self.now

    @property
    def awaiting_app(self) -> bool:
        """Noria asked "Which app should I type that into?" and keeps the text for the answer."""
        return self._awaiting_text is not None

    @property
    def pending(self) -> PendingAction | None:
        return self.gate.pending

    def cancel_pending(self) -> None:
        self.gate.clear()

    def clear(self) -> None:
        """/clear: forget the session, including what Noria last asked and any dictation it kept."""
        self.gate.clear()
        self.conversation.clear()
        self._asked_after, self._awaiting_text, self._last_groups = (), None, ()

    @property
    def countdown_active(self) -> bool:
        countdown = self.context.countdown
        return countdown is not None and countdown.active(self.context.desktop.monotonic())

    @property
    def awaiting_answer(self) -> bool:
        """A yes/no or a "cancel" is expected next (hands-free opens its follow-up window)."""
        return self.pending is not None or self.countdown_active

    @property
    def awaiting_phrase(self) -> bool:
        """Step 2 of a two-step confirmation is open: only "yes, delete it" (with the verb) runs it,
        and silence cancels it (hands-free calls cancel_pending when no answer is heard)."""
        return self.pending is not None and self.pending.needs_phrase

    def pending_cancel_note(self) -> str:
        """What to say when a step-2 confirmation is cancelled by silence."""
        verb = self.pending.verb if self.pending is not None else "delete"
        return f"Cancelled. Nothing was {_PAST_VERB.get(verb, verb + 'd')}."

    def countdown_announcement(self) -> str | None:
        """The next spoken countdown reminder, or a timer, alarm or reminder that is due (polled by the front
        ends)."""
        if self.context.reminders is not None:
            from noria.tools.reminders import announcement
            fired = self.context.reminders.due(self.context.desktop.monotonic())
            if fired:
                return " ".join(announcement(item) for item in fired)
        countdown = self.context.countdown
        if countdown is None:
            return None
        now = self.context.desktop.monotonic()
        if not countdown.active(now):
            self.context.countdown = None
            return None
        return countdown.due_announcement(now)

    def _cancel_countdown(self, text: str) -> str | None:
        """Abort a running restart/shutdown countdown when the user says cancel."""
        countdown = self.context.countdown
        if countdown is None:
            return None
        if not countdown.active(self.context.desktop.monotonic()):
            self.context.countdown = None
            return None
        if not is_cancel(text):
            return None
        self.context.countdown = None
        try:
            self.context.desktop.abort_shutdown()
        except OSError:
            return f"I could not cancel the {countdown.kind}. Run shutdown /a now to stop it."
        return f"Cancelled the {countdown.kind}."

    # -- one user utterance -------------------------------------------------

    def respond(self, text: str, *, on_text=None, on_speech=None, quiet_actions: bool = False) -> AgentTurnResult:
        """``on_text`` gets the reply as printed; ``on_speech`` (when given) gets what is spoken, which for a
        host-handled action is a short confirmation ("Paused.") instead of the full sentence.

        ``quiet_actions``: a turn that only did what was asked, with nothing to report (every step worked, no
        question, no information), is printed but not spoken, and the result says ``quiet``; the front end may
        play a short sound instead. Answers, questions, confirmations and failures are always spoken."""
        self._held_speech = [] if quiet_actions and on_speech is not None else None
        try:
            routine = self._routine_named(text)
            if routine is not None:
                result = self._run_routine(routine, on_text=on_text, on_speech=on_speech)
            else:
                result = self._respond(text, on_text=on_text, on_speech=on_speech)
        finally:
            held, self._held_speech = self._held_speech, None
        if held is not None:
            if self._quiet(result):
                result = replace(result, quiet=True)
            else:
                for chunk in held:
                    on_speech(chunk)
        # When Noria ended with a question, the next request answers it: keep this request (and
        # what it answered) so dictated text in it still counts as the user's own words.
        asked = result.outcome in {"clarify", "confirm"} or result.text.rstrip().endswith("?")
        self._asked_after = ((*self._asked_after[-1:], text.strip()) if asked else ())
        return result

    def _routine_named(self, text: str) -> dict | None:
        """The saved routine this whole utterance runs ("start work"); never while a question is open."""
        if "routine" not in self.registry.names or self.pending is not None or self.countdown_active:
            return None
        if self._awaiting_text is not None or wants_no_action(text):
            return None
        from noria.tools.routines import routine_to_run
        return routine_to_run(text, self.context)

    def _run_routine(self, routine: dict, *, on_text=None, on_speech=None) -> AgentTurnResult:
        """Each step as if the user had said it, with every check it would get alone; a step that asks
        something, is refused or fails ends the routine there (its question is the last thing said)."""
        steps, results = routine["steps"], []
        for number, step in enumerate(steps):
            if results and on_text is not None:
                on_text(" ")
            step_result = self._respond(step, on_text=on_text, on_speech=on_speech)
            results.append(step_result)
            if step_result.asked_question:
                break
            failed = step_result.task is not None and any(
                op.status in {"failed", "denied", "invalid"} for op in step_result.task.operations)
            if failed or not step_result.ok or step_result.outcome in {"error", "declined", "limit"}:
                left = len(steps) - number - 1
                if left:
                    note = f" Stopped the {routine['name']} routine there; {left} step{'s' if left != 1 else ''} not run."
                    if on_text is not None:
                        on_text(note)
                    if on_speech is not None:
                        on_speech(note)
                    results.append(replace(step_result, text=note.strip()))
                break
        last = results[-1]
        return replace(last, text=" ".join(r.text for r in results if r.text).strip(),
                       requests=sum(r.requests for r in results),
                       total_seconds=sum(r.total_seconds for r in results),
                       first_token_seconds=results[0].first_token_seconds,
                       detail="\n".join(r.detail for r in results if r.detail) or None)

    def _respond(self, text: str, *, on_text=None, on_speech=None) -> AgentTurnResult:
        self.last_memory = ()
        started = self.clock()
        state = {"requests": 0, "first": None, "completion": None, "spoken": []}

        def emit(chunk: str, *, segment: bool = False, spoken: str | None = None) -> None:
            """``segment`` marks a whole host or buffered sentence, spaced from earlier text; ``spoken`` is a
            shorter form for the voice (on_speech) when the host wrote the reply."""
            chunk = strip_emoji(chunk)
            if not chunk:
                return
            space = " " if segment and state["spoken"] and not state["spoken"][-1][-1:].isspace() else ""
            chunk = space + chunk
            if state["first"] is None:
                state["first"] = self.clock() - started
            state["spoken"].append(chunk)
            if on_text is not None:
                on_text(chunk)
            if on_speech is not None:
                said = space + spoken if spoken else chunk
                if segment and self._held_speech is not None:
                    self._held_speech.append(said)  # A whole reply: spoken after the turn, unless it is quiet.
                else:
                    on_speech(said)

        def result(outcome, stage, turn, *, ok=True, error=None, status="done", reason=None):
            task = None if turn is None else AgentTask(turn.request, turn.decisions, tuple(turn.operations), status, reason)
            return AgentTurnResult(ok, "".join(state["spoken"]).strip(), outcome, state["requests"],
                                   self.clock() - started, state["first"], state["completion"], stage, error, task,
                                   detail=(turn.detail or None) if turn is not None else None)

        if not self.conversation.fits(text):
            # A request that cannot fit the context budget is never sent to the model (nor kept);
            # like any other new request, it ends a pending confirmation.
            self.gate.clear()
            emit(TOO_LONG)
            return result("answer", "too-long", None)
        cancelled = self._cancel_countdown(text)
        if cancelled is not None:
            emit(cancelled)
            self._remember(text, cancelled)
            return result("cancelled", "countdown", None)
        verdict, pending = self.gate.answer(text, self.clock())
        if verdict == "no" and pending is not None:
            reply = ("Okay, I won't." if not pending.needs_phrase else
                     f"Cancelled. Nothing was {_PAST_VERB.get(pending.verb, pending.verb + 'd')}.")
            emit(reply)
            self._remember(text, reply)
            turn = _Turn(pending.request, pending.tool_names, [], pending.decisions, list(pending.operations))
            return result("declined", "confirmation", turn, status="declined")
        if verdict == "yes" and pending is not None and pending.verb and pending.stage == 1:
            # Step 1 of a two-step confirmation was a yes: ask for the explicit phrase now.
            self.gate.offer(replace(pending, stage=2, question=pending.second, created=self.clock(),
                                    expires_after=SECOND_STEP_SECONDS))
            emit(pending.second)
            self._remember(text, pending.second)
            turn = _Turn(pending.request, pending.tool_names, [], pending.decisions, list(pending.operations))
            return result("confirm", "confirm", turn, status="waiting")
        if verdict == "yes" and pending is not None:
            turn = _Turn(pending.request, pending.tool_names, pending.messages, pending.decisions,
                         list(pending.operations), pending.start, reading=pending.reading, gated=self.confident)
            tool = self.registry.get(pending.tool)
            decision = self.context.policy.decide(tool, pending.args, self.context)
            if decision.action == DENY:
                outcome = ToolOutcome("failed", "Not done: " + decision.reason)
                turn.operations.append(Operation(tool.name, pending.args, "denied", decision.reason))
            else:
                outcome = self._run(tool, pending.args)
                turn.operations.append(Operation(tool.name, pending.args, outcome.status, outcome.message, outcome.done,
                                                 _steps(outcome)))
            turn.messages.append(self._tool_message(tool.name, outcome))
            return self._loop(turn, text, emit, result, state, host_first=True)

        text = text.strip()
        self.context.begin_request(text, self._asked_after)
        dictated = _DICTATED.match(spoken_core(text))
        if dictated is not None:
            # What the user asks to have typed is theirs, also when the typing never happens: look_up never sends it.
            self.context.typed.append(dictated.group("text"))
        repeat = next((action for action in reversed(self.gate.dropped)
                       if _same_request(action.request, text) and self.registry.get(action.tool) is not None), None)
        if repeat is not None and not wants_no_action(text):
            # "delete Thesis Abstract" again after its confirmation got no answer or timed out: a fresh
            # confirmation for the same action, never a refusal (live: the answer was lost, then the repeat was
            # refused as "not confirmed").
            self.gate.dropped.remove(repeat)
            group = self.registry.get(repeat.tool).group
            return self._host_call(text, repeat.tool, dict(repeat.args), (group,), emit, result)
        awaiting, self._awaiting_text = self._awaiting_text, None
        app = self._named_app(text) if awaiting is not None else None
        if app is not None:
            # "write meeting at noon" -> "Which app?" -> "Notepad": the host opens (or brings
            # forward) that app and types the kept text, so the dictation cannot get lost.
            return self._type_into_answer(text, awaiting, app, emit, result)
        reading, spoken = None, text
        corrected = self.interpreting and may_be_corrected(text) and classify_reply(text) is None
        if corrected:
            # A change of mind while speaking is resolved before any host route ("X, no, Y" is a request for Y).
            reading = interpret(self, text)
            spoken = self._plain(reading, text) or text
            self._resolve(reading, text)
        unresolved = self.confident and corrected and spoken == text  # Both halves would still be in the words.
        routed = None if unresolved else self._routes(spoken, emit, result, literal=spoken == text)
        if routed is not None:
            return routed
        if self.interpreting and not corrected and classify_reply(text) is None and not wants_memory(text):
            reading = Interpretation(text, "do", "high") if already_plain(text) else interpret(self, text)
            self._resolve(reading, text)
        self.last_reading = reading
        if reading is not None:
            acted = self._act_on(reading, text, emit, result, state)
            if acted is not None:
                return acted
        settled = reading is not None and reading.sure == "high"
        plain = self._plain(reading, text)
        selection_text = plain or text
        if self._asked_after and "files" in self._last_groups and getattr(self.context, "file_choices", None):
            # "the one in documents" answers "Which one should I open: ...?": select as for the question.
            selection_text = f"{self._asked_after[-1]} {text}"
        names = select_tools(selection_text, self.registry, negation_guard=self.guards.negation_guard,
                             question_guard=self.guards.question_guard, previous=self._last_groups,
                             video_active=self._video_active())
        if settled and reading.kind == "no":
            names = ()  # They said not to.
        bare = classify_reply(text)
        if bare is not None and not self._asked_after:
            # A bare yes/no with nothing pending and no question from Noria before it: the host
            # answers, and the model never sees it (so it can never act on it).
            reply = "There's nothing waiting for a yes." if bare == "yes" else "Okay, there's nothing to cancel."
            emit(reply)
            self._remember(text, reply)
            return result("answer", "nothing-pending", None)
        if bare is not None:
            # A yes/no to Noria's own conversational question ("Would you like a joke?"): the
            # model answers it, but it can never act on it ("no": no tools, "yes": read-only).
            names = () if bare == "no" else tuple(
                n for n in names if self._read_only(n) and n not in OPENING_TOOLS)
        groups = (replay_groups(selection_text, selected_groups(selection_text, self._last_groups),
                                video_active=self._video_active()) if names else ())
        self._last_groups = groups
        not_done = tuple(dict.fromkeys(action.summary for action in self.gate.take_dropped() if action.summary))
        remembered = self._remembered(text)
        messages = [{"role": "system", "content": SYSTEM_PROMPT}, *self.conversation.history,
                    {"role": "user", "content": user_message(text, self.now(), undoable=self._undoable(),
                                                             not_done=not_done, remembered=remembered,
                                                             plain=plain if reading and reading.kind == "do" else "")}]
        # A question only when the restatement is one too (not "make it darker" read as a question).
        asks = settled and reading.kind == "ask" and asks_question(reading.final) and not direct_command(text)
        explain = self.guards.question_guard and (wants_explanation(text) or asks) and not (
            self.guards.negation_guard and wants_no_action(text))
        turn = _Turn(text, names, messages, start=len(messages), groups=groups, explain=explain, reading=reading,
                     words=plain if settled else "", gated=self.confident)
        return self._loop(turn, text, emit, result, state)

    def _routes(self, text: str, emit, result, *, literal: bool = True) -> AgentTurnResult | None:
        """The requests the host handles itself, without the model; None for any other. ``literal``: these are the user's
        own words (not the resolved request), so dictated text may be taken from them."""
        if self._text_result and "paste_text" in self.registry.names:
            from noria.tools.text import PASTE_ROUTE
            if PASTE_ROUTE.match(spoken_core(text)):
                # "paste it" right after a rewrite: that text, never "What should I write?".
                return self._feature_route(text, emit, result)
        if "type_text" in self.registry.names and not wants_no_action(text):
            from noria.tools.input import reference_write
            place = reference_write(text, self.context)
            if place is not None:
                # "Write that into Notepad": the host decides what "that" is, never the model.
                return self._write_reference(text, place, emit, result)
        if literal and "type_text" in self.registry.names:
            from noria.tools.input import unplaced_dictation
            dictation = unplaced_dictation(self.context)
            if dictation is not None:
                # "write meeting at noon" with nothing to type into: ask where (and keep the words),
                # rather than letting the model guess at a meaning ("schedule a meeting").
                self._awaiting_text = dictation
                emit("Which app should I type that into?")
                self._remember(text, "Which app should I type that into?")
                return result("clarify", "clarify", None, status="waiting")
        if "open_settings" in self.registry.names and not wants_no_action(text) and not wants_explanation(text):
            from noria.tools.settings import default_browser_request
            asked, browser = default_browser_request(text)
            if asked:
                # Windows lets no app change the default browser: say so and open Default apps.
                return self._default_browser(text, browser, emit, result)
        routed = self._command_route(text, emit, result)
        if routed is not None:
            return routed
        if "forget" in self.registry.names and getattr(self.context, "memory", None) is not None:
            target = _FORGET_PHRASE.get(" ".join(re.findall(r"[a-z']+", text.casefold().replace("’", "'"))))
            if target is not None:
                # "forget that" / "forget everything": the host runs forget itself (the policy still
                # asks before forgetting everything).
                return self._host_forget(text, target, emit, result)
        if "open_url" in self.registry.names and not wants_no_action(text):
            from noria.tools.web import open_site_request
            site = open_site_request(text)
            if site is not None and not self._installed_app(site[0]):
                # "open youtube": a website, never an app the PC does not have or the YouTube
                # control tool (live: three wrong routes). The browser preference applies.
                return self._host_call(text, "open_url", {"url": site[1], "request": "asked"}, ("web",), emit, result)
        from noria.agent.capabilities import capability_answer, capability_question
        if capability_question(text) and not wants_no_action(text):
            # "what can you do in youtube?": from the registered tools, never the model's guess (live: "Okay.").
            return self._host_answer(text, capability_answer(text, self.registry, self.context), emit, result)
        routed = self._feature_route(text, emit, result)
        if routed is not None:
            return routed
        routed = self._media_route(text, emit, result)
        if routed is not None:
            return routed
        if "close_app" in self.registry.names and not wants_no_action(text) and not wants_explanation(text):
            routed = self._close_route(text, emit, result)
            if routed is not None:
                return routed
        if "youtube_latest" in self.registry.names and not wants_no_action(text) and not wants_explanation(text):
            from noria.tools.youtube import latest_request
            latest = latest_request(text)
            if latest is not None:
                # "play the latest sidemen sunday": the newest upload, found by upload age (live: the
                # first search result played instead, a year old).
                return self._host_call(text, "youtube_latest", {"query": latest, "request": "asked"}, ("latest",),
                                       emit, result)
        if "youtube_play" in self.registry.names and not wants_no_action(text) and not wants_explanation(text):
            from noria.tools.play import play_route
            play = play_route(text)
            if play is not None and play[0] in self.registry.names and not self._installed_app(play[1]["query"]):
                # "play lofi hip hop": search and play the first video in one step; "on spotify": Spotify's own
                # search. An installed app's name ("play minecraft") stays the model's call (launch it).
                return self._host_call(text, play[0], {**play[1], "request": "asked"}, ("play",), emit, result)
        if "delete_file" in self.registry.names and re.search(
                r"\bempty\b[^.?!]*\b(?:recycle\s*bin|trash|bin)\b", text, re.I) and not wants_explanation(text):
            from noria.tools.files import EMPTY_BIN
            return self._host_answer(text, EMPTY_BIN, emit, result)  # Never: it deletes files for good.
        if "delete_file" in self.registry.names and not wants_no_action(text) and not wants_explanation(text):
            from noria.tools.files import arrow_route, selection_route
            core = spoken_core(text)
            selected = selection_route(core) or arrow_route(core)
            if selected is not None:
                # "delete these files": File Explorer's selection; the policy still asks (twice to delete).
                tool_name, args = selected
                return self._host_call(text, tool_name, {**args, "request": "asked"}, ("files",), emit, result)
            from noria.tools.files import open_in_route, open_place_route
            opened = open_in_route(text) or open_place_route(text)
            if opened is not None:
                # "open Archive in Documents\NoriaSmokeTest": that item, not its folder as well.
                tool_name, args = opened
                return self._host_call(text, tool_name, args, ("files",), emit, result)
        if "edit_line" in self.registry.names and not wants_no_action(text) and not wants_explanation(text):
            from noria.tools.editline import edit_route
            edit = edit_route(spoken_core(text))
            if edit is not None:
                # "open VS Code, open D:\\Projects\\x, open main.c, add a semicolon at the end of line 62": VS Code
                # does the edit and saves; the result is checked by reading the file from disk.
                return self._host_call(text, "edit_line", {**edit, "request": "asked"}, ("files",), emit, result)
        if "read_page" in self.registry.names and not wants_no_action(text):
            from noria.tools.page import page_question
            if page_question(text):
                # "what's on this page?": answered from a real read (names only), never guessed (benchmark: "I
                # can't see the page" with read_page right there).
                return self._host_call(text, "read_page", {}, ("page",), emit, result)
        if "browser_page" in self.registry.names and not wants_no_action(text) and not wants_explanation(text):
            from noria.tools.browserpage import browser_page_route
            internal = browser_page_route(text)
            if internal is not None and internal.get("refused"):
                from noria.tools.browserpage import REFUSED_REASON
                return self._host_answer(text, REFUSED_REASON, emit, result)
            if internal is not None:
                # "open chrome settings", "open my browsing history": the browser's own page, which no web
                # address reaches; a fixed list, never passwords or payments.
                return self._host_call(text, "browser_page", {**internal, "request": "asked"}, ("browserpages",), emit,
                                       result)
        if "click_page" in self.registry.names and not wants_no_action(text) and not wants_explanation(text):
            from noria.tools.browserpage import internal_page_in_front
            from noria.tools.page import browser_in_front, page_route
            # The browser's own pages (Settings, History) run no extension scripts: "click X" there goes to
            # UI Automation (the window route below), not the page.
            in_front = browser_in_front(self.context) and not internal_page_in_front(self.context)
            page_command = page_route(text, browser_in_front=in_front)
            if page_command is not None:
                # "click delete account on this page", "type Alex into the name field on this page": the words name
                # the page action and its target; the web policy still decides (ask once / twice, sensitive, payment).
                tool_name, args = page_command
                return self._host_call(text, tool_name, {**args, "request": "asked"}, ("page",), emit, result)
        if "navigate" in self.registry.names and not wants_no_action(text) and not wants_explanation(text):
            from noria.tools.page import site_steps
            steps = site_steps(text)
            if steps is not None:
                # "open leetcode and open question 45", "search github for X and open the repo": the site's
                # own search, then the item the words name; every step goes through the policy.
                return self._host_steps(text, steps, ("page",), emit, result)
        if "app_command" in self.registry.names and not wants_no_action(text) and not wants_explanation(text):
            from noria.tools.appcmd import app_route
            command = app_route(text)
            if command is not None:
                # "start a new chat in claude", "in vs code open the command palette": a known command of a
                # known app; its control is clicked (or its documented shortcut pressed) and the result read.
                return self._host_call(text, "app_command", {**command, "request": "asked"}, ("apps",), emit,
                                       result)
        if ("set_field" in self.registry.names and not wants_no_action(text) and not wants_explanation(text)
                and "page" not in matched_groups(text)):  # A web page has its own fill and scroll.
            from noria.tools.ui import window_route
            window_command = window_route(text)
            if window_command is not None:
                # "scroll down in Settings", "search bluetooth in settings": the words name the tool and
                # every argument, so the host calls it (live and benchmark: the model refused to scroll,
                # or opened the Bluetooth page instead of searching).
                tool_name, args = window_command
                if tool_name == "click":
                    from noria.tools.ui import click_visible
                    args = click_visible(args, self.context)
                if args is not None:
                    return self._host_call(text, tool_name, {**args, "request": "asked"}, ("ui",), emit, result)
        return None

    # -- acting on a reading of the request ---------------------------------------

    _NOT_QUIET = re.compile(r"\b(?:can't|cannot|couldn't|could\s+not|unable|not\s+done|didn't|did\s+not|failed|"
                            r"sorry|cancel)\b|\?", re.I)

    def _quiet(self, result: AgentTurnResult) -> bool:
        """The turn only did what was asked and has nothing to tell: actions that all worked, no question, no
        information read for the user, nothing pending, no caveat in the reply. Power actions are never quiet
        (their countdown must be heard)."""
        task = result.task
        if result.outcome != "action" or not result.ok or task is None or result.detail or self.pending is not None:
            return False
        ops = [op for op in task.operations if op.status != "invalid"]
        if not ops or any(op.status not in {"ok", "unverified", "duplicate"} for op in ops):
            return False
        for op in ops:
            tool = self.registry.get(op.tool)
            if tool is None or self._read_only(op.tool) or tool.group in {"power", "knowledge", "memory"}:
                return False
        return not self._NOT_QUIET.search(result.text)

    def _effectful(self, name: str) -> bool:
        return not self._read_only(name) or name in OPENING_TOOLS

    def _act_on(self, reading: Interpretation, text: str, emit, result, state) -> AgentTurnResult | None:
        """What the reading settles without the model: a question when it is unsure between meanings, or one of the host's
        own routes for the restated request. None: the model goes on, limited by the reading."""
        if reading.kind in {"ask", "talk"} and wants_explanation(reading.final) and not wants_no_action(text):
            # A question in plain words: the host's own answers (what it can do, what is on the page). Its action routes
            # are closed to a question.
            return self._routes(reading.final, emit, result, literal=False)
        if wants_no_action(text) or wants_explanation(text) or reading.kind != "do":
            return None
        if self.confident and self._unresolved(reading, text):
            question = f"What do you mean by \"{bare_reference(reading.final)}\"?"
            emit(question)
            self._remember(text, question)
            return result("clarify", "clarify", None, status="waiting")
        if reading.sure != "high" and len(reading.which) >= 2:
            question = f"Did you mean {', '.join(reading.which[:-1])} or {reading.which[-1]}?"
            emit(question)
            self._remember(text, question)
            return result("clarify", "clarify", None, status="waiting")
        sure = {"high"} if self.confident else {"high", "medium"}
        plain = self._plain(reading, text) if reading.sure in sure else ""
        return self._routes(plain, emit, result, literal=False) if plain and plain != text else None

    def _plain(self, reading: Interpretation | None, text: str) -> str:
        """The restated request, when it is a request, not a guess, and names nothing but the user's own words, now or
        just before (its verb may be another word for theirs); else ""."""
        if reading is None or reading.kind not in {"do", "ask"} or wants_no_action(text):
            return ""
        return reading.final if grounded(reading.final.partition(" ")[2], *own_words(self, text)) else ""

    def _resolve(self, reading: Interpretation | None, text: str) -> None:
        """The tools read their values from the resolved request, when every word of it is the user's own: it can drop words
        (the half they took back), never add one, so it can satisfy no check that their own words do not."""
        if (reading is not None and reading.kind == "do" and not wants_no_action(text) and not wants_explanation(text)
                and (reading.sure == "high" or may_be_corrected(text) and reading.sure == "medium") and grounded(reading.final, text)):
            self.context.request = reading.final

    def _unresolved(self, reading: Interpretation, text: str) -> bool:
        """The request still names its thing only as "it" or "that", and nothing here says what that is."""
        if not bare_reference(reading.final) or {"undo", "memory"} & set(matched_groups(reading.final)):
            return False
        known = (self.conversation.history or self._undoable() or self._asked_after or self._video_active()
                 or getattr(self.context, "file_last", None) or getattr(self.context, "file_choices", None))
        if known:
            return False
        try:
            front = self.context.desktop.foreground()
            return front is None or self.context.desktop.is_terminal(front)
        except Exception:  # noqa: BLE001
            return True

    def _drop(self, turn: _Turn, tool, args: dict, reason: str):
        turn.messages.append(self._tool_message(tool.name, ToolOutcome("failed", "Not done: " + reason)))
        turn.operations.append(Operation(tool.name, args, "denied", reason))
        return None

    def _confident_args(self, turn: _Turn, tool, args: dict):
        """Act only when confident: the arguments to go on with ("request": "unsure" makes the host ask yes or no), a
        question to ask instead, or None when the call is dropped. It only ever asks or drops; the policy still decides
        every call that goes on."""
        reading, text = turn.reading, turn.request
        changes = "request" in args
        if wants_no_action(text) or reading is not None and reading.kind == "no":
            return self._drop(turn, tool, args, "You said not to.")
        if wants_explanation(text) or turn.explain:
            return {**args, "request": "unsure"} if changes else self._drop(turn, tool, args, "That was a question.")
        if tool.group == "memory" and wants_memory(text):
            return args  # A lasting wish is said to be remembered; the memory checks judge its words.
        if reading is None:
            sure = "high" if self._commanded(turn, tool) else "medium"
        else:
            sure = reading.sure if reading.kind == "do" or direct_command(text) else "medium"
        if not self._asked_step(turn, tool, args):
            # Not part of what was asked: something that changes the PC is asked about, anything else is dropped.
            return {**args, "request": "unsure"} if changes else self._drop(
                turn, tool, args, "That isn't part of what you asked for.")
        if sure == "high":
            return args
        if sure == "medium":
            return {**args, "request": "unsure"} if changes else args
        phrase = tool.describe(args) if tool.describe is not None else tool.name.replace("_", " ")
        return f"Did you mean {phrase}, or something else?"

    def _asked_step(self, turn: _Turn, tool, args: dict) -> bool:
        """The call is one of the steps of the request as understood: its kind of action is named there, not another tool's
        of the same kind, and no more actions run than the request asks for. Compared with the registry, never with phrases."""
        words = turn.words or turn.request
        groups = set(matched_groups(words)) | (set(turn.groups) if not matched_groups(words) else set())
        done = [op for op in turn.operations if op.status in {"ok", "unverified"} and self._effectful(op.tool)
                and op.tool not in {"launch_app", "window_action", "navigate"}]
        support = tool.name in {"launch_app", "window_action"}
        if not support and len(done) >= max(1, steps_asked(words)):
            return False
        target = str(args.get("app") or args.get("window") or "")
        if tool.name == "launch_app":
            return bool(_OPEN_VERB.search(words)) or bool(target and grounded(target, words))
        if tool.name == "window_action" and target and grounded(target, words):
            return True
        if tool.group in groups:
            hints = {**FILE_HINTS, **TOOL_HINTS}
            others = [name for name in self.registry.in_group(tool.group) if name != tool.name and name in hints]
            return not (tool.name in hints and not hints[tool.name].search(words)
                        and any(hints[name].search(words) for name in others))
        return bool(turn.reading is not None and turn.reading.verb in tool_vocabulary(tool))

    def _other_tool(self, reading: Interpretation | None, tool) -> bool:
        """The sure reading names by its verb another tool of this tool's group ("move ..." while the call opens the file).
        Compared with the registry's own tool names, so it can only refuse a call."""
        if reading is None or reading.kind != "do" or reading.sure != "high" or not self._effectful(tool.name) \
                or steps_asked(reading.final) > 1:
            return False
        siblings = [name for name in self.registry.in_group(tool.group) if name != tool.name]
        named = [name for name in siblings if name.split("_")[0] == reading.verb]
        return bool(named) and tool.name.split("_")[0] != reading.verb

    # -- the loop -------------------------------------------------------------

    def _loop(self, turn: _Turn, utterance: str, emit, result, state, *, host_first: bool = False) -> AgentTurnResult:
        definitions = self.registry.definitions(turn.tool_names) or None
        if host_first:
            reply = self._host_reply(turn)  # A confirmed action that finished the request.
            if reply is not None:
                return self._finish_host(turn, utterance, reply, emit, result)
        first_new = len(turn.operations)  # Operations before this point were reported earlier.
        # A request that looks like a command is answered in one checked sentence,
        # so it is buffered; plain conversation streams live.
        command_like = turn.explain or (bool(turn.tool_names) and any(
            self.registry.in_group(group) for group in (turn.groups or matched_groups(turn.request))))
        nudged = False
        already = ""  # Text of this reply already streamed before a held claim
        offer = None  # (the model's offer text, whether it was already spoken)
        plain = False  # The model was asked for plain words after a written-out tool call.
        host_call = None  # A call the host makes itself in place of the next model decision.
        host_looked = False  # The host already looked up a question the model would not look up.
        while True:
            acted = bool(turn.operations)
            live = not acted and not command_like
            if host_looked and host_call is None and not any(
                    op.tool in _KNOWLEDGE_TOOLS and op.status == "ok" for op in turn.operations):
                # The host's own look-up found nothing: never fall back to the model's memory.
                reply = ("I couldn't check that on Wikipedia, and it may be too recent for me to know. "
                         "I don't want to guess.")
                emit(reply, segment=True)
                self._remember(utterance, reply, turn)
                return result("answer", "complete", turn)
            if turn.decisions >= MAX_DECISIONS:
                return self._stop_at_limit(turn, utterance, emit, result, state)
            turn.decisions += 1
            if host_call is not None:
                # No model round: the host's own call runs through the same checks as a model's.
                calls, content, host_call, held = [host_call], "", None, False
                command_like, live = True, False
            else:
                try:
                    content, completion, held, streamed, claimed = self._model_round(
                        turn.messages, definitions, emit if live else None)
                    if live and claimed:
                        # A streamed sentence claimed an action: check it like a buffered reply; what
                        # was already spoken (before that sentence) is not repeated.
                        live, command_like, already = False, True, " ".join(streamed.split())
                except OllamaError as exc:
                    state["completion"] = None
                    summary = join_phrases([op.done for op in turn.operations])
                    if summary:
                        emit(summary, segment=True)  # Say what already happened before the failure.
                    return result("error", "model", turn, ok=False, error=str(exc), status="error")
                finally:
                    state["requests"] += 1
                state["completion"] = completion
                calls = list(completion.tool_calls)
            if not calls and (held or not live):
                text_call = parse_text_tool_call(content, turn.tool_names)
                if text_call is not None:
                    calls, content = [text_call], ""
                elif held or looks_like_tool_text(content):
                    # A written-out call to a tool that was not shown: never displayed or spoken.
                    hidden = parse_text_tool_call(content, self.registry.names)
                    if hidden is not None and not plain and self._may_surface(turn):
                        name = hidden["function"]["name"]
                        turn.tool_names = (name, *turn.tool_names)[:MAX_VISIBLE_TOOLS]
                        definitions = self.registry.definitions(turn.tool_names)
                        if not self._read_only(name) or name in OPENING_TOOLS:
                            # An action the request did not select: the host asks first, as for an offer.
                            turn.offer_mode, command_like = True, True
                        calls, content = [hidden], ""
                    elif not nudged:
                        # Ask once for a plain answer, with no tools to call.
                        nudged, plain, live, command_like, definitions = True, True, False, True, None
                        turn.messages += [{"role": "assistant", "content": ""},
                                          {"role": "user", "content": _PLAIN_NUDGE}]
                        continue
                    else:
                        reply = self._screen_read(turn) or "Okay."  # A screen question still gets its read.
                        emit(reply, segment=True)
                        self._remember(utterance, reply, turn)
                        return result("answer", "complete", turn)
            if not calls and not acted and self.guards.cant_retry and (
                    _HOST_ASK.search(content) or nudged and self._asked_back(turn, content)):
                # "Put the PC to sleep? Say yes or no." about an action a shown tool does: the host
                # makes it the real question for that exact call (live: the model kept asking itself).
                mapped = self._host_ask_call(turn, content if _HOST_ASK.search(content) else f"{turn.words}?")
                if mapped is not None:
                    calls, content, command_like = [mapped], "", True
            if not calls:
                asks = offer is None and not nudged and not acted and (
                    self._is_offer(turn, content) or self._asked_back(turn, content))
                promised = offer is None and not nudged and not acted and not asks and self._promise_offer(turn, content)
                if (asks or promised) and not turn.explain and self._commanded_request(turn):
                    # "would you be able to open Chrome?" answered "Would you like me to?": the user
                    # already asked, so one nudge to do it now instead of asking back. A copy of the
                    # host's own "...? Say yes or no." (live: "Putting the PC to sleep? Say yes or no.")
                    # is a dead question: nothing is pending, so the model must call the tool.
                    nudged, command_like = True, True
                    note = _HOST_ASK_NUDGE if _HOST_ASK.search(content) else _PROMISE_NUDGE
                    turn.messages += [{"role": "assistant", "content": content},
                                      {"role": "user", "content": note}]
                    continue
                if asks or promised:
                    # One round for the model to name the exact tool of its offer; that call is
                    # forced to "unsure", so a plain "yes" from the user runs it, never the model.
                    # A promise to a request that was not a command ("I'd like somewhere to jot
                    # down thoughts" -> "I'll open Notepad") is an offer too, never a reason to act.
                    # Claims of actions no tool did in this request (an earlier turn's typing recapped as
                    # new) never reach the user, not even as the lead-in to an offer.
                    said = " ".join(strip_emoji(content).split())
                    offer_text = (without_unbacked_claims(said, set()) if self.guards.claim_retry else said)
                    if _HOST_ASK.search(offer_text):
                        # Only a real pending action may say "Say yes or no."; the model's question
                        # survives only as the lead-in to the host's own question, without it.
                        offer_text = without_host_ask(offer_text)
                    if self.interpreting and turn.explain and denied_tool(offer_text, self.registry, self.context):
                        offer_text = without_denial(offer_text, self.registry, self.context)
                    offer, nudged = (offer_text, live and offer_text == said, promised), True
                    turn.offer_mode, command_like = True, True
                    # The offer round may name any action the request could involve, even after an
                    # explanation-only question: every call it makes is "unsure", so the host asks.
                    wider = select_tools(turn.request, self.registry, negation_guard=self.guards.negation_guard,
                                         question_guard=False, previous=turn.groups,
                                         video_active=self._video_active())
                    turn.tool_names = tuple(dict.fromkeys((*turn.tool_names, *wider)))[:MAX_VISIBLE_TOOLS]
                    definitions = self.registry.definitions(turn.tool_names) or None
                    turn.messages += [{"role": "assistant", "content": content}, {"role": "user", "content": _OFFER_NOTE}]
                    continue
                if offer is not None:
                    if offer[2]:
                        # A promise that named no action: never repeat it; say the new reply if it is safe.
                        plain = " ".join(strip_emoji(content).split())
                        safe = plain and not looks_like_tool_text(plain) and not self._risky(plain)
                        said = "".join(state["spoken"])
                        rest = _unsaid(plain, said) if safe else ""
                        if rest or not said.strip():
                            emit(rest or _ASK_WHAT, segment=True)
                    elif not offer[1]:
                        # No specific action: keep the model's question (never a copied "Say yes or no."),
                        # without repeating what was already streamed ("That's great! That's great!").
                        said = "".join(state["spoken"])
                        rest = _unsaid(offer[0], said)
                        if rest or not said.strip():
                            emit(rest or "Okay.", segment=True)
                    self._remember(utterance, "".join(state["spoken"]), turn)
                    return result("answer", "complete", turn)
                if live:
                    if not "".join(state["spoken"]).strip():
                        emit("Sorry, I didn't get a reply. Please try again.")
                        return result("error", "model", turn, ok=False, error="The model returned an empty reply.",
                                      status="error")
                else:
                    attempted = {op.tool for op in turn.operations if op.status != "invalid"}
                    succeeded = {op.tool for op in turn.operations if op.status in {"ok", "unverified", "empty",
                                                                                     "duplicate"}}
                    looked_up = bool(attempted & _KNOWLEDGE_TOOLS)
                    if self._screen_question(turn) and "read_window" not in attempted:
                        if not nudged:
                            # "What's on my screen?" answered without reading it: one nudge to read first.
                            nudged = True
                            if "read_window" not in turn.tool_names:
                                turn.tool_names = ("read_window", *turn.tool_names)[:MAX_VISIBLE_TOOLS]
                                definitions = self.registry.definitions(turn.tool_names)
                            turn.messages += [{"role": "assistant", "content": content},
                                              {"role": "user", "content": _READ_NUDGE}]
                            continue
                        # Still no read: the host reads the window and answers from what it shows.
                        content = self._screen_read(turn) or content
                    unfinished = self._ui_unfinished(turn) if not nudged and self.guards.restate_request else []
                    if unfinished:
                        # "click Format, then Font": Font is showing now and not clicked yet.
                        nudged = True
                        turn.messages += [{"role": "assistant", "content": content}, {"role": "user", "content":
                                          _UI_NUDGE.format(" and ".join(unfinished))}]
                        continue
                    # A looked-up answer may add one caveat ("...may be out of date").
                    reply = (first_sentences(content, 2 if looked_up else 1) if acted
                             else " ".join(strip_emoji(content).split()))
                    if acted and not looked_up:
                        reply = with_unable_part(reply, content)  # "... but I can't delete files." stays.
                    can_look_up = "look_up" in turn.tool_names and not looked_up
                    # "right now" about the user's own PC (a YouTube status, a device reading) is
                    # local, never news: the recency guard is for world knowledge only.
                    local = any(op.status in {"ok", "unverified", "empty"} and op.tool not in _KNOWLEDGE_TOOLS
                                for op in turn.operations) or bool(
                        set(matched_groups(turn.request)) - {"knowledge", "web", "apps", "input"})
                    recent = not local and beyond_model_memory(turn.request, reply, self.now(),
                                                               knowledge_cutoff=self.guards.knowledge_cutoff)
                    cited = self.guards.citation_strip and bool(_WIKI_CLAIM.search(reply))
                    if not nudged and can_look_up and (recent or cited):
                        # Recent events, or a Wikipedia citation without a look-up: look it up first.
                        # Only look_up is offered for this one retry, so the model cannot just talk again.
                        nudged = True
                        definitions = self.registry.definitions(("look_up",))
                        note = _recent_nudge(self.now()) if recent else _WIKI_NUDGE
                        turn.messages += [{"role": "assistant", "content": content}, {"role": "user", "content": note}]
                        continue
                    if not looked_up and nudged and recent and can_look_up:
                        query = None if host_looked else topic_query(turn.request)
                        if query:
                            # The model would not look it up even when asked: the host does, with a short
                            # topic from the question (privacy-checked like any look-up), and the model
                            # answers from the result.
                            host_looked = True
                            host_call = {"function": {"name": "look_up", "arguments": {"query": query}}}
                            continue
                        reply = ("I can't check that right now, and it may be too recent for me to know. "
                                 "I don't want to guess.")
                    found = any(op.tool in _KNOWLEDGE_TOOLS and op.status == "ok" for op in turn.operations)
                    if looked_up and not found and claims_not_happened(reply):
                        reply = "I couldn't find that on Wikipedia, so I don't know."  # Not a stale-memory guess.
                    for tool, outcome in turn.reviews:
                        reply = tool.review(reply, outcome) or reply  # The tool's own check of the answer.
                    if turn.explain and is_refusal(reply):
                        # "how do I lock my screen?" -> "I don't know how": give the steps instead.
                        wider = select_tools(turn.request, self.registry, negation_guard=self.guards.negation_guard,
                                             question_guard=False, previous=turn.groups,
                                             video_active=self._video_active())
                        groups = matched_groups(turn.request)
                        named = [n for n in wider if self.registry.get(n).group in groups]  # Not the fallback set.
                        reply = how_to_answer(named) or reply
                    if web_mismatch(reply, turn.operations):
                        # "Searched on YouTube" when the tool searched DuckDuckGo: say what really happened.
                        reply = host_summary([op.done for op in turn.operations if op.done])
                    if self.guards.citation_strip and not looked_up and _WIKI_CLAIM.search(reply):
                        reply = _WIKI_CLAIM.sub("", reply, count=1).strip()  # Never cite an unchecked source.
                        reply = reply[:1].upper() + reply[1:]
                    undoable = self._undoable()
                    if (not nudged and undoable and "undo" in matched_groups(turn.request)
                            and "undo_last" in turn.tool_names and "undo_last" not in attempted):
                        # "undo that" answered without undoing: one nudge naming what would be undone.
                        nudged = True
                        turn.messages += [{"role": "assistant", "content": content}, {"role": "user", "content":
                                          f"[Noria host: undo_last can undo {undoable}. The user asked to undo it: "
                                          "call undo_last now.]"}]
                        continue
                    if (not nudged and "youtube" in turn.tool_names and "youtube" not in attempted
                            and _NOW_PLAYING.search(turn.request)):
                        # "what's playing?" answered without looking: one nudge to read it from the tab.
                        nudged = True
                        turn.messages += [{"role": "assistant", "content": content}, {"role": "user", "content":
                                          "[Noria host: you can read it. Call youtube with action now_playing, then "
                                          "answer from its result.]"}]
                        continue
                    fitting = self._fitting_tools(turn) if not acted and not nudged else []
                    denied = (denied_tool(reply, self.registry, self.context) if self.interpreting and not acted else None)
                    if denied is not None and not fitting and not nudged and not turn.explain \
                            and self._commanded_request(turn):
                        if denied not in turn.tool_names:
                            turn.tool_names = (denied, *turn.tool_names)[:MAX_VISIBLE_TOOLS]
                            definitions = self.registry.definitions(turn.tool_names)
                        fitting = [denied]
                    if fitting and self.guards.cant_retry and _DENIAL.search(reply.replace("’", "'")):
                        # "that is not a function available to me" while a shown tool does exactly
                        # this kind of action: one nudge to use it (the policy still decides).
                        nudged = True
                        turn.messages += [{"role": "assistant", "content": content},
                                          {"role": "user", "content": _denial_nudge(fitting)}]
                        continue
                    acted_for_real = any(op.status in {"ok", "unverified", "empty"} and not self._read_only(op.tool)
                                         for op in turn.operations)
                    if (self.guards.claim_retry and turn.tool_names and not looked_up and not acted_for_real
                            and _PROMISE.search(reply)):
                        if not nudged:
                            # "I'll open Notepad for you" and no call: one nudge to actually do it.
                            nudged = True
                            turn.messages += [{"role": "assistant", "content": content},
                                              {"role": "user", "content": _QUESTION_NUDGE if speculates(turn.request)
                                               else _PROMISE_NUDGE}]
                            continue
                        # Never promise what did not happen.
                        reply = _UNCHANGED if speculates(turn.request) else "Sorry, I couldn't do that."
                    if (self.guards.claim_retry and turn.tool_names and not looked_up
                            and unsupported_claim(reply, succeeded)):
                        if not nudged:
                            # The model said it did something no tool did. Ask once more.
                            nudged = True
                            note = _QUESTION_NUDGE if speculates(turn.request) else _NUDGE
                            turn.messages += [{"role": "assistant", "content": content}, {"role": "user", "content": note}]
                            continue
                        done = join_phrases([op.done for op in turn.operations])
                        reply = (done + " " if done else "") + "Sorry, I couldn't do " + ("the rest." if done else "that.")
                        if not done and speculates(turn.request):
                            reply = _UNCHANGED  # A question was asked, so there is nothing it "couldn't do".
                    if _HOST_ASK.search(reply):
                        # The host's "Say yes or no." with nothing pending (a yes would do nothing):
                        # the model's yes/no question goes too, and the reply says what really happened.
                        reply = statement_part(without_host_ask(reply)) or (
                            join_phrases([op.done for op in turn.operations]) if acted else
                            "Sorry, I couldn't do that." if self._commanded_request(turn) else "Okay.")
                    if denied is not None:
                        reply = without_denial(reply, self.registry, self.context)
                    failed_ui = self._failed_ui(turn)
                    if failed_ui is not None:
                        # A window action failed and nothing after it worked: the host says what really
                        # happened, never the model's guess or an earlier answer.
                        reply = failed_ui
                    elif _NO_TOOL_CLAIM.search(reply.replace("\u2019", "'")) and nudged \
                            and self._fitting_tools(turn, any_shown=True):
                        # Still "the tools do not support that" after the nudge, though a tool does it.
                        reply = "Sorry, I couldn't do that."
                    worked = [op.done for op in turn.operations if op.status in {"ok", "unverified"} and op.done]
                    if (worked and not any(op.status in {"failed", "denied"} for op in turn.operations)
                            and _UNABLE.search(reply) and steps_asked(turn.request) <= len(worked)):
                        # Everything asked for worked: never "Sorry, I couldn't do the rest." (live: "open the
                        # NoriaTest folder" opened it and said that).
                        reply = host_summary(worked)
                    tried = [op for op in turn.operations if op.status in {"failed", "denied"}]
                    if tried and failed_ui is None and not any(
                            op.status in {"ok", "unverified", "empty", "duplicate"} for op in turn.operations):
                        # Every tool of this turn failed or was refused: the host says why, from this turn's own
                        # results, never the model's words (live: an earlier "Moved the video to 1:10:21" came
                        # back after undo_last failed).
                        last = tried[-1]
                        reply = ("Not done: " + last.message) if last.status == "denied" else last.message
                    if acted and (not reply or _BARE_DONE.match(reply)) and not any(
                            op.status in {"ok", "unverified", "empty"} for op in turn.operations):
                        # Every step failed or was refused: say what went wrong, never "Done.".
                        reply = next((op.message for op in turn.operations if op.status == "failed" and op.message),
                                     "Sorry, I couldn't do that.")
                    if not reply:
                        reply = join_phrases([op.done for op in turn.operations]) or (
                            "Done." if acted else "Sorry, I didn't get a reply. Please try again.")
                    if "recall" in self.registry.names and self._unbacked_memory_claim(reply):
                        from noria.tools.memory import recall_reply
                        reply = recall_reply(getattr(self.context, "memory", None))
                    reply = self._with_memory_note(reply, turn)
                    reply = self._with_countdown(reply)
                    if already and reply.startswith(already):
                        reply = reply[len(already):].strip()  # The streamed start was already spoken.
                    if reply:
                        emit(reply, segment=True)
                self._remember(utterance, "".join(state["spoken"]), turn)
                return result("action" if acted else "answer", "complete", turn)
            for index, call in enumerate(calls):
                function = call.get("function", {})
                name, raw_args = function.get("name"), function.get("arguments")
                # One assistant message per call keeps every result unambiguous
                # for Ollama, even when the model repeats the same tool.
                turn.messages.append({"role": "assistant", "content": content if index == 0 else "",
                                      "tool_calls": [call]})
                if sum(op.status in _EXECUTED for op in turn.operations) >= MAX_OPERATIONS:
                    turn.messages.append(self._tool_message(name, ToolOutcome("failed", "Not run: the step limit was reached.")))
                    turn.operations.append(Operation(str(name), {}, "not_run", "operation limit"))
                    return self._stop_at_limit(turn, utterance, emit, result, state)
                stop = self._handle_call(turn, name, raw_args)
                if stop is not None:
                    kind, question = stop
                    done = join_phrases([op.done for op in turn.operations[first_new:]])
                    lead = ""
                    if offer is not None and offer[2]:
                        # "Press Windows + L. I can lock it for you." keeps the explanation, not the promise.
                        lead = " ".join(s for s in _SENTENCE_END.split(offer[0])
                                        if s.strip() and not self._risky(s) and s.strip() not in already)
                    elif offer is not None and not offer[1]:
                        lead = statement_part(offer[0])
                    lead = _unsaid(lead, "".join(state["spoken"])) if lead else ""
                    emit(" ".join(part for part in (done, lead, question) if part), segment=True)
                    self._remember(utterance, "".join(state["spoken"]))
                    return result(kind, kind, turn, status="waiting")
            reply = self._host_reply(turn)
            if reply is not None:
                # Every step succeeded and nothing needs explaining: the host says what was done,
                # without another model call that would only write "I've done X".
                return self._finish_host(turn, utterance, reply, emit, result)
            if self.guards.restate_request:
                self._remind(turn)

    def _host_reply(self, turn: _Turn) -> str | None:
        """The reply the host can write itself, or None when the model must answer: a look-up,
        a reading, a failure or partial result, a tool's own review, or a request with steps left."""
        ops = turn.operations
        if not ops or turn.reviews or turn.explain:
            return None
        if any(op.status not in {"ok", "duplicate"} or op.tool in _KNOWLEDGE_TOOLS or self._reading(op)
               for op in ops):
            return None
        done = [op.done for op in ops if op.status == "ok" and op.done]
        # Opening an app only to type into it ("write hi in notepad") is not a step of its own.
        opens = bool(_OPEN_VERB.search(turn.request))
        covered = sum(op.steps for op in ops if op.status == "ok" and (opens or op.tool != "launch_app"))
        if not done or covered < steps_asked(turn.words):
            return None
        return self._with_countdown(host_summary(done))

    def _reading(self, op: Operation) -> bool:
        """A read-only call (a tool or, for youtube, an action) whose result the model must report."""
        if op.tool in {"open_file", "open_folder"} and op.done:
            return False  # Opening is an effect the host reports (live: "I did not open your Downloads folder").
        if self._read_only(op.tool):
            return True
        tool = self.registry.get(op.tool)
        try:
            return tool is not None and callable(tool.tier) and tool.tier_for(op.args, self.context) == 0
        except Exception:
            return True

    @staticmethod
    def _with_memory_note(reply: str, turn: _Turn) -> str:
        """A reply after remember or forget always says what changed, in the host's words."""
        notes = [op.done for op in turn.operations
                 if op.tool in {"remember", "forget"} and op.status == "ok" and op.done]
        missing = [note for note in notes if note.casefold() not in reply.casefold()]
        if not missing:
            return reply
        return " ".join(part for part in (join_phrases(missing), reply) if part)

    def _remembered(self, text: str) -> tuple[str, ...]:
        """Memory facts relevant to this request (keyword match; at most 8, about 400 tokens). They
        join the look_up privacy record, so the model cannot send them to Wikipedia."""
        store = getattr(self.context, "memory", None)
        self.last_memory = ()
        if store is None:
            return ()
        try:
            facts = store.relevant_facts(text)
        except Exception:  # noqa: BLE001 - memory trouble never stops a request
            return ()
        from noria.memory.store import private_parts
        for fact in facts:
            self.context.observe(*private_parts(fact.text))
        self.last_memory = tuple(f"{fact.id}: {fact.text}" for fact in facts)
        return tuple(fact.text for fact in facts)

    def _with_countdown(self, reply: str) -> str:
        countdown = self.context.countdown
        if countdown is not None and countdown.fresh:
            countdown.fresh = False
            if "cancel" not in reply.casefold():
                reply += " Say cancel to stop it."
        return reply

    def _finish_host(self, turn: _Turn, utterance: str, reply: str, emit, result) -> AgentTurnResult:
        emit(reply, segment=True, spoken=short_confirmation(reply, turn.operations))
        self._remember(utterance, reply, turn)
        return result("action", "host-reply", turn)

    def _commanded_request(self, turn: _Turn) -> bool:
        """The request is a direct command (polite forms included), not negated."""
        return direct_command(turn.words) and not (self.guards.negation_guard and (
            wants_no_action(turn.request) or wants_no_action(turn.words)))

    # Groups whose tools a capability denial is never nudged towards: a search or a look-up is
    # not what "I can't change the default browser" was refusing.
    _NO_DENIAL_NUDGE = frozenset({"web", "knowledge"})

    def _fitting_tools(self, turn: _Turn, *, any_shown: bool = False) -> list[str]:
        """Action tools of the groups the request's own words name, for a direct command: the shown
        ones, else (``any_shown`` False) the registry's, which are then shown for the nudge."""
        if turn.explain or not self._commanded_request(turn):
            return []
        groups = set(matched_groups(turn.words)) - self._NO_DENIAL_NUDGE
        shown = [name for name in turn.tool_names
                 if not self._read_only(name) and self.registry.get(name).group in groups]
        if shown or any_shown:
            return shown
        hidden = [name for name in self.registry.names if name not in turn.tool_names and not self._read_only(name)
                  and self.registry.get(name).group in groups][:3]
        if hidden:
            keep = [name for name in turn.tool_names][:MAX_VISIBLE_TOOLS - len(hidden)]
            turn.tool_names = (*hidden, *keep)
        return hidden

    def _failed_ui(self, turn: _Turn) -> str | None:
        """The reply when a window (UI) action failed and nothing after it worked: what was done, then
        the tool's own reason (which lists what the window shows)."""
        ui = [index for index, op in enumerate(turn.operations)
              if self.registry.get(op.tool) is not None and self.registry.get(op.tool).group in {"ui", "files"}
              and (not self._read_only(op.tool) or self.registry.get(op.tool).group == "files")]
        if not ui:
            return None
        last = turn.operations[ui[-1]]
        if last.status not in {"failed", "denied"} or any(
                op.status in {"ok", "unverified"} and not self._read_only(op.tool)
                for op in turn.operations[ui[-1] + 1:]):
            return None
        reason = last.message if last.status == "failed" else "Not done: " + last.message
        done = join_phrases([op.done for op in turn.operations[:ui[-1]] if op.status in {"ok", "unverified"} and op.done])
        return f"{done} {reason}".strip() if done else reason

    def _promise_offer(self, turn: _Turn, content: str) -> bool:
        """The model promised an action ("I'll open Notepad for you") without a tool call."""
        text = " ".join(strip_emoji(content).split())
        return (self.guards.claim_retry and self.guards.cant_retry and (bool(turn.tool_names) or turn.explain)
                and bool(_PROMISE.search(text)) and classify_reply(turn.request) is None
                and not (self.guards.negation_guard and wants_no_action(turn.request)))

    def _commanded(self, turn: _Turn, tool) -> bool:
        """The request is a direct command for this tool's group ("lock the screen", or "start it
        over" for youtube while a YouTube tab is connected)."""
        groups = replay_groups(turn.words, matched_groups(turn.words), video_active=self._video_active())
        return (direct_command(turn.words) and tool.group in groups
                and not (self.guards.negation_guard and wants_no_action(turn.request)))

    def _ui_unfinished(self, turn: _Turn) -> list[str]:
        """Parts of a direct UI command not done in this request (at most two): a control the
        user's own words name that the window shows now but was not clicked ("click Format, then
        Font"), or a UI action the words name that was never tried ("scroll down", "put X in the Y
        box"). Only a hint for the model: the policy still decides every action."""
        from noria.agent.policy import control_words
        from noria.agent.selection import TOOL_HINTS
        if (turn.explain or "ui" not in matched_groups(turn.request)
                or not any(direct_command(part) for part in _CLAUSE.split(turn.request) if part.strip())
                or (self.guards.negation_guard and wants_no_action(turn.request))):
            return []
        attempted = {op.tool for op in turn.operations if op.status != "invalid"}
        todo = [f"{name.replace('_', ' ')} ({name})" for name, words in TOOL_HINTS.items()
                if name != "click" and name in turn.tool_names and name not in attempted and words.search(turn.request)]
        read = getattr(self.context, "ui_reads", {}).get(getattr(self.context, "ui_last", None))
        if read is None or "click" not in turn.tool_names:
            return todo[:2]
        said = set(control_words(turn.request).split())
        done = {control_words(str(op.args.get("control", ""))) for op in turn.operations
                if op.tool == "click" and op.status in {"ok", "unverified", "duplicate"}}
        names = []
        for row in read.rows:
            words = control_words(row["name"])
            if (row.get("key") and words and words not in done and set(words.split()) <= said
                    and any(a in row.get("actions", ()) for a in ("invoke", "toggle", "select", "expand"))
                    and f"click {row['name']}" not in names):
                names.append(f"click {row['name']}")
        return (names + todo)[:2]

    def _screen_question(self, turn: _Turn) -> bool:
        """A question about what is on the screen or in a window, which only a read can answer."""
        return (self.guards.screen_guard and "read_window" in self.registry.names
                and bool(_SCREEN_QUESTION.search(turn.request.replace("’", "'")) or _SCREEN_QUESTION.search(turn.words))
                and "page" not in matched_groups(turn.request)  # A web page is read with read_page.
                and not (self.guards.negation_guard and wants_no_action(turn.request)))

    def _screen_read(self, turn: _Turn) -> str | None:
        """For a screen question with no read this turn: the host reads the window (through the
        policy, so secure windows stay refused) and answers from the result."""
        if not self._screen_question(turn) or any(op.tool == "read_window" for op in turn.operations):
            return None
        from noria.tools.ui import read_reply, window_named_in
        args = {"window": window_named_in(turn.request, self.context)} if window_named_in(
            turn.request, self.context) else {}
        call = {"function": {"name": "read_window", "arguments": args}}
        turn.messages.append({"role": "assistant", "content": "", "tool_calls": [call]})
        stop = self._handle_call(turn, "read_window", args)
        if stop is not None:
            return stop[1]
        op = turn.operations[-1]
        if op.status == "denied":
            return "Not done: " + op.message
        return read_reply(self.context, op)

    def _video_active(self) -> bool:
        """The browser extension is connected, so a YouTube tab may be playing."""
        try:
            return bool(getattr(self.context.browser, "connected", ()))
        except Exception:
            return False

    def _may_surface(self, turn: _Turn) -> bool:
        """A written call to a tool that was not shown may become a host question (or a read):
        not after "don't ..." requests or a bare yes/no, which must never lead to an action."""
        return classify_reply(turn.request) is None and not (
            self.guards.negation_guard and wants_no_action(turn.request))

    _ANSWER_FILLER = frozenset({"in", "into", "to", "on", "use", "the", "open", "it", "please", "window", "app",
                                "thanks", "thank", "you", "just"})

    def _named_app(self, text: str) -> str | None:
        """The installed app a short answer names ("Notepad", "in notepad please"), if any."""
        words = [w for w in re.sub(r"[^\w\s+#]", " ", text.casefold()).split() if w not in self._ANSWER_FILLER]
        if not words or len(words) > 3:
            return None
        for name in (" ".join(words), "".join(words)):  # Speech splits names: "note pad".
            match = self.context.apps.find(name)
            if match.kind == "found" and match.entry is not None:
                return match.entry.name
        return None

    def _type_into_answer(self, text: str, dictation: str, app: str, emit, result) -> AgentTurnResult:
        turn = _Turn(text, ("launch_app", "type_text"), [], groups=("apps", "input"))
        self._last_groups = turn.groups
        for name, args in (("launch_app", {"app": app}), ("type_text", {"text": dictation, "app": app})):
            call = {"function": {"name": name, "arguments": {**args, "request": "asked"}}}
            turn.messages.append({"role": "assistant", "content": "", "tool_calls": [call]})
            stop = self._handle_call(turn, name, call["function"]["arguments"])
            if stop is not None:
                emit(" ".join(part for part in (join_phrases([op.done for op in turn.operations]), stop[1]) if part))
                self._remember(text, stop[1], turn)
                return result(stop[0], stop[0], turn, status="waiting")
            if turn.operations[-1].status not in {"ok", "unverified", "duplicate"}:
                break
        done = host_summary([op.done for op in turn.operations])
        failed = next((op.message for op in turn.operations if op.status not in {"ok", "unverified", "duplicate"}), "")
        reply = " ".join(part for part in (done, failed) if part) or "Sorry, I couldn't do that."
        emit(reply)
        self._remember(text, reply, turn)
        return result("action" if done else "answer", "complete", turn)

    def _host_ask_call(self, turn: _Turn, content: str) -> dict | None:
        """The one shown tool call a model-written yes/no question describes, or None.

        Each shown action tool's own phrase (describe) is tried for its plain argument forms:
        no arguments, each ``action`` value, or launch_app with the app the question names. A
        call is made only when exactly one phrase has all its words in the question."""
        questions = _QUESTION.findall(without_host_ask(content)) or [content]
        words = _ask_words(" ".join(questions))
        found = {}
        for name in turn.tool_names:
            tool = self.registry.get(name)
            if tool is None or self._read_only(name) or tool.describe is None:
                continue
            spec = tool.parameters.get("properties", {})
            required = set(tool.parameters.get("required", ())) - {"request"}
            if not required:
                forms = [{}]
            elif required == {"action"} and "enum" in spec.get("action", {}):
                forms = [{"action": value} for value in spec["action"]["enum"]]
            elif required == {"app"} and name == "launch_app":
                opened = re.search(r"\bopen\s+(.+?)\s*\?", " ".join(questions), re.I)
                app = self._named_app(opened.group(1)) if opened else None
                forms = [{"app": app}] if app else []
            else:
                forms = []
            for args in forms:
                try:
                    phrase = tool.describe(args)
                    validate_arguments(tool.parameters, {**args, "request": "unsure"})
                except Exception:
                    continue
                needed = _ask_words(phrase)
                if needed and all(_says(words, word) for word in needed):
                    found.setdefault(phrase, (name, args))
        if len(found) != 1:
            return None
        name, args = next(iter(found.values()))
        request = "asked" if self._commanded_request(turn) and not turn.offer_mode else "unsure"
        return {"function": {"name": name, "arguments": {**args, "request": request}}}

    def _feature_route(self, text: str, emit, result) -> AgentTurnResult | None:
        """Requests the words fully describe, done by code: timers and reminders, math, notes, quick toggles,
        text actions and reading the screen. Every tool call goes through the usual policy."""
        if wants_no_action(text):
            return None
        core = spoken_core(text)
        if "routine" in self.registry.names:
            from noria.tools.routines import routine_route
            args = routine_route(text)
            if args is not None:
                return self._host_call(text, "routine", {**args, "request": "asked"}, ("routines",), emit, result)
        if "read_text" in self.registry.names:
            from noria.tools.text import PASTE_ROUTE, text_route
            if self._text_result and PASTE_ROUTE.match(core):
                # "paste it": the last rewrite or translation goes back where its text came from.
                return self._host_call(text, "paste_text", {"text": self._text_result, "request": "asked"},
                                       ("text",), emit, result)
            task = text_route(core)
            if task is not None:
                handled = self._text_task(text, task, emit, result)
                if handled is not None:
                    return handled
        # "how do I turn on dark mode?" asks for an explanation: only reading routes (lists, status, search)
        # and answers run then, never a change.
        explaining = wants_explanation(text)
        if "reminder" in self.registry.names:
            from noria.tools.reminders import reminder_route
            args = reminder_route(core, self.now())
            if args is not None and not (explaining and args.get("action") != "list"):
                return self._host_call(text, "reminder", {**args, "request": "asked"}, ("timers",), emit, result)
        if "quick_setting" in self.registry.names:
            from noria.tools.toggles import toggle_route
            args = toggle_route(core)
            if args is not None and not (explaining and args.get("state") != "status"):
                return self._host_call(text, "quick_setting", {**args, "request": "asked"}, ("toggles",), emit,
                                       result)
        if "notes" in self.registry.names:
            from noria.tools.notes import notes_route
            args = notes_route(core)
            if args is not None and not (explaining and args.get("action") in ("add", "open")):
                return self._host_call(text, "notes", {**args, "request": "asked"}, ("notes",), emit, result)
        from noria.tools.calc import calc_answer
        answer = calc_answer(core, self.now())
        if answer is not None:
            return self._host_answer(text, answer, emit, result)  # Exact, from code; never the model's guess.
        return None

    def _text_task(self, text: str, task: dict, emit, result) -> AgentTurnResult | None:
        """Read the selection, clipboard or screen (read_text, through the policy), then one model call that
        treats the text as data; "read it" needs no model. A rewrite can be pasted back ("and replace it",
        or "paste it" next)."""
        from noria.tools.text import MAX_READ_ALOUD, REWRITES, SYSTEM, instruction
        source = task["source"]
        args = {"source": "selection" if source == "screen_or_selection" else source, "request": "asked"}
        if source == "screen_or_selection":
            args["fallback"] = "screen"
        if task.get("window") and source != "clipboard":
            from noria.tools.ui import window_named_in
            named = window_named_in(text, self.context)  # Only an app that is open ("in a british accent" is not).
            if named is not None:
                args["window"] = named
        turn = _Turn(text, ("read_text",), [], groups=("text",))
        self._last_groups = ("text",)
        turn.messages.append({"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": "read_text", "arguments": args}}]})
        stop = self._handle_call(turn, "read_text", args)
        if stop is not None:
            emit(stop[1])
            self._remember(text, stop[1], turn)
            return result(stop[0], stop[0], turn, status="waiting")
        op = turn.operations[-1]
        if op.status != "ok" and source == "screen":
            return None  # No text recognised: the model reads the window's controls instead, as before.
        if op.status != "ok":
            emit(op.message)
            self._remember(text, op.message, turn)
            return result("answer", "host-reply", turn)
        data = getattr(self._last_outcome, "data", None) or {}
        content, where = data.get("untrusted_text", ""), data.get("source", source)
        note = " (That was from your clipboard, since nothing was selected.)" if (
            where == "clipboard" and source != "clipboard") else ""
        if task["task"] == "read":
            reply = content if len(content) <= MAX_READ_ALOUD else content[:MAX_READ_ALOUD].rsplit(" ", 1)[0] + "..."
            emit(reply)
            self._remember(text, reply[:300], turn)
            return result("answer", "host-reply", turn)
        ask = instruction(task["task"], language=task.get("language", ""), question=text)
        messages = [{"role": "system", "content": SYSTEM},
                    {"role": "user", "content": f"{ask}\n\n<<<TEXT\n{content}\nTEXT>>>"}]
        try:
            answer, _completion, *_rest = self._model_round(messages, None, None)
        except (OllamaError, OSError) as exc:
            reply = f"I read the text but couldn't work on it: {exc}"
            emit(reply)
            return result("answer", "host-reply", turn, ok=False)
        reply = re.sub(r"^\s*<<<TEXT\s*|\s*TEXT>>>\s*$", "", strip_emoji(answer)).strip()
        reply = reply or "I couldn't do that with this text."
        if task["task"] not in REWRITES:
            emit(reply + note)
            self._remember(text, reply[:300], turn)
            return result("answer", "host-reply", turn)
        self._text_result = reply
        if task.get("paste") and "paste_text" in self.registry.names:
            pasted = {"text": reply, "request": "asked"}
            turn.messages.append({"role": "assistant", "content": "", "tool_calls": [
                {"function": {"name": "paste_text", "arguments": pasted}}]})
            stop = self._handle_call(turn, "paste_text", pasted)
            last = turn.operations[-1]
            if stop is None and last.status in {"ok", "unverified"}:
                emit(reply, spoken="Done. I replaced the text.")
                self._remember(text, "Replaced the text with: " + reply[:300], turn)
                return result("action", "host-reply", turn)
            emit(f"{reply} {stop[1] if stop is not None else last.message}")
            self._remember(text, reply[:300], turn)
            return result("answer", "host-reply", turn)
        emit(reply + note)
        if where == "selection":
            emit("Say 'paste it' to put it in place of the selection.", segment=True)
        self._remember(text, reply[:300], turn)
        return result("answer", "host-reply", turn)

    def _host_answer(self, text: str, reply: str, emit, result) -> AgentTurnResult:
        emit(reply)
        self._remember(text, reply)
        return result("answer", "host-reply", None)

    def _command_route(self, text: str, emit, result) -> AgentTurnResult | None:
        """Host replies needing no model: startup flags and noria memory lines typed into chat, and
        "what do you remember about me?" (the store, listed with ids)."""
        flags = _FLAG.match(text)
        if flags:
            return self._host_answer(text, "That's a startup option. Restart with: noria chat "
                                     + " ".join(flags.group("flags").split()), emit, result)
        has_memory = "recall" in self.registry.names
        cli = _MEMORY_CLI.match(text)
        if cli:
            if not has_memory:
                return self._host_answer(text, "Memory is turned off for this session.", emit, result)
            action, entry_id = cli.group("action").casefold(), cli.group("id")
            if action == "list":
                return self._recall_answer(text, emit, result)
            if action == "clear":
                return self._host_forget(text, "all", emit, result)
            if not entry_id:
                return self._host_answer(text, "Say which one to forget, for example: noria memory forget f1.",
                                         emit, result)
            return self._host_forget(text, entry_id.casefold(), emit, result)
        if has_memory and command_words(text).rstrip("? ") in _RECALL_PHRASES:
            return self._recall_answer(text, emit, result)
        return None

    def _recall_answer(self, text: str, emit, result) -> AgentTurnResult:
        from noria.tools.memory import recall_reply
        return self._host_answer(text, recall_reply(getattr(self.context, "memory", None)), emit, result)

    def _installed_app(self, name: str) -> bool:
        """An installed app has exactly this name ("Spotify"), so "open spotify" means the app."""
        from noria.tools.app_index import executable_stem, normalize
        try:
            match = self.context.apps.find(name)
        except Exception:
            return False
        entry, wanted = match.entry, normalize(name)
        return (match.kind == "found" and entry is not None
                and (normalize(entry.name) == wanted or executable_stem(entry) == wanted.replace(" ", "")))

    def _media_route(self, text: str, emit, result) -> AgentTurnResult | None:
        """Seeks, play / pause and like / dislike the words fully describe, run by the host: a seek to a time is the
        video's (never the media keys, never undo_last), and play / pause always run a tool (live: "pause" after
        "play" got "already paused" from the chat history, and "go back to the 1 hour mark" ran undo_last)."""
        if wants_no_action(text) or wants_explanation(text) or "youtube" not in self.registry.names:
            return None
        from noria.tools.youtube import seek_request
        seek = seek_request(text, video_active=self._video_active())
        if seek is not None:
            return self._host_call(text, "youtube", {**seek, "request": "asked"}, ("browser",), emit, result)
        words = " ".join(re.findall(r"[a-z']+", text.casefold().replace("\u2019", "'")))
        match = _PLAY_PAUSE.match(words)
        if match:
            action = "pause" if match.group("verb") in {"pause", "paws"} else "play"
            what = match.group("what") or ""
            steps = []
            if what in {"video", "youtube", "youtube video", "the video"} or (
                    self._video_active() and what not in {"music", "song", "track", "audio", "spotify"}):
                steps.append(("youtube", {"action": action}))
            if what not in {"video", "youtube", "youtube video"}:
                steps.append(("media", {"action": action}))
            return self._host_steps(text, steps, ("browser", "audio"), emit, result, first_success=True)
        match = _LIKE.match(words)
        if match:
            un = bool(match.group("un"))
            action = "dislike" if match.group("kind").endswith("dislike") else "like"
            return self._host_call(text, "youtube", {"action": action, "on": not un, "request": "asked"},
                                   ("browser",), emit, result)
        return None

    def _close_route(self, text: str, emit, result) -> AgentTurnResult | None:
        """"close chrome" / "close all chrome tabs": close_app for an app that is installed or open (live: "no tools
        available"); "close all" alone: which apps?"""
        words = " ".join(text.replace("\u2019", "'").split())
        if _CLOSE_ALL.match(words):
            question = "Which apps should I close?"
            emit(question)
            self._remember(text, question)
            return result("clarify", "clarify", None, status="waiting")
        match = _CLOSE_APP.match(words)
        if match is None:
            return None
        app = match.group("app").strip()
        if app.casefold() in {"it", "this", "that", "the window", "this window", "the tab", "this tab", "the menu"}:
            return None
        from noria.tools.apps import app_windows
        try:
            known = bool(app_windows(self.context, app)) or self.context.apps.find(app).kind == "found"
        except Exception:  # noqa: BLE001 - an app index problem: leave it to the model
            return None
        if not known:
            return None
        return self._host_call(text, "close_app", {"app": app, "request": "asked"}, ("apps",), emit, result)

    def _host_steps(self, text: str, steps, groups: tuple, emit, result, *,
                    first_success: bool = False) -> AgentTurnResult:
        """Run tool steps the host chose, in order, each through the usual policy; stop at the first one
        that asks, is refused or fails (``first_success``: the first that works; later steps are fallbacks),
        and say what really happened."""
        turn = _Turn(text, tuple(name for name, _args in steps), [], groups=groups)
        self._last_groups = groups
        for name, args in steps:
            args = {**args, "request": "asked"}
            turn.messages.append({"role": "assistant", "content": "",
                                  "tool_calls": [{"function": {"name": name, "arguments": args}}]})
            stop = self._handle_call(turn, name, args)
            if stop is not None:
                done = join_phrases([op.done for op in turn.operations if op.status in {"ok", "unverified"} and op.done])
                reply = (f"{done[:1].upper()}{done[1:].rstrip('.')}. {stop[1]}" if done else stop[1])
                emit(reply)
                self._remember(text, reply, turn)
                return result(stop[0], stop[0], turn, status="waiting")
            op = turn.operations[-1]
            if first_success and op.status in {"ok", "unverified", "empty"}:
                break
            if op.status not in {"ok", "unverified"} and not first_success:
                break
        done = [op.done for op in turn.operations if op.status in {"ok", "unverified"} and op.done]
        last = turn.operations[-1]
        if first_success and last.status == "empty" or (first_success and last.status == "ok" and not last.done):
            emit(last.message)  # "Nothing is playing, so nothing was paused."
            self._remember(text, last.message, turn)
            return result("answer", "host-reply", turn)
        reply = host_summary(done) if done else ""
        if last.status not in {"ok", "unverified"}:
            reason = ("Not done: " + last.message) if last.status == "denied" else last.message
            reply = f"{reply} {reason}".strip()
        worked = [op for op in turn.operations if op.status in {"ok", "unverified"}]
        emit(reply, spoken=short_confirmation(reply, worked) if done and last.status in {"ok", "unverified"} else None)
        self._remember(text, reply, turn)
        return result("action" if done else "answer", "host-reply", turn)

    def _host_call(self, text: str, name: str, args: dict, groups: tuple, emit, result) -> AgentTurnResult:
        """Run one tool call the host chose, through the usual policy, and say what happened."""
        turn = _Turn(text, (name,), [], groups=groups)
        self._last_groups = groups
        call = {"function": {"name": name, "arguments": args}}
        turn.messages.append({"role": "assistant", "content": "", "tool_calls": [call]})
        stop = self._handle_call(turn, name, args)
        if stop is not None:
            emit(stop[1])
            self._remember(text, stop[1], turn)
            return result(stop[0], stop[0], turn, status="waiting")
        op = turn.operations[-1]
        done = op.status in {"ok", "unverified"} and bool(op.done)
        reply = host_summary([op.done]) if done else (op.message or "Sorry, I couldn't do that.")
        if op.status == "denied":
            reply = "Not done: " + op.message
        emit(reply, spoken=short_confirmation(reply, [op]) if done else None)
        self._remember(text, reply, turn)
        return result("action" if done else "answer", "host-reply", turn)

    def _site_fallback(self, turn: _Turn, tool, args: dict, outcome: ToolOutcome):
        """(open_url tool, args, outcome) when an open request reached the wrong tool: launch_app
        found no app with a website's name, or the youtube control tool had no tab or connection."""
        from noria.tools.web import site_url
        url = None
        if tool.name == "launch_app" and outcome.status == "failed" and outcome.message.startswith("No installed app"):
            url = site_url(args.get("app", ""))
        elif (tool.name == "youtube" and outcome.status == "failed" and args.get("action") != "search"
              and _OPEN_VERB.search(turn.request) and re.search(r"\byou\s?tube\b", turn.request, re.I)
              and ("not connected" in outcome.message or "No YouTube tab" in outcome.message)):
            url = "youtube.com"
        site = self.registry.get("open_url")
        if not url or site is None:
            return None
        new_args = {"url": url, "request": "asked"}
        if self.context.policy.decide(site, new_args, self.context).action != "run":
            return None
        return site, new_args, self._run(site, new_args)

    def _unbacked_memory_claim(self, reply: str) -> bool:
        """The reply says it remembers something about the user that neither the memory store nor
        this session's own words contain (live: a refused WiFi password repeated as remembered)."""
        claims = [words for sentence in _SENTENCE_END.split(" ".join(reply.split()))
                  if (words := memory_claim_words(sentence))]
        if not claims:
            return False
        from noria.tools.memory import spoken
        store = getattr(self.context, "memory", None)
        known = [self.context.request]
        if store is not None:
            known += [f"{e.id} {e.text} {spoken(e.text)}" for e in store.entries()]
        known += [m.get("content", "") for m in self.conversation.history if m.get("role") == "user"]
        source = " ".join(known).casefold()
        return any(any(word not in source for word in words) for words in claims)

    def _sensitive_turn(self, user_text: str, turn: _Turn | None) -> bool:
        """A secret or sensitive detail the user asked Noria to remember (refused): it never stays in
        the history the model sees."""
        from noria.memory.safety import secret, sensitive
        refused = turn is not None and any(
            op.tool == "remember" and op.status == "failed" and ("passwords" in op.message or "sensitive" in op.message)
            for op in turn.operations)
        asked = bool(re.search(r"\b(?:remember|save|store|note|keep|memori[sz]e|don'?t\s+forget)\b",
                               user_text.replace("’", "'"), re.I))
        return refused or (asked and (secret(user_text) or sensitive(user_text)))

    def _host_forget(self, text: str, target: str, emit, result) -> AgentTurnResult:
        turn = _Turn(text, ("forget",), [], groups=("memory",))
        self._last_groups = turn.groups
        call = {"function": {"name": "forget", "arguments": {"target": target}}}
        turn.messages.append({"role": "assistant", "content": "", "tool_calls": [call]})
        stop = self._handle_call(turn, "forget", call["function"]["arguments"])
        if stop is not None:
            emit(stop[1])
            self._remember(text, stop[1], turn)
            return result(stop[0], stop[0], turn, status="waiting")
        op = turn.operations[-1]
        done = op.status == "ok"
        reply = (join_phrases([op.done]) if done else
                 "There's nothing I remember to forget." if "No remembered item" in op.message else op.message)
        emit(reply)
        self._remember(text, reply, turn)
        return result("action" if done else "answer", "host-reply", turn)

    def _default_browser(self, text: str, browser: str | None, emit, result) -> AgentTurnResult:
        """'make Brave my default browser': Windows requires the user to choose it, so the host
        explains that and opens Default apps (open_settings, through the usual policy)."""
        from noria.tools.settings import default_browser_reply
        turn = _Turn(text, ("open_settings",), [], groups=("settings",))
        self._last_groups = turn.groups
        call = {"function": {"name": "open_settings", "arguments": {"page": "default_apps", "request": "asked"}}}
        turn.messages.append({"role": "assistant", "content": "", "tool_calls": [call]})
        stop = self._handle_call(turn, "open_settings", call["function"]["arguments"])
        if stop is not None:
            emit(stop[1])
            self._remember(text, stop[1], turn)
            return result(stop[0], stop[0], turn, status="waiting")
        opened = turn.operations[-1].status == "ok"
        reply = default_browser_reply(browser, opened)
        emit(reply)
        self._remember(text, reply, turn)
        return result("action" if opened else "answer", "host-reply", turn)

    def _asked_back(self, turn: _Turn, content: str) -> bool:
        """A plain command, understood for sure, answered with a question instead of a call."""
        return (turn.reading is not None and turn.reading.kind == "do" and turn.reading.sure == "high"
                and self._commanded_request(turn) and "?" in content)

    def _is_offer(self, turn: _Turn, content: str) -> bool:
        """The model asked the user whether to do something while action tools were shown."""
        text = " ".join(strip_emoji(content).split())
        if self.guards.cant_retry and (bool(turn.tool_names) or turn.explain) and _HOST_ASK.search(text):
            return True  # "Putting the PC to sleep? Say yes or no.": the host's phrasing, so always an offer.
        return (self.guards.cant_retry and (bool(turn.tool_names) or turn.explain) and text.endswith("?")
                and bool(_ASKS_PERMISSION.search(text)))

    def _read_only(self, name: str) -> bool:
        tool = self.registry.get(name)
        return tool is not None and not callable(tool.tier) and tool.tier == 0

    def _undoable(self) -> str | None:
        record = self.context.undo.peek()
        return record.description if record is not None else None

    @staticmethod
    def _remind(turn: _Turn) -> None:
        """Restate the request on the newest result, so a small model finishes
        multi-step requests instead of stopping after the first step."""
        message = turn.messages[-1]
        if message.get("role") != "tool":
            return
        body = json.loads(message["content"])
        body["next"] = (f"The user's request was: {turn.request!r}. If any part of it is not done yet, "
                        "call the tool for it now. If a part cannot be done with the available tools, say which "
                        "part and why. Otherwise reply in one sentence.")
        message["content"] = json.dumps(body, ensure_ascii=False)

    def _handle_call(self, turn: _Turn, name, raw_args):
        tool = self.registry.get(name)
        if tool is None or tool.name not in turn.tool_names:
            # Only tools shown for this request can run; visibility is not permission,
            # but invisibility is a firm no.
            turn.messages.append(self._tool_message(str(name), ToolOutcome("failed", f"Unknown tool {name}.")))
            turn.operations.append(Operation(str(name), {}, "invalid", "unknown tool"))
            return None
        if "request" in tool.parameters.get("properties", {}):
            if not turn.offer_mode and self._commanded(turn, tool):
                # "lock the screen": the user asked for exactly this, so it is never "unsure"
                # (the tier still decides whether the host asks first).
                raw_args = _with_request(raw_args, "asked")
            elif turn.offer_mode or not _names_request(raw_args):
                # An offer is never a direct request, and a call that does not say whether the user
                # asked for it is treated as unsure: the host asks instead of guessing.
                raw_args = _with_unsure(raw_args)
        try:
            args = validate_arguments(tool.parameters, raw_args)
        except SchemaError as exc:
            turn.messages.append(self._tool_message(tool.name, ToolOutcome("failed", f"Invalid arguments: {exc}")))
            turn.operations.append(Operation(tool.name, {}, "invalid", str(exc)))
            return None
        if self._other_tool(turn.reading, tool):
            turn.messages.append(self._tool_message(tool.name, ToolOutcome(
                "failed", f"Not done: the user asked to {turn.reading.final}.")))
            turn.operations.append(Operation(tool.name, args, "denied", "That isn't what you asked for."))
            return None
        if tool.name == "type_text" and isinstance(args.get("text"), str):
            from noria.tools.input import reference_only
            from noria.tools.input import quoted_in
            earlier = (self._composed_reply() if reference_only(args["text"])
                       and not quoted_in(args["text"], turn.request, self.context.earlier) else None)
            if earlier is not None:
                # "Write that into Notepad" after Noria wrote a poem, list or draft: that reply is the
                # text. It is not the user's own words, so the policy reads it back and asks first.
                args = {**args, "text": earlier}
        for name in tool.private_args:
            if isinstance(args.get(name), str):
                self.context.typed.append(args[name])  # Kept for the look_up guard, even if not run.
        if self._repeated(turn, tool, args):
            # Small models sometimes repeat a finished step; never do the same thing twice in one request.
            turn.messages.append(self._tool_message(tool.name, ToolOutcome("ok", "Already done; not repeated.")))
            turn.operations.append(Operation(tool.name, args, "duplicate", "repeated call skipped"))
            return None
        if any(op.tool == tool.name and op.args == args and op.status == "failed" and op.effect
               for op in turn.operations):
            # A failed step that still changed something (text that arrived garbled or only in part)
            # is never retried in the same request: repeating it would type the text twice.
            turn.messages.append(self._tool_message(tool.name, ToolOutcome(
                "failed", "Not repeated: the earlier attempt already changed something. Tell the user to check it.")))
            turn.operations.append(Operation(tool.name, args, "duplicate", "repeated failed call skipped"))
            return None
        if "request" in args and args["request"] != "unsure" and tool.tier_for(args, self.context) >= SAFE:
            if turn.explain:
                args = {**args, "request": "unsure"}  # An explanation question never acts directly.
            elif turn.tainted and not self._asked_for(turn, tool, args):
                # Page text arrived this request and the user's own words did not ask for this
                # action: it may have come from the page, so the host asks first.
                if turn.gated:
                    return self._drop(turn, tool, args, "That came from the page, not from you.")
                args = {**args, "request": "unsure"}
        if turn.gated and self._effectful(tool.name):
            args = self._confident_args(turn, tool, args)
            if args is None:
                return None
            if isinstance(args, str):
                turn.messages.pop()  # The question replaces this call.
                return "clarify", args
        decision = self.context.policy.decide(tool, args, self.context)
        if decision.action == DENY:
            turn.messages.append(self._tool_message(tool.name, ToolOutcome("failed", "Not done: " + decision.reason)))
            turn.operations.append(Operation(tool.name, args, "denied", decision.reason))
            return None
        if decision.action == CLARIFY:
            if tool.name == "type_text" and not args.get("app") and decision.question.startswith("Which app"):
                self._awaiting_text = args["text"]  # Typed once the user names the app.
            turn.messages.pop()  # The question replaces this call; the user's answer is a new request.
            return "clarify", decision.question
        if decision.action == CONFIRM:
            turn.detail = decision.detail
            summary = tool.describe(args) if tool.describe is not None else tool.name.replace("_", " ")
            self.gate.offer(PendingAction(tool.name, args, decision.question, self.clock(), turn.request,
                                          turn.messages, turn.tool_names, turn.decisions, list(turn.operations),
                                          start=turn.start, summary=summary, verb=decision.verb,
                                          second=decision.second, reading=turn.reading))
            return "confirm", decision.question
        outcome = self._run(tool, args)
        message_name = tool.name
        fallback = self._site_fallback(turn, tool, args, outcome)
        if fallback is not None:
            tool, args, outcome = fallback  # The result answers the original call (same tool name).
        turn.messages.append(self._tool_message(message_name, outcome))
        turn.operations.append(Operation(tool.name, args, outcome.status, outcome.message, outcome.done, _steps(outcome),
                                         effect=outcome.status == "failed" and isinstance(outcome.data, dict)
                                         and outcome.data.get("partial_effect") is True))
        if isinstance(outcome.data, dict) and "untrusted_page_data" in outcome.data:
            turn.tainted = True
        if tool.review is not None:
            turn.reviews.append((tool, outcome))
        return None

    def _write_reference(self, text: str, place: str, emit, result) -> AgentTurnResult:
        """"Write that into Notepad": Noria's earlier composed reply goes through type_text and its
        read-back question; with no such reply, Noria asks what to write."""
        composed = self._composed_reply()
        if composed is None:
            question = f"What should I write{' into ' + place if place else ''}?"
            emit(question)
            self._remember(text, question)
            return result("clarify", "clarify", None, status="waiting")
        args = {"text": composed, "request": "asked", **({"app": place} if place else {})}
        return self._host_call(text, "type_text", args, ("input",), emit, result)

    def _composed_reply(self, turns: int = 3) -> str | None:
        """The composed part of Noria's most recent plain (no-tool) reply among the last few turns that
        holds a poem, list, email or other draft (tools.input.composed_text), or None."""
        from noria.tools.input import composed_text
        history = self.conversation.history
        starts = [index for index, message in enumerate(history) if message["role"] == "user"]
        for start in reversed(starts[-turns:]):
            end = next((s for s in starts if s > start), len(history))
            replies = history[start + 1:end]
            if any(m["role"] == "tool" or m.get("tool_calls") for m in replies):
                continue  # An action turn's reply reports what happened; it is not composed text.
            composed = composed_text(" ".join(m["content"] for m in replies if m["role"] == "assistant"))
            if composed is not None:
                return composed
        return None

    def _repeated(self, turn: _Turn, tool, args: dict) -> bool:
        """The same call already succeeded in this request. A reading (read_window) may be repeated
        once an action has run since, because the window may have changed."""
        for index in range(len(turn.operations) - 1, -1, -1):
            op = turn.operations[index]
            if op.tool == tool.name and op.args == args and op.status in {"ok", "unverified"}:
                later = turn.operations[index + 1:]
                return not (self._read_only(tool.name) and any(
                    o.status in {"ok", "unverified"} and not self._read_only(o.tool) for o in later))
        return False

    def _asked_for(self, turn: _Turn, tool, args: dict) -> bool:
        """The user's own words ask for this action (not just text a page returned)."""
        if tool.name == "youtube":
            words = _YOUTUBE_ASKS.get(args.get("action"))
            return bool(words and words.search(turn.request))
        if tool.group == "ui":
            # A window control only when the user's own words name it ("click Format, then Font"):
            # window text can never supply the name ("click what it says" is not enough).
            from noria.agent.policy import control_words
            named = control_words(str(args.get("control") or args.get("field") or args.get("keys") or ""))
            said = f" {control_words(turn.request)} "
            if named:
                return all(f" {word} " in said for word in named.split())
            # Nothing named (scroll down): the user's own command for this kind of action.
        # Other tools: the user named this kind of action and the request is a command, not a question.
        return tool.group in matched_groups(turn.request) and direct_command(turn.request)

    def _run(self, tool, args) -> ToolOutcome:
        try:
            outcome = tool.run(args, self.context)
        except Exception:
            what = tool.describe(args) if tool.describe is not None else tool.name.replace("_", " ")
            return ToolOutcome("failed", f"Sorry, something went wrong, so I couldn't {what}.")
        self._last_outcome = outcome
        if outcome.undo is not None and outcome.succeeded:
            self.context.undo.push(outcome.undo)
        if tool.group != "knowledge":
            self._observe(outcome.data)
            if self._read_only(tool.name) or tool.group in {"browser", "page", "ui", "files", "memory"}:
                self.context.saw(outcome.data)
        return outcome

    def _observe(self, data) -> None:
        """Remember window titles and app names tools reported (look_up must not send them)."""
        if isinstance(data, dict):
            for key, value in data.items():
                if key in _OBSERVED_KEYS:
                    self.context.observe(value)
                elif isinstance(value, (list, dict)):
                    self._observe(value)
        elif isinstance(data, list):
            for item in data:
                self._observe(item)

    def _risky(self, sentence: str) -> bool:
        """A sentence that claims or promises an action; while streaming it is held back
        until the claim check has run, because spoken words cannot be taken back."""
        if "<tool_call" in sentence or '"name"' in sentence:
            return True  # A written-out tool call after some text is never spoken either.
        if _HOST_ASK.search(sentence):
            return True  # Only a real pending action says "Say yes or no."; checked before it is spoken.
        if memory_claim_words(sentence):
            return True  # "I remember that ..." is checked against the memory store before it is spoken.
        return self.guards.claim_retry and (unsupported_claim(sentence, set()) or bool(_PROMISE.search(sentence)))

    def _model_round(self, messages, definitions, stream_to):
        """One model decision. Text streams live only before any tool has run, one sentence
        at a time; afterwards it is buffered so only one sentence is spoken.

        Returns (content, completion, held, streamed, claimed): ``held`` means the reply
        starts like a written-out tool call and nothing was streamed; ``claimed`` means a
        sentence claimed or promised an action, so it and the rest were held back and only
        ``streamed`` was spoken.
        """
        guard, parts, completion = AnswerChannelGuard(), [], None
        decided, held, claimed = stream_to is None, False, False
        pending, streamed = "", []

        def release(final: bool) -> None:
            nonlocal pending, claimed
            while pending and not claimed:
                match = _SENTENCE_BREAK.search(pending)
                if match is None and not final:
                    return
                chunk = pending[:match.end()] if match else pending
                if self._risky(chunk):
                    claimed = True
                    return
                stream_to(chunk)
                streamed.append(chunk)
                pending = pending[len(chunk):]

        iterator = self.client.stream_chat(messages, model=self.model, settings=self.settings, tools=definitions)
        try:
            for event in iterator:
                if event.content:
                    visible = guard.feed(event.content)
                    if visible:
                        parts.append(visible)
                        if stream_to is None or held:
                            pass
                        elif not decided:
                            start = "".join(parts).lstrip()
                            if any(prefix.startswith(start) for prefix in _TOOL_TEXT) and len(start) < 16:
                                continue  # Could still become "<tool_call>": wait.
                            decided = True
                            held = start.startswith(_TOOL_TEXT)
                            if not held:
                                pending = "".join(parts)
                                release(False)
                        else:
                            pending += visible
                            release(False)
                if event.done:
                    completion = event
            tail = guard.finish()
            if tail:
                parts.append(tail)
            if stream_to is not None and not held:
                if not decided:
                    held = "".join(parts).lstrip().startswith(_TOOL_TEXT)
                    pending = "" if held else "".join(parts)
                else:
                    pending += tail
                if not held:
                    release(True)
        finally:
            close = getattr(iterator, "close", None)
            if callable(close):
                close()
        if completion is None:
            raise OllamaProtocolError("Ollama ended the reply without completing it.")
        return "".join(parts), completion, held, "".join(streamed), claimed

    def _stop_at_limit(self, turn, utterance, emit, result, state):
        reason = "I stopped there because the task needed too many steps."
        done = join_phrases([op.done for op in turn.operations])
        emit((done + " " if done else "") + reason, segment=True)
        self._remember(utterance, "".join(state["spoken"]))
        return result("limit", "limit", turn, status="limit", reason=reason)

    @staticmethod
    def _tool_message(name: str, outcome: ToolOutcome) -> dict:
        body = {"status": outcome.status, "message": outcome.message, **outcome.data}
        return {"role": "tool", "tool_name": name, "content": json.dumps(body, ensure_ascii=False)}

    def _remember(self, user_text: str, reply: str, turn: _Turn | None = None) -> None:
        """Keep the turn in history. Action turns keep their real tool calls and
        results, so later requests show the model that actions happen through tools."""
        if not user_text.strip() or not reply.strip():
            return
        if looks_like_tool_text(reply):
            reply = "Okay."  # Raw tool-call text never enters history (the model would copy it).
        if self._sensitive_turn(user_text, turn):
            # A refused secret leaves the session: no user words, no tool call holding it, no echo.
            user_text, reply, turn = "[sensitive detail not kept]", "I didn't keep that detail.", None
        exchanges = [] if turn is None else self._exchanges(turn)
        try:
            if not exchanges:
                self.conversation.commit(user_text, reply)
                return
            self.conversation.commit_tool_turn(user_text, *exchanges[0])
            for exchange in exchanges[1:]:
                self.conversation.append_tool_step(*exchange)
            self.conversation.complete_last_turn(reply)
        except ValueError:
            pass  # An oversized turn is simply not retained.

    @staticmethod
    def _exchanges(turn: _Turn) -> list[tuple[dict, list[dict]]]:
        """(assistant call, [result]) pairs of this request, without the step reminders."""
        messages, pairs = turn.messages, []
        for index in range(turn.start, len(messages) - 1):
            call, answer = messages[index], messages[index + 1]
            if call["role"] == "assistant" and call.get("tool_calls") and answer["role"] == "tool":
                body = json.loads(answer["content"])
                body.pop("next", None)
                if body.pop("untrusted_page_data", None) is not None:
                    # Page text (titles, channels) is never kept: it cannot steer later requests.
                    body.pop("note", None)
                    body["untrusted_page_data"] = "[not kept]"
                pairs.append(({"role": "assistant", "content": "", "tool_calls": call["tool_calls"]},
                              [{**answer, "content": json.dumps(body, ensure_ascii=False)}]))
        return pairs


def build_engine(client, *, model: str, settings: GenerationSettings, max_turns: int = 8,
                 max_chars: int = 12000, desktop=None, policy: Policy | None = None,
                 lookup: bool = True, browser=None, memory: bool = True, memory_store=None,
                 files=None, interpreting: bool = True, confident: bool = True) -> AgentEngine:
    """The real session engine: Windows adapter, app index, all tools (look_up unless disabled),
    the browser bridge (real sessions only; tests pass a desktop and get none) and the local memory
    (``memory=False``: --no-memory, no memory tools and nothing read or saved)."""
    from noria.tools import build_registry
    from noria.tools.app_index import AppIndex
    real_desktop = desktop is None
    if desktop is None:
        from noria.tools.win32 import Win32Desktop
        desktop = Win32Desktop()
    apps = AppIndex(desktop.app_entries)
    apps.prewarm()
    from noria.tools.web import read_preferred_browser
    if browser is None and real_desktop:
        from noria.browser.bridge import BrowserBridge
        browser = BrowserBridge().start()  # Never fails: without the pipe it just stays disconnected.
    context = ToolContext(desktop=desktop, apps=apps,
                          policy=policy if policy is not None else Policy.from_user_config(),
                          preferred_browser=read_preferred_browser(), browser=browser)
    if files is None and real_desktop:
        # The user's own places only (noria.files.scope); the Recycle Bin and Explorer through the shell.
        from noria.files.disk import Files
        from noria.files.scope import FileScope
        from noria.files.shell import WindowsShell
        files = Files(FileScope.for_user(), WindowsShell())
    context.files = files
    if memory:
        from noria.memory.store import MemoryError_, MemoryStore
        try:
            context.memory = memory_store if memory_store is not None else MemoryStore()
        except MemoryError_ as exc:
            # A damaged or unreadable file is left untouched; memory is simply off this session.
            import sys
            print(f"Memory is off this session: {exc} (noria memory clear starts over)", file=sys.stderr)
    conversation = Conversation(max_turns=max_turns, max_chars=max_chars, system_prompt=SYSTEM_PROMPT)
    return AgentEngine(client, model=model, settings=settings, registry=build_registry(lookup=lookup, memory=memory),
                       context=context, conversation=conversation, interpreting=interpreting, confident=confident)


__all__ = ["AgentEngine", "AgentTask", "AgentTurnResult", "MAX_DECISIONS", "MAX_OPERATIONS",
           "Operation", "build_engine", "first_sentence", "join_phrases", "strip_emoji"]
