"""One chat session: Ollama and the action engine, and rendering each engine turn (text and speech)."""

from time import perf_counter
import sys

from noria.brain.ollama import DEFAULT_KEEP_ALIVE, GenerationSettings, OllamaClient, OllamaError

from .diagnostics import (
    _generation_rate, _report_server_metrics, _report_session_settings, _speech_diagnostics, memory_diagnostics,
)


ENGINES = ("new",)  # The legacy engine was removed; "new" remains accepted as a no-op alias.


def _check_engine(engine: str) -> None:
    if engine not in ENGINES:
        raise ValueError("The legacy engine was removed; Noria always uses the action engine.")


def _start(
    *, model: str, timeout: float, settings: GenerationSettings | None, keep_alive: str = DEFAULT_KEEP_ALIVE,
    llm_threads: int | None = None,
) -> tuple[OllamaClient, GenerationSettings] | None:
    """Connect to local Ollama and check the model; None (after a message) on failure."""
    try:
        generation = settings if settings is not None else GenerationSettings()
        # num_thread is sent only when chosen, so Ollama keeps its own default otherwise.
        extra = {} if llm_threads is None else {"num_thread": llm_threads}
        client = OllamaClient(timeout=timeout, keep_alive=keep_alive, **extra)
        info = client.check_model(model)
        client.validate_thinking(model, generation.thinking)
    except (OllamaError, ValueError) as exc:
        print(f"Chat setup error: {exc}", file=sys.stderr)
        return None
    print(f"Local Ollama {info.version}; model {info.name}. Conversation stays in memory.")
    if getattr(info, "thinking_control", "") == "hidden":
        # "hidden" means Noria could not verify these exact weights as non-thinking.
        print("This local model may think before answering (not verified as non-thinking); "
              "the first visible reply may take longer.")
    return client, generation


def _start_agent(client, *, model: str, settings: GenerationSettings, max_turns: int, max_chars: int,
                 lookup: bool = True, memory: bool = True, interpret: bool = True, confident: bool = True):
    """The action engine. Returns None if the desktop adapter cannot start."""
    from noria.agent.loop import build_engine
    try:
        agent = build_engine(client, model=model, settings=settings, max_turns=max_turns, max_chars=max_chars,
                             **({} if lookup else {"lookup": False}), **({} if memory else {"memory": False}),
                             **({} if interpret else {"interpreting": False}), **({} if confident else {"confident": False}))
    except (OSError, ImportError, ValueError) as exc:
        print(f"Action engine setup error: {exc}", file=sys.stderr)
        return None
    return agent


def _start_session(*, model: str, timeout: float, max_turns: int, max_chars: int,
                   settings: GenerationSettings | None, keep_alive: str, llm_threads: int | None,
                   lookup: bool, memory: bool, interpret: bool = True, confident: bool = True):
    """Ollama plus the action engine, or None (after a message) on failure."""
    session = _start(model=model, timeout=timeout, settings=settings, keep_alive=keep_alive,
                     llm_threads=llm_threads)
    if session is None:
        return None
    client, generation = session
    agent = _start_agent(client, model=model, settings=generation, max_turns=max_turns, max_chars=max_chars,
                         lookup=lookup, **({} if memory else {"memory": False}),
                         **({} if interpret else {"interpret": False}), **({} if confident else {"confident": False}))
    if agent is not None:
        _preload_in_background(client, model, generation)
    return agent


def _preload_in_background(client, model: str, settings: GenerationSettings) -> None:
    """Load the model into Ollama while the user types or speaks the first request, so it does not pay for the
    load (live: ~6 s). Same options as every request, so Ollama never reloads it; failures are left to that request."""
    import threading

    def load():
        try:
            client.preload(model, settings)
        except Exception:  # noqa: BLE001 - the first request reports any real problem
            pass

    if hasattr(client, "preload"):
        threading.Thread(target=load, name="noria-model-preload", daemon=True).start()


def _respond_agent(agent, user_text: str, *, diagnostics: bool, speaker=None, wait_for_speech: bool = True):
    """Render one engine turn; the speaker hears exactly what is printed."""
    if speaker is not None:
        speaker.stop()

    def on_text(content):
        print(content, end="", flush=True)

    def on_speech(content):
        if speaker is not None:
            speaker.feed(content)

    print("Noria: ", end="", flush=True)
    result = None
    started = perf_counter()
    try:
        # With a voice, an action that needs no words gets a soft tick instead of "Done." (the text still prints).
        result = agent.respond(user_text, on_text=on_text, on_speech=on_speech,
                               **({"quiet_actions": True} if speaker is not None else {}))
        agent.last_engine_seconds = perf_counter() - started
        if speaker is not None and getattr(result, "quiet", False):
            speaker.play_tick()
        if result.error and not result.text:
            on_speech("Sorry, my language model didn't answer. The screen says what to do.")
    finally:
        if speaker is not None:
            if result is not None and result.completion is not None:
                speaker.note_generation_rate(_generation_rate(result.completion))
            speaker.finish_turn()
    print()
    if result.detail:
        # Shown, never spoken: e.g. the full text a "Go ahead?" read-back summarised.
        for line in result.detail.splitlines():
            print("      " + line)
    if result.error:
        print(f"Chat error ({result.stage}): {result.error}", file=sys.stderr)
    if diagnostics:
        first = f"{result.first_token_seconds:.3f}s" if result.first_token_seconds is not None else "n/a"
        print(f"Ollama: first visible token {first}; complete response {result.total_seconds:.3f}s")
        print(f"Engine: new; chat requests {result.requests}; outcome {result.outcome}; stage {result.stage}")
        for line in memory_diagnostics(agent, result):
            print(line)
        if result.task is not None:
            task = result.task
            steps = ", ".join(f"{op.tool}={op.status}" for op in task.operations) or "none"
            print(f"Task: model decisions {task.decisions}; tool operations {len(task.operations)} ({steps}); "
                  f"status {task.status}")
        _report_session_settings(getattr(agent, "client", None), getattr(agent, "settings", None))
        if result.completion is not None:
            _report_server_metrics(result.completion)
        if speaker is not None and wait_for_speech:
            _speech_diagnostics(speaker, wait=True)
    return result


def _respond_turn(agent, user_text: str, **options):
    """One chat turn; Ctrl+C during the reply cancels only that turn and the chat goes on."""
    try:
        return _respond_agent(agent, user_text, **options)
    except KeyboardInterrupt:
        agent.cancel_pending()
        print("\nResponse cancelled; this turn was not added to history.")
        return None


def _open_speaker(*, speak: bool, tts_engine: str, voice, voice_model_dir, speech_rate: float,
                  tts_threads: int | None = None):
    """Load the voice once per session; missing voices mean text-only, not an error."""
    if not speak:
        return None
    from noria.voice.output import open_speaker
    return open_speaker(engine=tts_engine, voice=voice, model_dir=voice_model_dir, rate=speech_rate,
                        threads=tts_threads)


def _close_speaker(speaker) -> None:
    if speaker is not None:
        speaker.close()
