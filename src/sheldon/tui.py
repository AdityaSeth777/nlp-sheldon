"""The interactive terminal: chat with Sheldon on the left, watch his brain work on the right."""

from __future__ import annotations

import os
import time
import warnings

from rich.console import RenderableType
from rich.text import Text
from textual import work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import Button, Footer, Header, Input, Static

from sheldon import persona, views
from sheldon.engine import Sheldon, Turn
from sheldon.llm import LLMUnavailable, pick_model

MODES = ("expanded", "quick")


def _prepare_for_textual() -> None:
    """Textual takes over stdout/stderr, after which multiprocessing can't spawn its resource tracker.
    tqdm's lock needs that tracker, so create it now and keep library progress bars quiet."""
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    from tqdm import tqdm
    from transformers.utils import logging as hf_logging

    tqdm.get_lock()
    hf_logging.disable_progress_bar()
    hf_logging.set_verbosity_error()
    warnings.filterwarnings("ignore")


class SheldonApp(App):
    TITLE = "nlp-sheldon"
    SUB_TITLE = "Apartment 4A"
    CSS = """
    #main { height: 1fr; }
    #left { width: 45%; }
    #chat { height: 1fr; padding: 0 1; border: round $panel; }
    #brain { width: 55%; padding: 0 1; border: round $panel; }
    #choice { height: auto; display: none; padding: 0 1; }
    #choice Button { margin-right: 2; }
    #ask { margin: 0 0 0 0; }
    .msg { height: auto; margin: 1 0 0 0; padding: 0 1; }
    .sheldon { border: round #4f9cf0; border-title-color: #4f9cf0; }
    .you { border: round #8b949e; border-title-color: #8b949e; margin-left: 6; }
    .howard { border: round #f0a23b; border-title-color: #f0a23b; }
    .stage { height: auto; padding: 0 1; margin: 0 0 1 0; border: round #30363d; border-title-color: #c9d1d9; }
    """
    BINDINGS = [
        Binding("ctrl+s", "skip", "Skip animation", priority=True),
        Binding("ctrl+e", "toggle_mode", "Expanded/quick", priority=True),
        Binding("ctrl+l", "clear", "Clear", priority=True),
        Binding("ctrl+q", "quit", "Quit", priority=True),
    ]

    def __init__(self, t5_path: str = "models/t5-sheldon", mode: str | None = None):
        _prepare_for_textual()
        super().__init__()
        self.t5_path = t5_path
        self.mode = mode
        self.engine: Sheldon | None = None
        self.skip = False
        self.busy = False

    def compose(self) -> ComposeResult:
        yield Header()
        with Horizontal(id="main"):
            with Vertical(id="left"):
                yield VerticalScroll(id="chat")
                with Horizontal(id="choice"):
                    yield Button("Expanded version", id="expanded", variant="primary")
                    yield Button("Quick version", id="quick")
                yield Input(placeholder="Sheldon is booting…", id="ask", disabled=True)
            yield VerticalScroll(id="brain")
        yield Footer()

    def on_mount(self) -> None:
        self.query_one("#chat").border_title = "Chat"
        self.query_one("#brain").border_title = "Sheldon's brain"
        self.say("Sheldon", persona.GREETING)
        self.boot()

    # ---- chat and brain helpers (UI thread) ----

    def say(self, speaker: str, text: str) -> Static:
        message = Static(Text(text), classes=f"msg {speaker.lower()}")
        message.border_title = speaker
        chat = self.query_one("#chat", VerticalScroll)
        chat.mount(message)
        chat.scroll_end(animate=False)
        return message

    def add_stage(self, title: str, body: RenderableType) -> Static:
        stage = Static(body, classes="stage")
        stage.border_title = title
        brain = self.query_one("#brain", VerticalScroll)
        brain.mount(stage)
        brain.scroll_end(animate=False)
        return stage

    def update_stage(self, stage: Static, body: RenderableType) -> None:
        stage.update(body)
        self.query_one("#brain", VerticalScroll).scroll_end(animate=False)

    def clear_brain(self) -> None:
        self.query_one("#brain", VerticalScroll).remove_children()

    def set_input(self, enabled: bool, placeholder: str) -> None:
        box = self.query_one("#ask", Input)
        box.disabled = not enabled
        box.placeholder = placeholder
        if enabled:
            box.focus()

    # ---- boot and the expanded/quick choice ----

    @work(thread=True)
    def boot(self) -> None:
        model = pick_model()[0]
        status = {key: "waiting" for key in ("spacy", "t5", "minilm", "llm")}
        stage = self.call_from_thread(self.add_stage, "Boot", views.boot(status, model))

        def progress(component: str, state: str) -> None:
            status[component] = state
            self.call_from_thread(self.update_stage, stage, views.boot(status, model))

        try:
            self.engine = Sheldon(self.t5_path, on_progress=progress)
        except Exception as e:  # surface any load failure in the chat instead of crashing the UI
            self.call_from_thread(self.say, "Sheldon", f"I failed to boot, which has never happened before: {e}")
            return
        if self.engine.t5 is None:
            self.call_from_thread(self.say, "Sheldon",
                                  f"My neural network isn't trained yet (no model at {self.t5_path}). "
                                  "Run 'sheldon generate' and 'sheldon train'. My reasoner works regardless.")
        self.call_from_thread(self.ready)

    def ready(self) -> None:
        if self.mode:
            self.choose(self.mode, announce=False)
            return
        self.say("Sheldon", persona.MODE_QUESTION)
        self.set_timer(1.2, lambda: self.say("Howard", persona.HOWARD))
        self.set_timer(2.6, self.offer_choice)

    def offer_choice(self) -> None:
        self.say("Sheldon", persona.HOWARD_REPLY)
        self.query_one("#choice").display = True
        self.set_input(True, persona.MODE_HINT)

    def choose(self, mode: str, announce: bool = True) -> None:
        self.mode = mode
        self.query_one("#choice").display = False
        self.sub_title = f"Apartment 4A · {mode} version"
        if announce:
            self.say("Sheldon", persona.MODE_CHOSEN[mode])
        self.set_input(True, "Ask Sheldon anything… (/help for commands)")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id in MODES:
            self.choose(event.button.id)

    # ---- input ----

    def on_input_submitted(self, event: Input.Submitted) -> None:
        text = event.value.strip()
        event.input.value = ""
        if not text or self.busy or self.engine is None:
            return
        if self.mode is None:
            choice = text.lower()
            if choice.startswith(("e", "1", "long", "full")):
                self.choose("expanded")
            elif choice.startswith(("q", "2", "short", "fast")):
                self.choose("quick")
            else:
                self.say("Sheldon", "I asked a binary question. Expanded or quick?")
            return
        if text.startswith("/"):
            self.command(text)
            return
        self.say("You", text)
        self.think(text)

    def command(self, text: str) -> None:
        name = text[1:].split()[0].lower() if len(text) > 1 else ""
        if name in MODES:
            self.choose(name)
        elif name == "help":
            self.say("Sheldon", persona.help_text())
        elif name == "clear":
            self.action_clear()
        elif name in {"quit", "exit", "bye"}:
            self.exit()
        else:
            self.say("Sheldon", f"'/{name}' is not a command. /help lists the ones that exist. All five of them.")

    # ---- thinking: compute once, then replay the real internals ----

    @work(thread=True, exclusive=True)
    def think(self, text: str) -> None:
        self.busy = True
        self.call_from_thread(self.set_input, False, "Sheldon is thinking… (Ctrl+S skips the animation)")
        try:
            self.run_turn(self.engine.respond(text))
        except Exception as e:  # keep the session alive whatever a component throws
            self.call_from_thread(self.say, "Sheldon", f"Something went wrong in my brain: {e}")
        finally:
            self.busy = False
            self.call_from_thread(self.set_input, True, "Ask Sheldon anything… (/help for commands)")

    def run_turn(self, turn: Turn) -> None:
        self.skip = False
        self.call_from_thread(self.clear_brain)
        for stage in views.stages(turn):
            if self.mode == "quick":
                self.call_from_thread(self.add_stage, stage.title, stage.summary)
                time.sleep(0.12)
                continue
            widget = self.call_from_thread(self.add_stage, stage.title, stage.frames[0][0])
            for body, delay in stage.frames:
                if self.skip:
                    break
                self.call_from_thread(self.update_stage, widget, body)
                time.sleep(delay)
            self.call_from_thread(self.update_stage, widget, stage.frames[-1][0])

        reply = turn.reply + (f"\n\n{turn.note}" if turn.note else "")
        if reply:
            self.call_from_thread(self.say, "Sheldon", reply)
        if turn.stream:
            self.stream(turn)
        if turn.pull:
            self.download(turn)
        if turn.followup:
            self.call_from_thread(self.say, "Sheldon", turn.followup)

    def stream(self, turn: Turn) -> None:
        message = self.call_from_thread(self.say, "Sheldon", "…")
        stage = self.call_from_thread(self.add_stage, "Language model", views.streaming(turn.handoff.model, 0, 0.0))
        text, chunks, started = "", 0, time.perf_counter()
        try:
            for chunk in turn.stream():
                text += chunk
                chunks += 1
                self.call_from_thread(message.update, Text(text))
                self.call_from_thread(self.update_stage, stage, views.streaming(turn.handoff.model, chunks, time.perf_counter() - started))
        except LLMUnavailable as e:
            self.call_from_thread(message.update, Text(persona.llm_error(str(e))))

    def download(self, turn: Turn) -> None:
        model = turn.handoff.model
        stage = self.call_from_thread(self.add_stage, "Download", views.pull_progress(model, "starting…", None, None))
        try:
            for update in turn.pull():
                body = views.pull_progress(model, update.get("status", ""), update.get("completed"), update.get("total"))
                self.call_from_thread(self.update_stage, stage, body)
        except LLMUnavailable as e:
            self.call_from_thread(self.say, "Sheldon", persona.llm_error(str(e)))
            return
        self.call_from_thread(self.say, "Sheldon", f"{model} is ready. Now, your question.")
        if turn.retry:
            self.run_turn(self.engine.respond(turn.retry))

    # ---- key bindings ----

    def action_skip(self) -> None:
        self.skip = True

    def action_toggle_mode(self) -> None:
        if self.mode:
            self.choose("quick" if self.mode == "expanded" else "expanded")

    def action_clear(self) -> None:
        self.query_one("#chat", VerticalScroll).remove_children()
        self.clear_brain()


def run(t5_path: str = "models/t5-sheldon", mode: str | None = None) -> None:
    SheldonApp(t5_path, mode).run()
