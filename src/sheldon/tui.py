"""The interactive terminal: chat with Sheldon (and the gang) on the left, watch his brain on the right."""

from __future__ import annotations

import os
import re
import time
import warnings
from pathlib import Path

from rich.console import RenderableType
from rich.text import Text
from textual import work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widget import Widget
from textual.widgets import Button, Footer, Header, Input, Static

from sheldon import persona, views
from sheldon.cast import CAST, YOU, Cast, Character
from sheldon.engine import Sheldon, Turn
from sheldon.llm import LLMUnavailable, pick_model
from sheldon.suggest import next_messages

MODES = ("expanded", "quick")
BOOT_PARTS = ("spacy", "t5", "minilm", "ngram", "llm")

def _vscode_images_enabled() -> bool:
    """VS Code only draws Sixel images when terminal.integrated.enableImages is on in the user settings."""
    candidates = [
        Path.home() / "Library/Application Support/Code/User/settings.json",
        Path.home() / ".config/Code/User/settings.json",
        Path(os.environ.get("APPDATA", "")) / "Code/User/settings.json",
    ]
    pattern = re.compile(r'"terminal\.integrated\.enableImages"\s*:\s*true')
    return any(p.is_file() and pattern.search(p.read_text(errors="ignore")) for p in candidates)


# textual-image asks the terminal what it can draw, which only works before Textual takes over the screen.
def _avatar_widget():
    """Real photos via Sixel or the Kitty graphics protocol. Known image-capable terminals are trusted
    even if they don't answer the capability query; only terminals that can't draw images get name badges."""
    choice = os.environ.get("SHELDON_IMAGES", "auto")
    if choice == "off":
        return None
    try:
        from textual_image.renderable import Image as detected
        from textual_image.renderable.sixel import Image as sixel
        from textual_image.renderable.tgp import Image as tgp
        from textual_image.widget import Image as auto_widget
        from textual_image.widget import SixelImage, TGPImage
    except Exception:
        return None
    if choice == "sixel":
        return SixelImage
    if choice == "kitty":
        return TGPImage
    if detected in (sixel, tgp):
        return auto_widget
    program, term = os.environ.get("TERM_PROGRAM", ""), os.environ.get("TERM", "")
    if program == "vscode" and _vscode_images_enabled():
        return SixelImage
    if program in {"iTerm.app", "WezTerm"}:
        return SixelImage
    if "kitty" in term or program == "ghostty":
        return TGPImage
    return None


AvatarImage = _avatar_widget()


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


def avatar(character: Character) -> Widget:
    if AvatarImage is not None and character.avatar.exists():
        return AvatarImage(character.avatar, classes="avatar")
    badge = Static(character.initials, classes="badge")
    badge.styles.background = character.color
    return badge


class AskInput(Input):
    """Tab accepts the grey suggestion: the autocomplete while typing, or the suggested next message."""

    BINDINGS = [Binding("tab", "accept_suggestion", "Accept suggestion", show=False, priority=True)]
    next_message = ""

    def action_accept_suggestion(self) -> None:
        if not self.value and self.next_message:
            self.value = self.next_message
        else:
            self.cursor_position = len(self.value)
            self.action_cursor_right()
        self.cursor_position = len(self.value)


class SheldonApp(App):
    TITLE = "nlp-sheldon"
    SUB_TITLE = "Apartment 4A"
    CSS = """
    #main { height: 1fr; }
    #left { width: 50%; }
    #chat { height: 1fr; padding: 0 1; border: round $panel; }
    #brain { width: 50%; padding: 0 1; border: round $panel; }
    #choice { height: auto; display: none; padding: 0 1; }
    #choice Button { margin-right: 2; }
    .bubble { height: auto; margin: 1 0 0 0; padding: 0 1; }
    .bubble.you { margin-left: 6; }
    .bubble .avatar { width: 8; height: 4; margin: 0 1 0 0; }
    .bubble .badge { width: auto; min-width: 4; height: 1; padding: 0 1; margin: 0 1 0 0;
                     content-align: center middle; text-style: bold; color: #0d1117; }
    .msg { width: 1fr; height: auto; }
    .stage { height: auto; padding: 0 1; margin: 0 0 1 0; border: round #30363d; border-title-color: #c9d1d9; }
    """
    BINDINGS = [
        Binding("ctrl+s", "skip", "Skip animation", priority=True),
        Binding("ctrl+e", "toggle_mode", "Expanded/quick", priority=True),
        Binding("ctrl+l", "clear", "Clear", priority=True),
        Binding("ctrl+q", "quit", "Quit", priority=True),
    ]

    def __init__(self, t5_path: str = "models/t5-sheldon", mode: str | None = None, pace: float = 1.0):
        _prepare_for_textual()
        super().__init__()
        self.t5_path = t5_path
        self.mode = mode
        self.pace = pace
        self.engine: Sheldon | None = None
        self.cast = Cast()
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
                yield AskInput(placeholder="Sheldon is booting…", id="ask", disabled=True)
            yield VerticalScroll(id="brain")
        yield Footer()

    def on_mount(self) -> None:
        self.query_one("#chat").border_title = "Apartment 4A"
        self.query_one("#brain").border_title = "Sheldon's brain"
        self.say("sheldon", persona.KNOCK)
        self.say("sheldon", persona.GREETING)
        self.boot()

    # ---- chat and brain helpers (UI thread) ----

    def say(self, speaker: str, text: str) -> Static:
        """Post a speech bubble with the speaker's face inside it; return the text part for live updates."""
        character = CAST.get(speaker, YOU)
        message = Static(Text(text), classes="msg")
        bubble = Horizontal(avatar(character), message, classes="bubble you" if character is YOU else "bubble")
        bubble.border_title = character.name
        bubble.styles.border = ("round", character.color)
        bubble.styles.border_title_color = character.color
        chat = self.query_one("#chat", VerticalScroll)
        chat.mount(bubble)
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

    def set_input(self, enabled: bool, placeholder: str | None = None) -> None:
        box = self.query_one("#ask", AskInput)
        box.disabled = not enabled
        if placeholder is not None:
            box.placeholder = placeholder
        elif enabled and box.next_message:
            box.placeholder = f"Tab ↹  {box.next_message}"
        if enabled:
            box.focus()

    def suggest_next(self, messages: list[str]) -> None:
        box = self.query_one("#ask", AskInput)
        box.next_message = messages[0] if messages else ""

    def pause(self, seconds: float) -> None:
        if not self.skip:
            time.sleep(seconds * self.pace * (0.4 if self.mode == "quick" else 1.0))

    def banter(self, lines: list[tuple[str, str]]) -> None:
        for speaker, line in lines:
            self.pause(0.9)
            self.call_from_thread(self.say, speaker, line)

    # ---- boot and the expanded/quick choice ----

    @work(thread=True)
    def boot(self) -> None:
        model = pick_model()[0]
        status = {key: "waiting" for key in BOOT_PARTS}
        stage = self.call_from_thread(self.add_stage, "Boot", views.boot(status, model))

        def progress(component: str, state: str) -> None:
            status[component] = state
            self.call_from_thread(self.update_stage, stage, views.boot(status, model))

        try:
            self.engine = Sheldon(self.t5_path, on_progress=progress)
        except Exception as e:  # surface any load failure in the chat instead of crashing the UI
            self.call_from_thread(self.say, "sheldon", f"I failed to boot, which has never happened before: {e}")
            return
        self.call_from_thread(setattr, self.query_one("#ask", AskInput), "suggester", self.engine.autocomplete)
        if self.engine.t5 is None:
            self.call_from_thread(self.say, "sheldon",
                                  f"My neural network isn't trained yet (no model at {self.t5_path}). "
                                  "Run 'sheldon generate' and 'sheldon train'. My reasoner works regardless.")
        self.banter(self.cast.chime(["greeting"]))
        self.call_from_thread(self.ready)

    def ready(self) -> None:
        if self.mode:
            self.choose(self.mode, announce=False)
            return
        self.say("sheldon", persona.MODE_QUESTION)
        self.set_timer(1.2 * self.pace, lambda: self.say("howard", persona.HOWARD))
        self.set_timer(2.6 * self.pace, self.offer_choice)

    def offer_choice(self) -> None:
        self.say("sheldon", persona.HOWARD_REPLY)
        self.query_one("#choice").display = True
        self.set_input(True, persona.MODE_HINT)

    def choose(self, mode: str, announce: bool = True) -> None:
        self.mode = mode
        self.query_one("#choice").display = False
        self.sub_title = f"Apartment 4A · {mode} version"
        if announce:
            self.say("sheldon", persona.MODE_CHOSEN[mode])
            for speaker, line in self.cast.chime([mode]):
                self.say(speaker, line)
        self.suggest_next(next_messages(None))
        self.set_input(True)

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
                self.say("sheldon", "I asked a binary question. Expanded or quick? It's not a trick. Bazinga is reserved for tricks.")
            return
        if text.startswith("/"):
            self.command(text)
            return
        self.say("you", text)
        self.think(text)

    def command(self, text: str) -> None:
        name = text[1:].split()[0].lower() if len(text) > 1 else ""
        if name in MODES:
            self.choose(name)
        elif name == "help":
            self.say("sheldon", persona.help_text())
        elif name == "clear":
            self.action_clear()
        elif name in {"quit", "exit", "bye"}:
            self.exit()
        else:
            self.say("sheldon", f"'/{name}' is not a command. /help lists the ones that exist. All five of them.")

    # ---- thinking: compute once, then replay the real internals ----

    @work(thread=True, exclusive=True)
    def think(self, text: str) -> None:
        self.busy = True
        self.call_from_thread(self.set_input, False, "Sheldon is thinking… (Ctrl+S skips the animation)")
        try:
            self.run_turn(self.engine.respond(text))
        except Exception as e:  # keep the session alive whatever a component throws
            self.call_from_thread(self.say, "sheldon", f"Something went wrong in my brain: {e}")
        finally:
            self.busy = False
            self.call_from_thread(self.set_input, True)

    def run_turn(self, turn: Turn) -> None:
        self.skip = False
        self.call_from_thread(self.clear_brain)
        for stage in views.stages(turn):
            if self.mode == "quick":
                self.call_from_thread(self.add_stage, stage.title, stage.summary)
                time.sleep(0.1)
                continue
            widget = self.call_from_thread(self.add_stage, stage.title, stage.frames[0][0])
            for body, delay in stage.frames:
                if self.skip:
                    break
                self.call_from_thread(self.update_stage, widget, body)
                time.sleep(delay * self.pace)
            self.call_from_thread(self.update_stage, widget, stage.frames[-1][0])

        reply = turn.reply + (f"\n\n{turn.note}" if turn.note else "")
        if reply:
            self.call_from_thread(self.say, "sheldon", reply)
        self.banter(turn.chimes)
        if turn.followup:
            self.pause(0.6)
            self.call_from_thread(self.say, "sheldon", turn.followup)
        if turn.stream:
            self.stream(turn)
        if turn.pull:
            self.download(turn)
            return
        self.call_from_thread(self.suggest_next, turn.suggestions)

    def stream(self, turn: Turn) -> None:
        stage = self.call_from_thread(self.add_stage, "Language model", views.streaming(turn.handoff.model, 0, 0.0))
        text, chunks, started = "", 0, time.perf_counter()
        bubbles: list[Static] = []

        def render(final: bool = False) -> None:
            for i, (speaker, said) in enumerate(persona.parse_scene(text, partial=not final)):
                if i < len(bubbles):
                    bubbles[i].update(Text(said))
                else:
                    bubbles.append(self.say(speaker, said))

        try:
            for chunk in turn.stream():
                text += chunk
                chunks += 1
                self.call_from_thread(render)
                self.call_from_thread(self.update_stage, stage,
                                      views.streaming(turn.handoff.model, chunks, time.perf_counter() - started))
            self.call_from_thread(render, True)
        except LLMUnavailable as e:
            self.call_from_thread(self.say, "sheldon", persona.llm_error(str(e)))

    def download(self, turn: Turn) -> None:
        model = turn.handoff.model
        stage = self.call_from_thread(self.add_stage, "Download", views.pull_progress(model, "starting…", None, None))
        try:
            for update in turn.pull():
                body = views.pull_progress(model, update.get("status", ""), update.get("completed"), update.get("total"))
                self.call_from_thread(self.update_stage, stage, body)
        except LLMUnavailable as e:
            self.call_from_thread(self.say, "sheldon", persona.llm_error(str(e)))
            return
        self.call_from_thread(self.say, "sheldon", f"{model} is ready. Now, your question. I haven't forgotten it; I never forget anything.")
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
