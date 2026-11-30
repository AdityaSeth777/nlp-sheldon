"""Sheldon's brain: routes each message and records what every component did, so the UI can replay it.

Routing, in order:
1. a pending follow-up (Penny's question, or permission to download the LLM)
2. a riddle → spaCy → names check → KR reasoner (the answer) + T5 (a second opinion)
3. a question the knowledge base can answer (semantic search above a threshold)
4. anything else → a local LLM via Ollama, or an honest "I don't know"

Each turn is tagged with what happened, so the rest of the cast can chime in.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable, Iterator

from sheldon import persona
from sheldon.cast import KB_TAGS, Cast
from sheldon.extract import (
    ExtractionError,
    event_arcs,
    extract_from_doc,
    looks_like_riddle,
    parse,
    suit_answer,
    unknown_names,
)
from sheldon.introspect import T5Introspector, T5Trace
from sheldon.knowledge import Embedder, KnowledgeBase, Retrieval
from sheldon.kr import RULES, Bite, Disguise, Riddle, Solution, explain, solve
from sheldon.lexicon import HEROES, pronoun
from sheldon.llm import installed_models, is_installed, pick_model, pull, stream_chat, total_ram_gb
from sheldon.metrics import normalize
from sheldon.suggest import Autocomplete, NGramModel, corpus, known_questions, next_messages

RESULTS = Path(__file__).resolve().parents[2] / "reports" / "results.json"
_LABELS = {"HERO", "CREATURE", "BEING"}
_YES = {"yes", "y", "yeah", "yep", "sure", "ok", "okay", "go ahead", "do it"}
_NO = {"no", "n", "nope", "nah", "don't", "dont"}


@dataclass
class ReadTrace:
    tokens: list[tuple[str, str, str, str]]  # text, POS, dependency, entity label
    arcs: list[str]
    is_riddle: bool
    unknown: list[str]
    facts: list[str] = field(default_factory=list)


@dataclass
class Handoff:
    model: str
    size: str
    ram_gb: float
    status: str  # "ready" | "offline" | "missing"
    overridden: bool = False


@dataclass
class Turn:
    question: str
    route: str  # riddle | followup | unknown | knowledge | general | pull
    reply: str = ""
    note: str = ""
    followup: str = ""
    read: ReadTrace | None = None
    solution: Solution | None = None
    t5: T5Trace | None = None
    retrieval: Retrieval | None = None
    handoff: Handoff | None = None
    stream: Callable[[], Iterator[str]] | None = None
    pull: Callable[[], Iterator[dict]] | None = None
    retry: str | None = None
    suit_reply: bool | None = None
    tags: list[str] = field(default_factory=list)
    chimes: list[tuple[str, str]] = field(default_factory=list)
    suggestions: list[str] = field(default_factory=list)


class Sheldon:
    def __init__(self, t5_path: str = "models/t5-sheldon", on_progress: Callable[[str, str], None] | None = None,
                 cast_seed: int | None = None):
        progress = on_progress or (lambda component, status: None)
        progress("spacy", "loading")
        parse("Warm up.")
        progress("spacy", "ready")
        progress("t5", "loading")
        self.t5 = T5Introspector(t5_path) if Path(t5_path).exists() else None
        progress("t5", "ready" if self.t5 else "missing")
        progress("minilm", "loading")
        self.kb = KnowledgeBase(Embedder())
        progress("minilm", "ready")
        progress("ngram", "loading")
        self.ngram = NGramModel().train(corpus())
        self.autocomplete = Autocomplete(self.ngram, known_questions())
        progress("ngram", "ready")
        self.ram_gb = total_ram_gb()
        self.model, self.model_size = pick_model(self.ram_gb)
        self.model_overridden = bool(os.environ.get("SHELDON_LLM_MODEL"))
        progress("llm", self.llm_status())
        self.cast = Cast(seed=cast_seed)
        self.last_riddle: Turn | None = None
        self.awaiting: str | None = None
        self.pending_question: str | None = None

    def llm_status(self) -> str:
        installed = installed_models()
        if installed is None:
            return "offline"
        return "ready" if is_installed(self.model, installed) else "missing"

    def respond(self, text: str) -> Turn:
        turn = self._route(text)
        start = turn.solution.riddle.start if turn.solution else ""
        who = pronoun(start) if start else "he"
        has_costume = start in HEROES and any(kind == "costume" for kind, _ in HEROES[start])
        turn.chimes = self.cast.chime(turn.tags, pronoun=who, name=start or "superhero",
                                      suit=f"the {start} suit" if has_costume else "the old costume")
        entry = turn.retrieval.best.entry["id"] if turn.retrieval and turn.retrieval.best else None
        turn.suggestions = next_messages(turn.route, bool(turn.followup), entry, who)
        return turn

    def _route(self, text: str) -> Turn:
        text = text.strip()
        awaiting, self.awaiting = self.awaiting, None
        lowered = text.lower().strip(" .!")
        if awaiting == "suit" and self.last_riddle and (suit := suit_answer(text)) is not None:
            return self._resolve_suit(text, suit)
        if awaiting == "pull" and lowered in _YES:
            return self._pull_turn(text)
        if awaiting == "pull" and lowered in _NO:
            return Turn(text, "general", persona.llm_pull_declined())

        doc = parse(text)
        read = self._read(doc)
        if read.is_riddle:
            if read.unknown:
                return Turn(text, "unknown", persona.unknown(read.unknown), read=read, tags=["unknown"])
            try:
                riddle = extract_from_doc(doc)
            except ExtractionError:
                riddle = None
            if riddle:
                return self._riddle_turn(text, read, riddle)

        retrieval = self.kb.search(text)
        if retrieval.best:
            return self._knowledge_turn(text, read, retrieval)
        return self._general_turn(text, read, retrieval)

    def _read(self, doc) -> ReadTrace:
        tokens = [(t.text, t.pos_, t.dep_, t.ent_type_ if t.ent_type_ in _LABELS else "") for t in doc]
        is_riddle = looks_like_riddle(doc)
        return ReadTrace(tokens, event_arcs(doc), is_riddle, unknown_names(doc) if is_riddle else [])

    def _with_t5(self, turn: Turn, t5_text: str) -> Turn:
        turn.t5 = self.t5.run(t5_text) if self.t5 else None
        if turn.t5:
            agree = normalize(turn.t5.answer) == normalize(turn.solution.answer)
            turn.note = persona.neural_verdict(agree, turn.t5.answer, turn.t5.confidence)
            turn.tags.append("neural" if agree else "neural_wrong")
        return turn

    @staticmethod
    def _riddle_tags(riddle: Riddle) -> list[str]:
        names = {riddle.start} | {e.costume if isinstance(e, Disguise) else e.creature for e in riddle.events}
        tags = ["riddle"]
        if names & {"Batman", "Man-Bat", "Bat"}:
            tags.append("batman")
        if names & {"Spider-Man", "Spider", "Man-Spider"}:
            tags.append("spider")
        if names & {"Catwoman", "Cat"}:
            tags.append("catwoman")
        return tags

    def _riddle_turn(self, text: str, read: ReadTrace, riddle: Riddle) -> Turn:
        solution = solve(riddle)
        read.facts = riddle.facts()
        both = {w.suit_persists: w.name for w in solution.worlds} if solution.depends_on_axiom else None
        who = pronoun(riddle.start)
        turn = Turn(text, "riddle", persona.riddle_answer(solution.answer, both, who), read=read,
                    solution=solution, tags=self._riddle_tags(riddle))
        self._with_t5(turn, text)
        if both:
            turn.tags.insert(0, "suit_open")
            turn.followup = persona.ask_penny(who)
            self.awaiting = "suit"
        self.last_riddle = turn
        return turn

    def _resolve_suit(self, text: str, suit: bool) -> Turn:
        base = self.last_riddle
        riddle = replace(base.solution.riddle, suit_persists=suit)
        solution = solve(riddle)
        read = self._read(parse(text))
        read.facts = riddle.facts()
        turn = Turn(text, "followup", persona.suit_resolved(suit, solution.answer, pronoun(riddle.start)),
                    read=read, solution=solution, suit_reply=suit, tags=["suit_yes" if suit else "suit_no"])
        assumption = "Costumes stay on underneath any transformation." if suit else "Costumes come off before any transformation."
        self._with_t5(turn, f"{base.question} {assumption}")
        turn.question = base.question
        self.last_riddle = turn
        return turn

    def _knowledge_turn(self, text: str, read: ReadTrace, retrieval: Retrieval) -> Turn:
        entry = retrieval.best.entry
        action = entry.get("action")
        if action == "explain_last":
            reply = ("Here is my proof. Try to keep up:\n" + explain(self.last_riddle.solution)) if self.last_riddle else persona.no_riddle_yet()
        elif action == "lexicon":
            reply = persona.lexicon()
        elif action == "help":
            reply = persona.help_text()
        elif action == "rules":
            reply = "My rules, in first-order logic. Frame them if you like:\n" + "\n".join(f"  {k}: {v}" for k, v in RULES.items())
        elif action == "results":
            reply = self._results_text()
        elif action == "llm_info":
            reply = persona.llm_info(self.model, self.model_size, self.ram_gb, self.llm_status(), self.model_overridden)
        else:
            reply = entry["answer"]
        tags = [KB_TAGS[entry["id"]]] if entry["id"] in KB_TAGS else []
        return Turn(text, "knowledge", reply, read=read, retrieval=retrieval, tags=tags)

    def _general_turn(self, text: str, read: ReadTrace, retrieval: Retrieval) -> Turn:
        status = self.llm_status()
        turn = Turn(text, "general", read=read, retrieval=retrieval, handoff=self._handoff(status))
        if status == "offline":
            turn.reply = persona.llm_offline(self.model)
            turn.tags = ["llm_offline"]
        elif status == "missing":
            turn.reply = persona.llm_missing(self.model, self.model_size, self.model_overridden)
            self.awaiting, self.pending_question = "pull", text
        else:
            turn.reply = persona.llm_handoff(self.model, self.ram_gb, self.model_overridden)
            turn.tags = ["llm"]
            messages = persona.scene_messages(text)
            turn.stream = lambda: stream_chat(self.model, messages)
        return turn

    def _handoff(self, status: str) -> Handoff:
        return Handoff(self.model, self.model_size, self.ram_gb, status, self.model_overridden)

    def _pull_turn(self, text: str) -> Turn:
        return Turn(text, "pull", f"Downloading {self.model}. Science requires patience.",
                    handoff=self._handoff("missing"), pull=lambda: pull(self.model), retry=self.pending_question,
                    tags=["download"])

    def _results_text(self) -> str:
        if not RESULTS.exists():
            return "I haven't been evaluated yet. Run 'sheldon evaluate' and ask me again."
        results = json.loads(RESULTS.read_text())
        lines = ["Exact match on riddles I never trained on. Brace yourself:"]
        for system, splits in results.items():
            cells = ", ".join(f"{split} {100 * v['exact_match']:.1f}%" for split, v in splits.items())
            lines.append(f"  • {system}: {cells}")
        lines.append("The reasoner is perfect because it follows rules. The neural network is nearly perfect, "
                     "until riddles get longer than anything it trained on. Much like Howard.")
        return "\n".join(lines)
