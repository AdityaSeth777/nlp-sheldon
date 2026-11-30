"""Autocomplete and next-message suggestions.

Autocomplete first looks for a known question that starts with what you've typed. Otherwise a small
4-gram language model with stupid backoff, trained at start-up on the generated riddles, the
knowledge-base questions and the Sheldon set, predicts the rest of your sentence word by word.
"""

from __future__ import annotations

import json
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

from textual.suggester import Suggester

from sheldon.data import SHELDON_SET, read_records
from sheldon.generate import render, sample_riddle
from sheldon.knowledge import KB_PATH
from sheldon.kr import Riddle
from sheldon.lexicon import HEROES

GENERATED = Path(__file__).resolve().parents[2] / "data" / "generated" / "train.jsonl"
START, END = "<s>", "</s>"

SHELDON_RIDDLE = ("If Batman were bitten by a radioactive Man-Bat, and then fought crime disguised as Man-Bat, "
                  "would he be Man-Bat-Man-Bat-Man or simply Man-Bat-Man-Bat-Batman?")


class NGramModel:
    def __init__(self, n: int = 4, backoff: float = 0.4):
        self.n = n
        self.backoff = backoff
        self.counts: dict[tuple[str, ...], Counter] = defaultdict(Counter)
        self.sentences = 0
        self.seconds = 0.0

    def train(self, sentences: list[str]) -> NGramModel:
        started = time.perf_counter()
        for sentence in sentences:
            tokens = [START] * (self.n - 1) + sentence.split() + [END]
            for i in range(self.n - 1, len(tokens)):
                for k in range(self.n):
                    self.counts[tuple(tokens[i - k : i])][tokens[i]] += 1
        self.sentences = len(sentences)
        self.seconds = time.perf_counter() - started
        return self

    def next_words(self, history: list[str], prefix: str = "") -> list[tuple[str, float]]:
        """Candidates for the next word (optionally starting with prefix), from the longest context that has any."""
        padded = [START] * (self.n - 1) + history
        lowered = prefix.lower()
        for k in range(self.n - 1, -1, -1):
            counter = self.counts.get(tuple(padded[len(padded) - k :]) if k else ())
            if not counter:
                continue
            total = sum(counter.values())
            weight = self.backoff ** (self.n - 1 - k)
            found = [(w, weight * c / total) for w, c in counter.items()
                     if (w != END or not prefix) and w.lower().startswith(lowered) and w != START]
            if found:
                return sorted(found, key=lambda x: -x[1])
        return []

    def complete(self, text: str, max_words: int = 30, min_score: float = 0.02) -> str | None:
        words = text.split()
        partial = "" if not text or text[-1].isspace() else words.pop()
        history = list(words)
        tail = ""
        if partial:
            candidates = self.next_words(history, partial)
            if not candidates:
                return None
            word = candidates[0][0]
            tail += word[len(partial):]
            history.append(word)
            if word.endswith(("?", ".")):
                return text + tail
        for _ in range(max_words):
            candidates = self.next_words(history)
            if not candidates or candidates[0][0] == END or candidates[0][1] < min_score:
                break
            word = candidates[0][0]
            tail += ("" if (not tail and text and text[-1].isspace()) else " ") + word
            history.append(word)
            if word.endswith(("?", ".")):
                break
        return text + tail if tail.strip() else None


def known_questions() -> list[str]:
    kb = json.loads(KB_PATH.read_text())
    questions = [q for entry in kb for q in entry["questions"] if len(q) > 8]
    return [SHELDON_RIDDLE] + [r["input"] for r in read_records(SHELDON_SET)] + questions


def corpus(limit: int = 4000, seed: int = 0) -> list[str]:
    sentences = known_questions()
    if GENERATED.exists():
        riddles = [r["input"] for r in read_records(GENERATED)]
        random.Random(seed).shuffle(riddles)
        sentences += riddles[:limit]
    return sentences


class Autocomplete(Suggester):
    def __init__(self, model: NGramModel, questions: list[str]):
        super().__init__(use_cache=True, case_sensitive=True)
        self.model = model
        self.questions = sorted(set(questions), key=len)

    async def get_suggestion(self, value: str) -> str | None:
        if len(value.strip()) < 2 or value.startswith("/"):
            return None
        lowered = value.lower()
        for question in self.questions:
            if question.lower().startswith(lowered) and len(question) > len(value):
                return value + question[len(value):]
        return self.model.complete(value)


def random_riddle(rng: random.Random | None = None) -> str:
    """A short, fresh riddle about a known hero, with Penny's question left open."""
    rng = rng or random.Random()
    riddle = sample_riddle(rng, rng.choice([1, 2]), start=rng.choice(list(HEROES)))
    return render(Riddle(riddle.start, riddle.events, None), rng)


def next_messages(route: str | None, ambiguous: bool = False, entry_id: str | None = None, pronoun: str = "he") -> list[str]:
    """What you might want to say next, given what just happened."""
    if route is None:
        return [SHELDON_RIDDLE, "What can you do?", "Who is Man-Bat?"]
    if route == "riddle" and ambiguous:
        verb = "still wears" if pronoun != "they" else "still wear"
        return [f"Yes, {pronoun} {verb} the suit underneath.", f"No, {pronoun} takes it off.", "Why?"]
    if route in {"riddle", "followup"}:
        return ["Why?", random_riddle(), "What is the frame problem?"]
    if route == "unknown":
        return ["Which heroes do you know?", "What if Spider-Man got bitten by a radioactive wolf?"]
    if route == "knowledge":
        follow = {
            "man_bat": "Which episode is this from?", "episode": "What did Penny ask?",
            "penny_question": "What is the frame problem?", "frame_problem": "What is the closed-world assumption?",
            "transformer": "What is attention?", "attention": "How accurate are you?",
            "t5": "How were you trained?", "results": "Can you handle longer riddles?",
        }.get(entry_id or "")
        return [m for m in [follow, random_riddle(), "How do you work?"] if m]
    return [SHELDON_RIDDLE, "Who made you?", "How does autocomplete work?"]
