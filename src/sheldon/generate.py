"""Synthetic riddle generator. The KR reasoner labels every example, so labels never contradict each other.

Splits are made over *problems* (start, events, suit assumption), not over texts, so a paraphrase
of a test problem can never leak into training. Three test splits probe different kinds of
generalisation:

- test_iid:   new problems from the training distribution
- test_combo: Batman + Man-Bat, a combination never seen in training (Sheldon's riddle lives here)
- test_long:  three events, when training only ever has one or two
"""

from __future__ import annotations

import random
from pathlib import Path

from sheldon.data import SHELDON_SET, read_records, riddle_from_dict, riddle_to_dict, write_records
from sheldon.kr import Bite, Disguise, Event, Layer, Riddle, Transform, name_of, solve
from sheldon.lexicon import (
    BEINGS,
    CREATURES,
    HEROES,
    ORDINARY_WORDS,
    RADIOACTIVE_WORDS,
    is_proper,
    pronoun,
    surface,
)

HELD_OUT_START = "Batman"
HELD_OUT_CREATURE = "Man-Bat"
DEFAULT_SIZES = {"train": 20000, "val": 1000, "test_iid": 1000, "test_combo": 500, "test_long": 500}

_PRONOUNS = {"he": ("he", "his", "him"), "she": ("she", "her", "her"), "it": ("it", "its", "it")}

_EVENT_TEMPLATES = {
    "past": {
        "bite": ["got bitten by {np}", "was bitten by {np}"],
        "transform": ["turned into {np}", "became {np}"],
        "disguise": [
            "fought crime disguised as {np}",
            "fought crime dressed as {np}",
            "fought crime as {np}",
            "put on {costume} to fight crime",
        ],
    },
    "present": {
        "bite": ["gets bitten by {np}", "is bitten by {np}"],
        "transform": ["turns into {np}", "becomes {np}"],
        "disguise": [
            "fights crime disguised as {np}",
            "fights crime dressed as {np}",
            "fights crime as {np}",
            "puts on {costume} to fight crime",
        ],
    },
}
_CONNECTORS = [", and then ", ", then ", " and then ", ", and later "]
_QUESTIONS = {
    "past": {
        "open": ["what would {p} be called?", "what would {poss} name be?", "what would we call {obj}?"],
        "options": ["would {p} be {a} or {b}?", "would {p} be {a} or simply {b}?"],
    },
    "present": {
        "open": ["What is {p} called?", "What is {poss} name?", "What do we call {obj}?"],
        "options": ["Is {p} {a} or {b}?", "Is {p} {a} or simply {b}?"],
    },
}
_AXIOMS = {
    True: [
        "Assume {p} still wears {poss} old suit underneath.",
        "{P} still wears {poss} old suit underneath.",
        "Costumes stay on underneath any transformation.",
        "{P} keeps {poss} old costume on underneath.",
    ],
    False: [
        "Assume {p} takes {poss} old suit off first.",
        "{P} doesn't wear {poss} old suit underneath.",
        "Costumes come off before any transformation.",
        "{P} removes {poss} old costume first.",
    ],
}


def _article(word: str) -> str:
    return "an" if word[0].lower() in "aeiou" else "a"


def _np(name: str, adjective: str | None = None) -> str:
    word = surface(name)
    if adjective:
        return f"{_article(adjective)} {adjective} {word}"
    return word if is_proper(name) else f"{_article(word)} {word}"


def _subject(start: str) -> str:
    return start if start in HEROES else _np(start)


def _creature_of(event: Event) -> str:
    return event.costume if isinstance(event, Disguise) else event.creature


def is_held_out(riddle: Riddle) -> bool:
    return riddle.start == HELD_OUT_START and any(_creature_of(e) == HELD_OUT_CREATURE for e in riddle.events)


def _sample_event(rng: random.Random, creature: str | None = None) -> Event:
    kind = rng.choices(
        ["bite+", "bite-", "bite?", "transform", "disguise"], weights=[0.30, 0.12, 0.08, 0.15, 0.35]
    )[0]
    if creature is None:
        dress_as_person = kind == "disguise" and rng.random() < 0.1
        creature = rng.choice(list(BEINGS) if dress_as_person else CREATURES)
    if kind == "bite+":
        return Bite(creature, True)
    if kind == "bite-":
        return Bite(creature, False)
    if kind == "bite?":
        return Bite(creature, None)
    if kind == "transform":
        return Transform(creature)
    return Disguise(creature)


def sample_riddle(rng: random.Random, depth: int, start: str | None = None) -> Riddle:
    if start is None:
        pool = rng.choices([list(HEROES), list(BEINGS), CREATURES], weights=[0.4, 0.4, 0.2])[0]
        start = rng.choice(pool)
    events = [_sample_event(rng)]
    for _ in range(depth - 1):
        # Re-using the previous creature (bitten by X, then dressed as X) mirrors Sheldon's riddle.
        previous = _creature_of(events[-1])
        reuse = previous if previous in CREATURES and rng.random() < 0.25 else None
        events.append(_sample_event(rng, reuse))
    return Riddle(start, tuple(events), rng.choice([True, False, None]))


def _with_creature(event: Event, creature: str) -> Event:
    match event:
        case Bite(_, radioactive):
            return Bite(creature, radioactive)
        case Transform():
            return Transform(creature)
    return Disguise(creature)


def _sample_combo(rng: random.Random) -> Riddle:
    riddle = sample_riddle(rng, rng.choice([1, 2]), start=HELD_OUT_START)
    events = list(riddle.events)
    i = rng.randrange(len(events))
    events[i] = _with_creature(events[i], HELD_OUT_CREATURE)
    return Riddle(riddle.start, tuple(events), riddle.suit_persists)


def _render_event(rng: random.Random, event: Event, tense: str, first_after_if: bool) -> str:
    match event:
        case Bite(creature, radioactive):
            if radioactive is None:
                np = _np(creature)
            else:
                np = _np(creature, rng.choice(RADIOACTIVE_WORDS if radioactive else ORDINARY_WORDS))
            templates = _EVENT_TEMPLATES[tense]["bite"] + (["were bitten by {np}"] if first_after_if else [])
            return rng.choice(templates).format(np=np)
        case Transform(creature):
            return rng.choice(_EVENT_TEMPLATES[tense]["transform"]).format(np=_np(creature))
        case Disguise(costume):
            costume_np = f"{_article(surface(costume))} {surface(costume)} costume"
            return rng.choice(_EVENT_TEMPLATES[tense]["disguise"]).format(np=_np(costume), costume=costume_np)
    raise TypeError(f"unknown event: {event!r}")


def _distractor(rng: random.Random, riddle: Riddle, gold: str) -> str:
    """A plausible wrong answer: the other world's answer if it differs, else a near miss."""
    if riddle.suit_persists is not None:
        other = solve(Riddle(riddle.start, riddle.events, not riddle.suit_persists)).worlds[0].name
        if other != gold:
            return other
    state = solve(riddle).worlds[0].state
    candidates = [name_of(state[:-1])] if len(state) > 1 else []
    candidates.append(name_of(state + (Layer("mutation", rng.choice(CREATURES)),)))
    return next(c for c in candidates if c != gold)


def render(riddle: Riddle, rng: random.Random) -> str:
    solution = solve(riddle)
    p, poss, obj = _PRONOUNS[pronoun(riddle.start)]
    tense = rng.choice(["past", "present"])
    opener = "If" if tense == "past" else rng.choice(["Suppose", "Imagine", "Say"])

    clause = f"{opener} {_subject(riddle.start)} " + _render_event(rng, riddle.events[0], tense, opener == "If")
    for event in riddle.events[1:]:
        clause += rng.choice(_CONNECTORS) + _render_event(rng, event, tense, False)

    if rng.random() < 0.4:
        if solution.depends_on_axiom:
            a, b = solution.worlds[0].name, solution.worlds[1].name
        else:
            a, b = solution.worlds[0].name, _distractor(rng, riddle, solution.worlds[0].name)
        if rng.random() < 0.5:
            a, b = b, a
        question = rng.choice(_QUESTIONS[tense]["options"]).format(p=p, a=a, b=b)
    else:
        question = rng.choice(_QUESTIONS[tense]["open"]).format(p=p, poss=poss, obj=obj)

    text = f"{clause}, {question}" if tense == "past" else f"{clause}. {question}"
    if riddle.suit_persists is not None:
        text += " " + rng.choice(_AXIOMS[riddle.suit_persists]).format(p=p, P=p.capitalize(), poss=poss)
    return text


def _record(riddle: Riddle, text: str, split: str, i: int) -> dict:
    solution = solve(riddle)
    return {
        "id": f"{split}-{i:05d}",
        "input": text,
        "target": solution.answer,
        **riddle_to_dict(riddle),
        "depth": len(riddle.events),
        "ambiguous": solution.depends_on_axiom,
        "split": split,
    }


def generate(seed: int = 42, sizes: dict[str, int] | None = None) -> dict[str, list[dict]]:
    sizes = {**DEFAULT_SIZES, **(sizes or {})}
    rng = random.Random(seed)
    seen = {riddle_from_dict(r) for r in read_records(SHELDON_SET)}

    def take(n: int, sampler) -> list[Riddle]:
        out, attempts = [], 0
        while len(out) < n:
            attempts += 1
            if attempts > 100 * n + 1000:
                raise ValueError(f"could not find {n} unique riddles; ask for fewer")
            riddle = sampler()
            if riddle not in seen:
                seen.add(riddle)
                out.append(riddle)
        return out

    def iid(depths, weights):
        def sampler():
            while True:
                riddle = sample_riddle(rng, rng.choices(depths, weights)[0])
                if not is_held_out(riddle):
                    return riddle
        return sampler

    n_iid = sizes["train"] + sizes["val"] + sizes["test_iid"]
    pool = take(n_iid, iid([1, 2], [0.3, 0.7]))
    problems = {
        "train": pool[: sizes["train"]],
        "val": pool[sizes["train"] : sizes["train"] + sizes["val"]],
        "test_iid": pool[sizes["train"] + sizes["val"] :],
        "test_combo": take(sizes["test_combo"], lambda: _sample_combo(rng)),
        "test_long": take(sizes["test_long"], iid([3], [1])),
    }
    return {
        split: [_record(r, render(r, rng), split, i) for i, r in enumerate(riddles)]
        for split, riddles in problems.items()
    }


def save(splits: dict[str, list[dict]], out_dir: str | Path) -> None:
    for split, records in splits.items():
        write_records(Path(out_dir) / f"{split}.jsonl", records)


def extend_train(data_dir: str | Path, extra: int, seed: int = 7) -> list[dict]:
    """The existing training set plus `extra` new problems that no existing split contains,
    so a bigger model can be compared on exactly the same test sets."""
    data_dir = Path(data_dir)
    existing = {s: read_records(data_dir / f"{s}.jsonl") for s in DEFAULT_SIZES}
    taken = {riddle_from_dict(r) for records in existing.values() for r in records}
    fresh = generate(seed=seed, sizes={"train": extra + extra // 2, "val": 0, "test_iid": 0,
                                       "test_combo": 0, "test_long": 0})["train"]
    new = [r for r in fresh if riddle_from_dict(r) not in taken][:extra]
    if len(new) < extra:
        raise ValueError(f"only found {len(new)} new problems; ask for fewer")
    return existing["train"] + new
