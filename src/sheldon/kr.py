"""Knowledge Representation: a tiny situation-calculus reasoner for superhero names.

An individual is a stack of layers (innermost first): a body, then mutations and costumes.
Events change the stack through effect axioms; a frame axiom decides what survives a
mutation. That frame axiom is exactly Penny's question: "Does he still wear the Batman
suit underneath?"
"""

from __future__ import annotations

from dataclasses import dataclass

from sheldon.lexicon import HEROES

RULES = {
    "R1": "Bitten(x, c) ∧ Radioactive(c) → Mutates(x, c)",
    "R2": "Bitten(x, c) ∧ ¬Radioactive(c) → no change",
    "R3": "TurnsInto(x, c) → Mutates(x, c)",
    "R4": "DisguisedAs(x, c) → Wears(x, c)",
    "F": "Mutates(x, c) ∧ Wears(x, s) ∧ SuitPersists → Wears(x, s) after the mutation",
    "N": "Name(x) = layer names, outermost first, joined by '-' (known heroes keep their name)",
    "CWA": "Radioactive(c) is not stated → assume ¬Radioactive(c)",
}


@dataclass(frozen=True)
class Layer:
    kind: str  # "body" | "mutation" | "costume"
    label: str


State = tuple[Layer, ...]

_HERO_BY_LAYERS: dict[State, str] = {
    tuple(Layer(kind, label) for kind, label in layers): name for name, layers in HEROES.items()
}


@dataclass(frozen=True)
class Bite:
    creature: str
    radioactive: bool | None = None  # None: not stated in the riddle


@dataclass(frozen=True)
class Transform:
    creature: str


@dataclass(frozen=True)
class Disguise:
    costume: str


Event = Bite | Transform | Disguise


@dataclass(frozen=True)
class Riddle:
    start: str
    events: tuple[Event, ...]
    suit_persists: bool | None = None  # Penny's question; None: not stated

    def facts(self) -> list[str]:
        facts = [f"Start(x, {self.start})"]
        for t, event in enumerate(self.events, 1):
            match event:
                case Bite(creature, radioactive):
                    facts.append(f"Bitten(x, {creature}, t{t})")
                    if radioactive is not None:
                        facts.append(f"{'' if radioactive else '¬'}Radioactive({creature})")
                case Transform(creature):
                    facts.append(f"TurnsInto(x, {creature}, t{t})")
                case Disguise(costume):
                    facts.append(f"DisguisedAs(x, {costume}, t{t})")
        if self.suit_persists is not None:
            facts.append(f"{'' if self.suit_persists else '¬'}SuitPersists")
        return facts


@dataclass(frozen=True)
class Step:
    rule: str
    event: Event
    before: str
    after: str
    note: str = ""


@dataclass(frozen=True)
class World:
    suit_persists: bool
    name: str
    state: State
    steps: tuple[Step, ...]


@dataclass(frozen=True)
class Solution:
    riddle: Riddle
    worlds: tuple[World, ...]

    @property
    def depends_on_axiom(self) -> bool:
        return len({w.name for w in self.worlds}) > 1

    @property
    def answer(self) -> str:
        return format_answer({w.suit_persists: w.name for w in self.worlds})


def initial_state(start: str) -> State:
    if start in HEROES:
        return tuple(Layer(kind, label) for kind, label in HEROES[start])
    return (Layer("body", start),)


def name_of(state: State) -> str:
    for k in range(len(state), 0, -1):
        if state[:k] in _HERO_BY_LAYERS:
            core, outer = _HERO_BY_LAYERS[state[:k]], state[k:]
            break
    else:
        core, outer = state[0].label, state[1:]
    return "-".join([layer.label for layer in reversed(outer)] + [core])


def _mutate(state: State, creature: str, suit_persists: bool) -> tuple[State, str]:
    costumes = [layer.label for layer in state if layer.kind == "costume"]
    note = ""
    if costumes and not suit_persists:
        state = tuple(layer for layer in state if layer.kind != "costume")
        note = f"frame axiom (suit off): costume {', '.join(costumes)} removed before the mutation"
    elif costumes:
        note = f"frame axiom (suit on): costume {', '.join(costumes)} stays on underneath"
    return state + (Layer("mutation", creature),), note


def apply(state: State, event: Event, suit_persists: bool) -> tuple[State, str, str]:
    """Apply one event; return the new state, the rule that fired and an explanatory note."""
    match event:
        case Bite(creature, radioactive):
            if radioactive:
                new, note = _mutate(state, creature, suit_persists)
                return new, "R1", note
            note = "closed-world assumption: radioactivity not stated" if radioactive is None else ""
            return state, "R2", note
        case Transform(creature):
            new, note = _mutate(state, creature, suit_persists)
            return new, "R3", note
        case Disguise(costume):
            return state + (Layer("costume", costume),), "R4", ""
    raise TypeError(f"unknown event: {event!r}")


def solve(riddle: Riddle) -> Solution:
    """Reason forward through the events in every world the riddle leaves open."""
    axioms = [riddle.suit_persists] if riddle.suit_persists is not None else [True, False]
    worlds = []
    for suit_persists in axioms:
        state, steps = initial_state(riddle.start), []
        for event in riddle.events:
            before = name_of(state)
            state, rule, note = apply(state, event, suit_persists)
            steps.append(Step(rule, event, before, name_of(state), note))
        worlds.append(World(suit_persists, name_of(state), state, tuple(steps)))
    return Solution(riddle, tuple(worlds))


def format_answer(names: dict[bool, str]) -> str:
    """One name if the worlds agree, otherwise 'suit on: A; suit off: B'."""
    if len(set(names.values())) == 1:
        return next(iter(names.values()))
    return f"suit on: {names[True]}; suit off: {names[False]}"


def explain(solution: Solution) -> str:
    lines = ["Facts:", *(f"  {fact}" for fact in solution.riddle.facts())]
    for world in solution.worlds:
        header = "suit stays on" if world.suit_persists else "suit comes off"
        if len(solution.worlds) == 1:
            header = f"{header} (stated)"
        lines.append(f"World: {header}")
        lines.append(f"  start: {name_of(initial_state(solution.riddle.start))}")
        for step in world.steps:
            note = f"   [{step.note}]" if step.note else ""
            lines.append(f"  {step.rule}: {step.before} → {step.after}{note}")
    if len(solution.worlds) > 1 and not solution.depends_on_axiom:
        lines.append("Both worlds agree: Penny's question doesn't matter here.")
    lines.append(f"Answer: {solution.answer}")
    return "\n".join(lines)
