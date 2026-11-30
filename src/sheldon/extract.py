"""NLP front-end for the reasoner: riddle text → facts, using spaCy.

Pipeline: tokenisation → POS tagging → dependency parse → lemmas → a rule-based entity ruler for
heroes/creatures/beings → entity merging. Events are read off the dependency tree
("bitten" ← agent "by" ← pobj ENTITY), the suit assumption off sentence-level cues and negation.
"""

from __future__ import annotations

from functools import cache

import spacy
from spacy.tokens import Doc, Span, Token

from sheldon.kr import Bite, Disguise, Event, Riddle, Transform
from sheldon.lexicon import BEINGS, CREATURES, HEROES, ORDINARY_WORDS, RADIOACTIVE_WORDS

_CANONICAL = {name.lower(): name for name in [*HEROES, *CREATURES, *BEINGS]}
_LABELS = {"HERO", "CREATURE", "BEING"}
_ACTIVE_BITE = {"bit", "bites", "bite"}
_TRANSFORM_VERBS = {"turn", "transform", "change", "morph", "mutate"}
_OFF_CUES = {"off", "remove", "ditch", "shed"}
_ON_CUES = {"still", "keep", "stay", "underneath", "under"}
_EVENT_LEMMAS = {"bite", "disguise", "dress", "become", "turn", "transform", "morph", "mutate"}
_RIDDLE_CUES = {"radioactive", "irradiated", "costume", "superhero", "crime"}


class ExtractionError(ValueError):
    pass


@cache
def pipeline() -> spacy.Language:
    nlp = spacy.load("en_core_web_sm")
    ruler = nlp.add_pipe(
        "entity_ruler", before="ner", config={"phrase_matcher_attr": "LOWER", "overwrite_ents": True}
    )
    ruler.add_patterns(
        [{"label": "HERO", "pattern": n} for n in HEROES]
        + [{"label": "CREATURE", "pattern": n} for n in CREATURES]
        + [{"label": "BEING", "pattern": n} for n in BEINGS]
    )
    nlp.add_pipe("merge_entities")
    return nlp


def _name(token: Token) -> str:
    return _CANONICAL[token.text.lower()]


def _radioactivity(token: Token) -> bool | None:
    words = [c.lower_ for c in token.children if c.dep_ == "amod"]
    words += [t.lower_ for t in token.doc[max(token.sent.start, token.i - 3) : token.i]]
    if any(w in RADIOACTIVE_WORDS for w in words):
        return True
    if any(w in ORDINARY_WORDS for w in words):
        return False
    return None


def _suit_assumption(sent: Span) -> bool | None:
    """Read Penny's question off a statement about suits/costumes. Questions don't count."""
    if sent.text.rstrip().endswith("?"):
        return None
    lemmas = {t.lemma_.lower() for t in sent}
    if not lemmas & {"suit", "costume"}:
        return None
    negated = any(t.dep_ == "neg" or t.lower_ == "never" for t in sent)
    if lemmas & _OFF_CUES:
        return negated
    if lemmas & _ON_CUES:
        return not negated
    return None


def _event(token: Token, in_assumption: bool) -> Event | None:
    head, dep, name = token.head, token.dep_, _name(token)
    if dep == "pobj" and head.lower_ == "by" and head.head.lemma_ == "bite":
        return Bite(name, _radioactivity(token))
    if dep == "pobj" and head.lower_ == "into" and head.head.lemma_ in _TRANSFORM_VERBS:
        return Transform(name)
    # With an elided subject ("..., and later becomes a wolf") the parser calls the complement nsubj.
    if head.lemma_ == "become" and (dep in {"attr", "dobj", "acomp", "oprd"} or token.i > head.i):
        return Transform(name)
    if dep == "pobj" and head.lower_ == "as":
        return Disguise(name)
    if head.lemma_ in {"costume", "suit"} and dep in {"compound", "amod", "nmod"}:
        # "the Batman suit" in an assumption refers to the suit he already has, not a new disguise.
        if token.ent_type_ != "HERO" and not in_assumption:
            return Disguise(name)
    return None


def parse(text: str) -> Doc:
    return pipeline()(text)


def extract(text: str) -> Riddle:
    return extract_from_doc(parse(text))


def extract_from_doc(doc: Doc) -> Riddle:
    text = doc.text
    names = [t for t in doc if t.ent_type_ in _LABELS]

    suit_persists = None
    assumption_sents = set()
    for sent in doc.sents:
        if (value := _suit_assumption(sent)) is not None:
            suit_persists = value
            assumption_sents.add(sent.start)

    events: list[tuple[int, Event]] = []
    used: set[int] = set()
    for token in names:
        if event := _event(token, token.sent.start in assumption_sents):
            events.append((token.i, event))
            used.add(token.i)

    # Active voice ("a Man-Bat bit Batman") often trips the parser, so fall back to word order.
    victim = None
    for token in doc:
        if token.lower_ in _ACTIVE_BITE:
            before = [t for t in names if token.sent.start <= t.i < token.i and t.i not in used]
            after = [t for t in names if token.i < t.i < token.sent.end and t.i not in used]
            if before and after:
                biter, victim = before[-1], after[0]
                events.append((biter.i, Bite(_name(biter), _radioactivity(biter))))
                used |= {biter.i, victim.i}

    if not events:
        raise ExtractionError(f"no bite, transformation or disguise found in: {text!r}")
    start = victim or next((t for t in names if t.i not in used), None)
    if start is None:
        raise ExtractionError(f"no starting character found in: {text!r}")
    return Riddle(_name(start), tuple(e for _, e in sorted(events, key=lambda x: x[0])), suit_persists)


def _is_event_word(token: Token) -> bool:
    return token.lemma_ in _EVENT_LEMMAS or token.lower_ in _ACTIVE_BITE


def looks_like_riddle(doc: Doc) -> bool:
    """An event verb plus something superhero-ish: a known name, a riddle cue, or a named actor."""
    costume_talk = any(t.lemma_ in {"costume", "crime"} for t in doc)
    if not any(_is_event_word(t) or (costume_talk and t.lemma_ in {"fight", "put", "wear", "don"}) for t in doc):
        return False
    return any(
        t.ent_type_ in _LABELS
        or t.lower_ in _RIDDLE_CUES
        or (t.pos_ == "PROPN" and t.dep_ in {"nsubj", "nsubjpass", "pobj"})
        for t in doc
    )


def _in_event_role(token: Token) -> bool:
    head, dep = token.head, token.dep_
    if dep == "pobj" and head.lower_ in {"by", "as", "into"} and head.head.lemma_ in _EVENT_LEMMAS | {"fight"}:
        return True
    if head.lemma_ == "become" and (dep in {"attr", "dobj", "acomp", "oprd"} or token.i > head.i):
        return True
    if dep in {"nsubj", "nsubjpass"} and head.lemma_ in _EVENT_LEMMAS | {"fight"}:
        return True
    return dep in {"compound", "amod"} and head.lemma_ in {"costume", "suit"} and head.head.lemma_ != "wear"


def unknown_names(doc: Doc) -> list[str]:
    """Names playing a part in the riddle that the knowledge base has never heard of."""
    found: list[str] = []
    for token in doc:
        if token.ent_type_ in _LABELS:
            # "Wonder Woman" contains a known word, but it is not a known character.
            extra = [c.text for c in token.children if c.dep_ == "compound" and c.pos_ == "PROPN"
                     and c.ent_type_ not in _LABELS]
            if extra:
                found.append(" ".join(extra + [token.text]))
        elif token.pos_ in {"NOUN", "PROPN"} and token.lower_ not in {"crime", "costume", "suit"} and _in_event_role(token):
            found.append(token.text)
    return list(dict.fromkeys(found))


def event_arcs(doc: Doc) -> list[str]:
    """Human-readable dependency paths that justified each extracted event."""
    arcs = []
    for token in doc:
        head = token.head
        if token.ent_type_ not in _LABELS or (token.ent_type_ == "HERO" and head.lemma_ in {"costume", "suit"}):
            continue
        if token.dep_ == "pobj" and head.head is not head:
            arcs.append(f"{head.head.text} ─{head.dep_}→ {head.text} ─pobj→ {token.text}")
        elif head is not token and (head.lemma_ in {"become", "costume", "suit"} or token.dep_ == "nsubjpass"):
            arcs.append(f"{head.text} ─{token.dep_}→ {token.text}")
    return arcs


def suit_answer(text: str) -> bool | None:
    """Read a reply to Penny's question: "yes", "no", "he keeps it on", "he took it off"..."""
    words = [w.strip(",.!?;:") for w in text.lower().split()]
    if not words:
        return None
    if words[0] in {"yes", "yeah", "yep", "yup", "sure", "absolutely", "obviously", "correct"}:
        return True
    if words[0] in {"no", "nope", "nah", "never"}:
        return False
    doc = parse(text)
    negated = any(t.dep_ == "neg" or t.lower_ == "never" for t in doc)
    lemmas = {t.lemma_.lower() for t in doc}
    if lemmas & _OFF_CUES:
        return negated
    if lemmas & (_ON_CUES | {"wear"}):
        return not negated
    return None
