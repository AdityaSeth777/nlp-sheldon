"""Turn a recorded Turn into "brain" stages: a list of animation frames (expanded) or one summary (quick).
Every number shown comes from the real computation."""

from __future__ import annotations

from dataclasses import dataclass, field

from rich.console import Group, RenderableType
from rich.text import Text

from sheldon.engine import Turn
from sheldon.kr import Bite, Disguise, Transform
from sheldon.lexicon import ANIMALS, BEINGS, HEROES, HYBRIDS
from sheldon.llm import MODEL_TIERS

ACCENT = "#4f9cf0"
ENTITY = "#f0a23b"
GOOD = "#3fb950"
BAD = "#f85149"
MUTED = "grey58"
HOT = "bold #0d1117 on #4f9cf0"
SPARKS = "▁▂▃▄▅▆▇█"
EIGHTHS = " ▏▎▍▌▋▊▉"


@dataclass
class Stage:
    title: str
    summary: RenderableType
    frames: list[tuple[RenderableType, float]] = field(default_factory=list)


def bar(value: float, width: int = 18, style: str = ACCENT) -> Text:
    value = max(0.0, min(1.0, value))
    full, rem = divmod(round(value * width * 8), 8)
    return Text("█" * full + (EIGHTHS[rem] if rem else ""), style=style).append(" " * (width - full - (1 if rem else 0)))


def spark(values: list[float], style: str = ACCENT) -> Text:
    lo, hi = min(values), max(values)
    span = (hi - lo) or 1.0
    return Text("".join(SPARKS[int((v - lo) / span * (len(SPARKS) - 1))] for v in values), style=style)


def visible(piece: str) -> str:
    """Make whitespace and invisible characters (soft hyphens, etc.) visible."""
    if piece.isprintable() and piece.strip():
        return piece
    return repr(piece)[1:-1] if piece.strip() else "␣"


def line(*parts: str | Text | tuple[str, str]) -> Text:
    text = Text()
    for part in parts:
        if isinstance(part, tuple):
            text.append(part[0], style=part[1])
        else:
            text.append(part)
    return text


def stages(turn: Turn) -> list[Stage]:
    out = []
    if turn.read:
        out.append(_reading(turn))
    if turn.route == "unknown":
        out.append(_knowledge_check(turn))
    if turn.route == "followup":
        out.append(_penny(turn))
    if turn.solution:
        out.append(_reasoning(turn))
    if turn.t5:
        out.append(_neural(turn))
    if turn.solution and turn.t5:
        out.append(_verdict(turn))
    if turn.retrieval:
        out.append(_understanding(turn))
    if turn.handoff and turn.route == "general":
        out.append(_handoff(turn))
    for i, stage in enumerate(out, 1):
        stage.title = f"{i} · {stage.title}"
    return out


def _reading(turn: Turn) -> Stage:
    read = turn.read
    unknown = {w for name in read.unknown for w in name.split()}

    def chips(n: int) -> Text:
        text = Text()
        for word, pos, dep, ent in read.tokens[:n]:
            style = BAD if word in unknown else ENTITY if ent else ""
            text.append(word, style=f"bold {style}" if style else "")
            text.append(f"/{pos} ", style=MUTED)
        return text

    header = line(("spaCy en_core_web_sm", "bold"), " · tokens → POS tags → dependency parse → entity ruler")
    frames = []
    n = len(read.tokens)
    step = max(1, -(-n // 4))
    for k in range(step, n + step, step):
        frames.append((Group(header, Text(), chips(min(k, n))), 0.15))

    ents = [(w, e) for w, _, _, e in read.tokens if e]
    body = [header, Text(), chips(n), Text()]
    if ents:
        entities = Text("Entities: ")
        for word, label in ents:
            entities.append(f"{word} ", style=f"bold {ENTITY}").append(f"{label.lower()}  ", style=MUTED)
        body.append(entities)
    else:
        body.append(line(("No known heroes, creatures or people.", MUTED)))
    frames.append((Group(*body), 0.3))
    if read.arcs:
        body += [Text(), line(("Dependency paths that define events:", "bold"))]
        for arc in read.arcs:
            body.append(line("  ", (arc, ACCENT)))
            frames.append((Group(*body), 0.25))
    if read.unknown:
        body.append(line(("Unknown names: ", "bold"), (", ".join(read.unknown), f"bold {BAD}")))
    if turn.route == "followup":
        verdict = ("→ a reply to Penny's question about the last riddle", GOOD)
    elif read.unknown:
        verdict = ("→ a riddle, but with names I don't know", BAD)
    elif read.is_riddle:
        verdict = ("→ a riddle: hand it to the reasoner", GOOD)
    else:
        verdict = ("→ not a riddle: try the knowledge base", MUTED)
    body += [Text(), line(verdict)]
    frames.append((Group(*body), 0.4))

    names = [part for w, _ in ents for part in ((w, f"bold {ENTITY}"), " ")]
    summary = line(f"{n} tokens · ", *(names + ["· "] if names else []), verdict)
    return Stage("Reading (spaCy)", summary, frames)


def _knowledge_check(turn: Turn) -> Stage:
    known = line(f"Known: {len(HEROES)} heroes, {len(BEINGS)} people, {len(ANIMALS) + len(HYBRIDS)} creatures")
    rows = [known, Text()] + [line("  ✗ ", (name, f"bold {BAD}"), ("  not in my lexicon", MUTED)) for name in turn.read.unknown]
    rows += [Text(), line(("→ no data, so no guess", BAD))]
    frames = [(Group(*rows[: i + 1]), 0.35) for i in range(len(rows))]
    return Stage("Knowledge check", line(("✗ ", BAD), ", ".join(turn.read.unknown), (" unknown → no guess", MUTED)), frames)


def _penny(turn: Turn) -> Stage:
    value = "SuitPersists" if turn.suit_reply else "¬SuitPersists"
    frames = [
        (line("You answered Penny's question: ", (f"'{turn.read.tokens[0][0] if turn.read.tokens else ''}…'", "bold")), 0.4),
        (Group(line("You answered Penny's question."), line("New fact: ", (value, f"bold {ACCENT}"))), 0.5),
        (Group(line("You answered Penny's question."), line("New fact: ", (value, f"bold {ACCENT}")),
               line(("→ only one possible world remains", GOOD))), 0.6),
    ]
    return Stage("Penny's question", line("New fact: ", (value, f"bold {ACCENT}")), frames)


def _event_word(event) -> str:
    match event:
        case Bite(c, r):
            return f"bitten by {'radioactive ' if r else 'ordinary ' if r is False else ''}{c}"
        case Transform(c):
            return f"turns into {c}"
        case Disguise(c):
            return f"disguised as {c}"
    return ""


def _reasoning(turn: Turn) -> Stage:
    solution = turn.solution
    facts = [line(("Facts", "bold"))] + [line("  ", (f, ACCENT)) for f in turn.read.facts or solution.riddle.facts()]
    frames = [(Group(*facts), 0.6)]
    body = facts[:]
    for world in solution.worlds:
        title = "World: suit stays on" if world.suit_persists else "World: suit comes off"
        if len(solution.worlds) == 1:
            title += " (stated)"
        body += [Text(), line((title, "bold"))]
        frames.append((Group(*body), 0.3))
        for step in world.steps:
            body.append(line("  ", (f"{step.rule}", f"bold {ENTITY}"), f"  {step.before} → ", (step.after, "bold")))
            if step.note:
                body.append(line("      ", (step.note, MUTED)))
            frames.append((Group(*body), 0.4))
    body += [Text(), line("Answer: ", (solution.answer, f"bold {GOOD}"))]
    frames.append((Group(*body), 0.4))
    names = " | ".join(f"{'on' if w.suit_persists else 'off'}: {w.name}" for w in solution.worlds) \
        if solution.depends_on_axiom else solution.answer
    summary = line(f"{len(solution.riddle.events)} events · ",
                   f"{sum(len(w.steps) for w in solution.worlds)} rule firings · ", (names, f"bold {GOOD}"))
    return Stage("Reasoning (knowledge representation)", summary, frames)


def diagram(active: str | None = None, layer: int = 0) -> Text:
    def block(name: str, on: bool) -> tuple[str, str]:
        return (f" {name} ", HOT if on else ACCENT)

    enc = [block(f"E{i}", active == "encode" and i <= layer) for i in range(1, 7)]
    dec = [block(f"D{i}", active == "decode") for i in range(6, 0, -1)]
    top = line(("riddle ", MUTED), "─▶", block("tokenize", active == "tokenize"), "─▶", block("embed", active == "embed"), "─▶",
               *[p for b in enc for p in (b, "─")], "┐")
    label = "cross-attention "
    # Keep the label inside the diagram's own width so it never wraps in a narrow panel.
    mid = line(" " * (top.cell_len - 1 - len(label)), (label, MUTED), "│")
    bottom = line(("answer ", MUTED), "◀─", block("softmax", active == "decode"), "◀─",
                  *[p for b in dec for p in (b, "─")])
    bottom.append("─" * (top.cell_len - 1 - bottom.cell_len) + "┘")
    return Text("\n").join([top, mid, bottom])


def _neural(turn: Turn) -> Stage:
    t5 = turn.t5
    cfg = t5.config
    head = line(("T5-small, fine-tuned", "bold"),
                f" · {cfg['params'] / 1e6:.1f}M parameters · {cfg['encoder_layers']}+{cfg['decoder_layers']} layers · "
                f"{cfg['heads']} heads · {cfg['d_model']}-d · vocab {cfg['vocab']:,}")
    frames = []

    pieces = Text()
    for piece, token_id in list(zip(t5.pieces, t5.ids))[:48]:
        pieces.append(piece, style="bold").append(f"·{token_id} ", style=MUTED)
    tokenize = [line(("SentencePiece", "bold"), f" splits the riddle into {len(t5.pieces)} subword pieces (▁ = start of a word):"), pieces]
    frames.append((Group(head, Text(), diagram("tokenize"), Text(), *tokenize), 0.9))

    embed = [line(("Embedding", "bold"), f": each piece becomes a vector of {cfg['d_model']} learned numbers (first 24 shown)")]
    for word, values in t5.embeddings:
        embed.append(line(f"  {word[:14]:<14} ", spark(values)))
    frames.append((Group(head, Text(), diagram("embed"), Text(), *embed), 0.9))

    layers = [line(("Encoder", "bold"), ": self-attention lets every word look at every other word, layer by layer")]
    for info in t5.layers:
        changed = Text()
        for word, value in info.most_changed:
            changed.append(f"{word} ", style="bold").append_text(bar(value, 6)).append("  ")
        a, b, w = info.strongest_link
        layers.append(line(f"  E{info.index} ", ("rewrote ", MUTED), changed))
        layers.append(line("     ", ("strongest link ", MUTED), (a, "bold"), " → ", (b, "bold"), (f"  {w:.2f}", MUTED)))
        frames.append((Group(head, Text(), diagram("encode", info.index), Text(), *layers), 0.35))

    for i, step in enumerate(t5.steps):
        rows = [line(("Decoder", "bold"), f": writing the answer one piece at a time · step {i + 1}/{len(t5.steps)}")]
        for piece, prob in step.top:
            chosen = piece == step.piece
            rows.append(line("  ", (f"{visible(piece):<10}", f"bold {GOOD}" if chosen else ""), bar(prob, 22, GOOD if chosen else MUTED),
                             (f" {prob:6.1%}", "" if chosen else MUTED)))
        looked = Text("  cross-attention → ", style=MUTED)
        for word, weight in step.looked_at:
            looked.append(word, style=f"bold {ENTITY}").append(f" {weight:.2f}  ", style=MUTED)
        rows += [looked, Text(), line("  answer so far: ", (step.so_far, "bold"))]
        delay = 0.2 if i < 4 else 0.05
        frames.append((Group(head, Text(), diagram("decode"), Text(), *rows), delay))

    done = [line("T5 answer: ", (t5.answer, f"bold {GOOD}")),
            line((f"confidence {t5.confidence:.1%} (product of each chosen piece's probability) · "
                  f"{len(t5.pieces)} pieces in, {len(t5.steps)} out · {t5.seconds * 1000:.0f} ms on CPU", MUTED))]
    frames.append((Group(head, Text(), diagram(None), Text(), *done), 0.6))
    summary = line(f"T5 {cfg['params'] / 1e6:.0f}M · {len(t5.pieces)} pieces → {len(t5.steps)} steps · ",
                   (t5.answer, "bold"), (f" · {t5.confidence:.1%} · {t5.seconds * 1000:.0f} ms", MUTED))
    return Stage("Neural network (transformer)", summary, frames)


def _verdict(turn: Turn) -> Stage:
    from sheldon.metrics import normalize

    agree = normalize(turn.t5.answer) == normalize(turn.solution.answer)
    rows = [line("Reasoner: ", (turn.solution.answer, "bold")), line("T5:       ", (turn.t5.answer, "bold")),
            line(("✓ they agree" if agree else "✗ they disagree → trust the proof, not the pattern", GOOD if agree else BAD))]
    return Stage("Verdict", rows[-1], [(Group(*rows), 0.6)])


def _understanding(turn: Turn) -> Stage:
    r = turn.retrieval
    head = line(("MiniLM sentence transformer", "bold"), " · 6 layers · 384-d · mean pooling → cosine similarity")
    pieces = Text()
    for piece in r.pieces[:40]:
        pieces.append(piece, style="bold").append(" · ", style=MUTED)
    frames = [(Group(head, Text(), line("WordPiece tokens: "), pieces), 0.6)]
    vec = [line("Sentence vector (first 64 of 384 numbers):"), line("  ", spark(r.vector[:64]))]
    frames.append((Group(head, Text(), line("WordPiece tokens: "), pieces, Text(), *vec), 0.7))

    rows = [line(f"Cosine similarity with {r.known_questions} known questions:")]
    for hit in r.hits:
        style = GOOD if hit is r.best else ("" if hit.allowed else MUTED)
        note = "" if hit.allowed else "  (name not in your question)"
        rows.append(line("  ", bar(hit.score, 16, GOOD if hit is r.best else ACCENT), (f" {hit.score:.2f} ", "bold"),
                         (f"“{hit.question}”", style), (note, MUTED)))
    rows.append(line("  threshold ", (f"{r.threshold:.2f}", "bold"), (" — below it, I admit I don't know", MUTED)))
    base = [head, Text(), line("WordPiece tokens: "), pieces, Text(), *vec, Text()]
    for i in range(1, len(rows) + 1):
        frames.append((Group(*base, *rows[:i]), 0.2))
    if r.best:
        decision = line(("✓ match: ", GOOD), (f"“{r.best.question}”", "bold"), (f" → knowledge base entry '{r.best.entry['id']}'", MUTED))
    else:
        decision = line(("✗ nothing above the threshold → outside my data", BAD))
    frames.append((Group(*base, *rows, Text(), decision), 0.5))
    top = r.hits[0]
    summary = line(f"best “{top.question}” {top.score:.2f} ", ("≥" if r.best else "<", "bold"), f" {r.threshold:.2f} · ", decision)
    title = "Understanding (sentence embeddings)"
    return Stage(title, summary, frames)


def _handoff(turn: Turn) -> Stage:
    h = turn.handoff
    tiers = [line(f"This machine: ", (f"{h.ram_gb:.0f} GB RAM", "bold"), " → pick a model that fits:")]
    previous = 0
    for limit, model, size in MODEL_TIERS:
        label = f"{previous}–{limit:.0f} GB" if limit != float("inf") else f"{previous}+ GB"
        chosen = model == h.model and not h.overridden
        tiers.append(line("  ", ("▶ " if chosen else "  ", GOOD), (f"{label:<9}", "bold" if chosen else MUTED),
                          (f"{model:<14}", f"bold {GOOD}" if chosen else MUTED), (size, MUTED)))
        previous = limit
    status = {
        "ready": ("Ollama: running, model ready ✓ — streaming the answer", GOOD),
        "offline": ("Ollama: not running ✗ — so I say I don't know", BAD),
        "missing": ("Ollama: running, model not downloaded — asking permission", ENTITY),
    }[h.status]
    if h.overridden:
        tiers.append(line("  ", ("▶ ", GOOD), ("SHELDON_LLM_MODEL ", "bold"), (h.model, f"bold {GOOD}"),
                          ("  (your override wins over the RAM tier)", MUTED)))
    frames = [(Group(*tiers[: i + 1]), 0.25) for i in range(len(tiers))]
    frames.append((Group(*tiers, Text(), line(status)), 0.6))
    return Stage("Hand-off (local LLM via Ollama)", line(f"{h.ram_gb:.0f} GB → {h.model} · ", status), frames)


_BOOT_LABELS = {
    "spacy": "spaCy parser · en_core_web_sm",
    "t5": "T5 transformer · models/t5-sheldon",
    "minilm": "MiniLM sentence embeddings",
    "ngram": "Autocomplete · 4-gram language model",
    "llm": "Local LLM via Ollama",
}
_BOOT_STATES = {
    "waiting": ("·", MUTED, "waiting"),
    "loading": ("◌", ACCENT, "loading…"),
    "ready": ("✓", GOOD, "ready"),
    "missing": ("!", ENTITY, "not downloaded"),
    "offline": ("✗", BAD, "not running (general questions will get an honest 'I don't know')"),
}


def boot(status: dict[str, str], model: str) -> RenderableType:
    rows = [line(("Booting neurons", "bold"))]
    for key, label in _BOOT_LABELS.items():
        symbol, style, words = _BOOT_STATES[status[key]]
        if key == "llm":
            label = f"{label} · {model}"
            if status[key] == "missing":
                words = "model not downloaded yet (I'll offer to fetch it)"
            if status[key] == "ready":
                words = "running"
        if key == "ngram" and status[key] == "loading":
            words = "training…"
        rows.append(line(f"  ", (symbol, f"bold {style}"), f" {label:<38} ", (words, style)))
    return Group(*rows)


def streaming(model: str, chunks: int, seconds: float) -> RenderableType:
    rate = chunks / seconds if seconds else 0.0
    return Group(
        line(("Language model: ", "bold"), (model, ACCENT), " · running locally in Ollama"),
        line(f"  {chunks} tokens · {rate:.1f} tokens/s · {seconds:.1f} s"),
        line(("  Its internals stay inside Ollama, so all I can show you is the stream.", MUTED)),
    )


def pull_progress(model: str, status: str, completed: int | None, total: int | None) -> RenderableType:
    rows = [line(("Downloading ", "bold"), (model, ACCENT)), line("  ", (status, MUTED))]
    if completed and total:
        rows.append(line("  ", bar(completed / total, 30, GOOD), f" {completed / 2**30:.2f} / {total / 2**30:.2f} GB"))
    return Group(*rows)
