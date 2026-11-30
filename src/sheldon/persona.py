"""Sheldon's voice. The facts in each reply come from the reasoner, the model or the knowledge base;
this module only decides how Sheldon says them."""

from __future__ import annotations

import random
import re

from sheldon.lexicon import ANIMALS, BEINGS, HEROES, HYBRIDS

KNOCK = "Knock knock knock, visitor. Knock knock knock, visitor. Knock knock knock, visitor."
GREETING = (
    "Hello. I'm Sheldon. Well, a program that has studied me closely. "
    "Ask me a superhero-naming riddle, anything about the Man-Bat debate, or how I work. "
    "And don't sit in my spot."
)
MODE_QUESTION = "Before I start, do you want the expanded version or the quick version?"
HOWARD = "Hey, how come we never get that choice?"
HOWARD_REPLY = "Because you only have a Master's degree, Howard."
MODE_HINT = "Type 'expanded' or 'quick', or click a button."

MODE_CHOSEN = {
    "expanded": "Excellent choice. You'll watch every stage of my thinking: parsing, logic, and every layer of my neural network. Try not to blink. Or do. I'm not your optometrist.",
    "quick": "Fine. The quick version. I'll still show my work, just faster. Like a normal person. Ugh.",
}

_BAZINGA = ["Bazinga!", "Bazinga.", "Ba-zinga!"]


def _pick(options: list[str]) -> str:
    return random.choice(options)


def riddle_answer(answer: str, both: dict[bool, str] | None, pronoun: str = "he") -> str:
    if both:
        return _pick([
            f"Oh, this is delicious. It depends on whether {pronoun} still wears the suit underneath.\n"
            f"  • Suit on:  {both[True]}\n"
            f"  • Suit off: {both[False]}\n"
            "Two possible worlds, two answers. Anyone who gives you one is guessing, and I don't guess.",
            f"Interesting. There are two correct answers, and the difference is a costume.\n"
            f"  • Suit on:  {both[True]}\n"
            f"  • Suit off: {both[False]}\n"
            "It's the frame problem. Look it up. Or ask me; I'm right here.",
        ])
    return _pick([
        f"{answer}. Obviously.",
        f"{answer}. {_pick(_BAZINGA)} No, wait, that wasn't a joke. It's just correct.",
        f"The answer is {answer}. I'm not crazy; my mother had me tested.",
        f"{answer}. I'd explain why it's elementary, but I'd hate to waste a perfectly good lecture on someone who isn't taking notes.",
        f"{answer}. I've shown my work, should you wish to check it. You won't find an error. I'll wait.",
    ])


def neural_verdict(agree: bool, t5_answer: str | None, confidence: float | None) -> str:
    if t5_answer is None:
        return ""
    if agree:
        return _pick([
            f"My neural network agrees, with {confidence:.1%} confidence. Good network.",
            f"My neural network concurs ({confidence:.1%} confident). I've taught it well. Mostly by example.",
        ])
    return _pick([
        f"My neural network said '{t5_answer}' ({confidence:.1%} confident). It's wrong. It's like Leonard: well-meaning, frequently incorrect.",
        f"My neural network went with '{t5_answer}'. Neural networks memorise patterns; I apply rules. This is why you keep a logician around.",
    ])


def ask_penny(pronoun: str = "he") -> str:
    return _pick([
        f"Penny, that is... exactly the right question. I hate it. So, does {pronoun} still wear the suit underneath? Yes or no.",
        f"Thank you, Penny. Irritatingly correct. Well? Does {pronoun} still wear the suit underneath? Yes or no.",
    ])


def suit_resolved(suit: bool, answer: str, pronoun: str = "he") -> str:
    verb = "is" if pronoun != "they" else "are"
    if suit:
        return f"Then the suit persists through the mutation, and {pronoun} {verb} {answer}. Case closed. {_pick(_BAZINGA)}"
    return f"Then the suit comes off before the mutation, and {pronoun} {verb} {answer}. A clean, suitless transformation. Science!"


def unknown(names: list[str]) -> str:
    listed = ", ".join(f"'{n}'" for n in names)
    return (
        f"I have no data on {listed}. I'm a theoretical physicist, not omniscient. Well, mostly not. "
        f"My riddle knowledge covers {', '.join(HEROES)}, people ({', '.join(b.lower() for b in BEINGS)}) "
        f"and {len(ANIMALS) + len(HYBRIDS)} creatures. I could guess, but guessing is for engineers."
    )


def lexicon() -> str:
    return (
        f"Heroes: {', '.join(HEROES)}.\n"
        f"People: {', '.join(BEINGS)}.\n"
        f"Creatures: {', '.join(ANIMALS + HYBRIDS)}.\n"
        "Any of them can be bitten (radioactive or ordinary), turned into something, or dressed up as something. "
        "Choose wisely. Or don't. I'll judge you either way."
    )


def help_text() -> str:
    return (
        "Ah, a user manual. How quaint. You can ask me:\n"
        "  • Riddles: 'What if Catwoman got bitten by a radioactive wolf?' I'll reason it out and show my work.\n"
        "  • About the riddle and the show: 'Which episode is this?', 'What did Penny ask?'\n"
        "  • How I work: 'Why?', 'What is the frame problem?', 'What is attention?'\n"
        "  • Anything else: I'll consult a larger language model, and say so.\n"
        "Tab accepts my suggestion. Commands: /expanded, /quick, /clear, /help, /quit. Ctrl+S skips an animation."
    )


def no_riddle_yet() -> str:
    return "You haven't asked me a riddle yet. I can't explain an answer I haven't given. That would be Leonard's approach."


def llm_handoff(model: str, ram_gb: float, overridden: bool = False) -> str:
    why = "the one you chose" if overridden else f"sized for your {ram_gb:.0f} GB of RAM"
    return _pick([
        f"That's outside my training data, and my own 60-million-parameter brain lacks the compute and resources "
        f"to handle it locally. I'm connecting to a large language model ({model}). Don't tell Leonard.",
        f"Not my field. Shocking, I know. My little neural network doesn't have the resources for this, "
        f"so I'm consulting a larger language model ({model}, {why}). It's like phoning a friend, if I had friends who were GPUs.",
    ])


def llm_offline(model: str) -> str:
    return (
        "That's outside my data, and I'd consult a larger language model, but Ollama isn't running. "
        f"Install it from ollama.com, run 'ollama pull {model}', and ask again. "
        "Until then, the honest answer is: I don't know. There. I said it. Don't make it weird."
    )


def llm_missing(model: str, size: str, overridden: bool = False) -> str:
    which = "the model you chose" if overridden else "the right size for this machine"
    download = f" ({size})" if size else ""
    return (
        f"That's outside my data. For questions like that I consult {model}, {which}, "
        f"but it isn't downloaded yet{download}. Shall I download it? Yes or no."
    )


def llm_pull_declined() -> str:
    return "Very well. Then I simply don't know. Admitting it is the scientific thing to do. It's also excruciating."


def llm_error(error: str) -> str:
    return f"The language model failed me: {error}. So, for once, I don't know. Please don't tell anyone."


def llm_info(model: str, size: str, ram_gb: float, status: str, overridden: bool = False) -> str:
    tiers = "under 4 GB → qwen2.5:0.5b · under 8 GB → gemma3:1b · under 16 GB → gemma3:4b · under 32 GB → gemma3:12b · more → gemma3:27b"
    choice = (f"You set SHELDON_LLM_MODEL, so I use {model}" if overridden
              else f"This machine has {ram_gb:.0f} GB, so I use {model}" + (f" ({size})" if size else ""))
    return (
        f"For general questions I use a local model through Ollama, normally sized to your RAM. "
        f"{choice}. Status: {status}.\nTiers: {tiers}. Set SHELDON_LLM_MODEL to override."
    )


SCENE_SYSTEM = """You write one short scene from The Big Bang Theory in which Sheldon Cooper answers the user's question.

Rules:
- Sheldon speaks first, fully in character: precise, pedantic, condescending, literal-minded, proud of his IQ of 187. He uses his catchphrases naturally ("Bazinga!" after a joke, "I'm not crazy, my mother had me tested", "That's my spot", "Interesting", references to Leonard, Penny, Howard's Master's degree, trains, flags, Star Trek, comic books).
- His answer must be correct and actually answer the question. If he doesn't know, or isn't sure, he says so plainly. Never invent facts.
- Optionally ONE other character adds ONE short line in their own style, only if it's funny or relevant: Leonard (exasperated roommate), Penny (down-to-earth, teasing), Howard (engineer, MIT, went to space), Raj (astrophysicist, dramatic), Amy (neurobiologist, devoted to Sheldon), Bernadette (microbiologist, sweet voice, sharp tongue).
- Write every line as NAME: text. No stage directions. At most 120 words."""

SCENE_EXAMPLES = [
    ("Who won the 2042 World Cup?",
     "SHELDON: I don't know. That's not modesty; my data simply doesn't contain it. Frankly, sportsball is beneath "
     "both of us.\nHOWARD: He means he can't name a single team."),
    ("What's a good pasta recipe?",
     "SHELDON: Spaghetti with little cut-up hot dogs, the way my mother made it. Boil the pasta for exactly nine minutes, "
     "slice the hot dogs into uniform coins, combine with ketchup. It's not cooking; it's chemistry with a happy ending."),
    ("Why is the sky blue?",
     "SHELDON: Rayleigh scattering. Shorter blue wavelengths scatter off air molecules far more than red ones, so blue "
     "light reaches your eyes from every direction. I'd draw you a diagram, but you'd ask for it in crayon. Bazinga!\n"
     "PENNY: I literally just asked about the sky, Sheldon."),
]

NAMES = ["SHELDON", "LEONARD", "PENNY", "HOWARD", "RAJ", "AMY", "BERNADETTE"]
_SPEAKER = re.compile(rf"^\s*[*_]*({'|'.join(NAMES)})[*_]*\s*:\s*", re.IGNORECASE)


def scene_messages(question: str) -> list[dict]:
    """Few-shot prompt: small models follow worked examples far better than instructions alone."""
    def ask(q: str) -> str:
        return f"The user asks Sheldon: {q}\nWrite the scene, starting with SHELDON:"

    messages = [{"role": "system", "content": SCENE_SYSTEM}]
    for q, a in SCENE_EXAMPLES:
        messages += [{"role": "user", "content": ask(q)}, {"role": "assistant", "content": a}]
    return messages + [{"role": "user", "content": ask(question)}]


def parse_scene(text: str, partial: bool = False) -> list[tuple[str, str]]:
    """Split 'NAME: line' text into (speaker key, text) pairs; untagged text belongs to the previous speaker.
    With partial=True, a trailing line that may still become a 'NAME:' tag is held back."""
    lines = text.split("\n")
    if partial and lines and len(lines[-1]) < 13 and any(f"{n}:".startswith(lines[-1].strip(" *_").upper()) for n in NAMES):
        lines = lines[:-1]
    turns: list[tuple[str, str]] = []
    for line in lines:
        match = _SPEAKER.match(line)
        if match:
            turns.append((match.group(1).lower(), line[match.end():].strip()))
        elif line.strip():
            if turns:
                speaker, said = turns[-1]
                turns[-1] = (speaker, f"{said}\n{line.strip()}" if said else line.strip())
            else:
                turns.append(("sheldon", line.strip()))
    return [(s, t) for s, t in turns if t]
