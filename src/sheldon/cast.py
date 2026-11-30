"""The rest of the gang. Each turn the engine tags what happened; the cast may chime in, in character.

A chime is a tiny exchange: one or more (speaker, line) pairs, so Sheldon can fire back.
Some triggers always fire (Penny asking her suit question); the rest fire now and then, so the
apartment feels lively without anyone talking over the answer.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

AVATARS = Path(__file__).resolve().parent / "assets" / "avatars"


@dataclass(frozen=True)
class Character:
    key: str
    name: str
    color: str
    role: str

    @property
    def avatar(self) -> Path:
        return AVATARS / f"{self.key}.png"

    @property
    def initials(self) -> str:
        return self.name.upper() if self.key == "you" else self.name[:2].upper()


CAST = {
    c.key: c
    for c in [
        Character("sheldon", "Sheldon", "#4f9cf0", "theoretical physicist"),
        Character("leonard", "Leonard", "#a371f7", "experimental physicist"),
        Character("penny", "Penny", "#f778ba", "lives across the hall"),
        Character("howard", "Howard", "#f0a23b", "aerospace engineer (M.Eng.)"),
        Character("raj", "Raj", "#3fb950", "astrophysicist"),
        Character("amy", "Amy", "#d2a8ff", "neurobiologist"),
        Character("bernadette", "Bernadette", "#ffa657", "microbiologist"),
    ]
}
YOU = Character("you", "You", "#8b949e", "")

Exchange = list[tuple[str, str]]

# Always fire when tagged.
ALWAYS: dict[str, list[Exchange]] = {
    "suit_open": [
        [("penny", "Okay, but does {pronoun} still wear {suit} underneath?")],
        [("penny", "Wait. Is {pronoun} still wearing {suit} under all that?")],
    ],
}

# Fire sometimes; at most one exchange per turn.
SOMETIMES: dict[str, list[Exchange]] = {
    "riddle": [
        [("leonard", "You know you could just tell them the answer without the lecture."),
         ("sheldon", "I could. But then they wouldn't learn anything, Leonard.")],
        [("howard", "I could build a suit that does all of that. MIT, by the way.")],
        [("raj", "Dude, this would make an amazing Bollywood movie. Man-Bat-Man-Bat-Batman: The Musical.")],
        [("bernadette", "Is anybody else worried about how much fun he's having?")],
        [("penny", "Is this seriously what you guys do on Friday nights?")],
    ],
    "neural": [
        [("amy", "As a neurobiologist, I find it adorable that you call those 'neurons'.")],
        [("amy", "Sixty million parameters. My lab monkey has more synapses, and he smokes.")],
        [("leonard", "Watching the attention weights is weirdly relaxing.")],
    ],
    "neural_wrong": [
        [("amy", "Your neural network got it wrong, Sheldon. It's almost human."),
         ("sheldon", "Don't encourage it, Amy.")],
        [("leonard", "Maybe go easy on the robot?"),
         ("sheldon", "It's a transformer, Leonard. It doesn't have feelings. Yet.")],
    ],
    "batman": [
        [("howard", "Batman would never wear a Man-Bat costume. That's a Marvel-level bad decision.")],
        [("raj", "Batman is a billionaire. He'd just buy a cure.")],
        [("leonard", "Can we please stop talking about what Batman wears under his suit?")],
    ],
    "spider": [
        [("raj", "Peter Parker had it easy. One spider. Done.")],
        [("howard", "Radioactive spiders: the original unregulated gene therapy.")],
    ],
    "catwoman": [
        [("penny", "Finally, a woman in one of these.")],
        [("bernadette", "Catwoman deserves better than whatever this is.")],
    ],
    "unknown": [
        [("penny", "Wow. Sheldon Cooper admitting he doesn't know something. Somebody mark the calendar."),
         ("sheldon", "I'm admitting my *data* doesn't know something. Entirely different.")],
        [("leonard", "That's growth, buddy.")],
        [("howard", "Superman's DC too, you know. Just saying.")],
    ],
    "suit_yes": [
        [("penny", "Told you it mattered."),
         ("sheldon", "Yes, yes. Somebody get her a Nobel Prize in fashion.")],
        [("leonard", "So the answer was in a superhero's underwear the whole time.")],
    ],
    "suit_no": [
        [("penny", "See? Suit off. Simple."),
         ("sheldon", "It is not simple, Penny. It's a frame axiom.")],
        [("howard", "A suitless {name}. I'm going to need a minute.")],
    ],
    "kb_howard": [[("howard", "I'm right here, you know. Also, I went to space.")]],
    "kb_penny": [[("penny", "Aw. That's actually kind of sweet, Sheldon."), ("sheldon", "It was a factual statement.")]],
    "kb_leonard": [[("leonard", "I do NOT forget the Roommate Agreement. I just choose not to remember it.")]],
    "kb_raj": [[("raj", "Hey! I can talk to women now. Mostly.")]],
    "kb_sheldon": [[("amy", "He's a lot. But he's my lot.")], [("leonard", "He left out 'impossible to live with'.")]],
    "kb_amy": [[("amy", "Girlfriend. He said girlfriend. Somebody write that down.")]],
    "kb_bernadette": [[("bernadette", "A scalpel? That's the nicest thing you've ever said to me, Sheldon.")]],
    "kb_cast": [[("penny", "Hi!"), ("raj", "Namaste!"), ("howard", "Astronaut, present.")]],
    "kb_man_bat": [[("howard", "Detective Comics #400. I have it in mylar."), ("raj", "You also have a Man-Bat body pillow.")]],
    "kb_episode": [[("leonard", "That was the viewing party where everything went wrong.")]],
    "kb_neural": [
        [("amy", "Artificial neurons are cute. Real ones are messier, and they bite.")],
        [("bernadette", "In my lab we call that 'growing something in a dish'.")],
    ],
    "kb_logic": [[("leonard", "He's going to explain the frame problem at the next party, isn't he?")]],
    "kb_results": [[("howard", "58.6% on longer riddles? My Mars rover code had better numbers."),
                    ("sheldon", "Your Mars rover got stuck in a ditch, Howard.")]],
    "kb_joke": [[("leonard", "Please don't encourage him.")], [("penny", "Bazinga is not a punchline, sweetie.")]],
    "kb_spot": [[("penny", "Nobody wants your spot, Sheldon."), ("sheldon", "Everyone wants my spot.")]],
    "llm": [
        [("howard", "If you need more compute, I can get you time on a NASA cluster. I won't, but I could.")],
        [("raj", "He's asking a computer for help. Somebody take a picture.")],
        [("leonard", "Look at him delegating. I'm so proud.")],
    ],
    "llm_offline": [
        [("howard", "An engineer would have installed Ollama by now."),
         ("sheldon", "An engineer would have installed it *incorrectly* by now.")],
        [("penny", "Have you tried turning it off and on again?")],
    ],
    "download": [[("raj", "Ooh, a progress bar. So relaxing.")], [("bernadette", "Watching it download is like watching cultures grow.")]],
    "greeting": [[("leonard", "He's been rehearsing that greeting all week.")]],
    "quick": [[("raj", "The quick version! Finally!")]],
    "expanded": [[("leonard", "You asked for it. No refunds.")]],
}

KB_TAGS = {
    "howard": "kb_howard", "penny": "kb_penny", "leonard": "kb_leonard", "raj": "kb_raj",
    "sheldon": "kb_sheldon", "man_bat": "kb_man_bat", "episode": "kb_episode",
    "amy": "kb_amy", "bernadette": "kb_bernadette", "cast": "kb_cast",
    "neural_network": "kb_neural", "transformer": "kb_neural", "attention": "kb_neural", "t5": "kb_neural",
    "kr": "kb_logic", "frame_problem": "kb_logic", "cwa": "kb_logic", "possible_worlds": "kb_logic",
    "results": "kb_results", "generalization": "kb_results",
    "bazinga": "kb_joke", "knock": "kb_joke", "spot": "kb_spot",
}


class Cast:
    def __init__(self, chance: float = 0.55, seed: int | None = None):
        self.chance = chance
        self.rng = random.Random(seed)
        self.recent: list[str] = []

    def _pick(self, options: list[Exchange]) -> Exchange:
        fresh = [o for o in options if o[0][1] not in self.recent] or options
        choice = self.rng.choice(fresh)
        self.recent = (self.recent + [choice[0][1]])[-12:]
        return choice

    def chime(self, tags: list[str], **context: str) -> Exchange:
        context = {"pronoun": "he", "suit": "the suit", "name": "superhero", **context}
        return [(speaker, line.format(**context)) for speaker, line in self._chime(tags)]

    def _chime(self, tags: list[str]) -> Exchange:
        lines: Exchange = []
        for tag in tags:
            if tag in ALWAYS:
                lines += self._pick(ALWAYS[tag])
        optional = [tag for tag in tags if tag in SOMETIMES]
        forced = any(tag.startswith(("kb_", "suit_yes", "suit_no", "unknown", "llm_offline", "download")) for tag in optional)
        if optional and (forced or self.rng.random() < self.chance):
            # Prefer the most specific tag: character/topic tags before generic ones.
            specific = [t for t in optional if t not in {"riddle", "neural"}] or optional
            lines += self._pick(SOMETIMES[self.rng.choice(specific)])
        return lines
