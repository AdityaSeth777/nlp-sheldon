"""The vocabulary of the riddle world, shared by the reasoner, the data generator and the parser."""

BEINGS = {"Man": "he", "Woman": "she", "Boy": "he", "Girl": "she"}

# Known heroes, expressed as the layers they are built from (innermost first).
HEROES = {
    "Batman": (("body", "Man"), ("costume", "Bat")),
    "Catwoman": (("body", "Woman"), ("costume", "Cat")),
    "Spider-Man": (("body", "Man"), ("mutation", "Spider")),
    "Ant-Man": (("body", "Man"), ("costume", "Ant")),
    "Hawkman": (("body", "Man"), ("costume", "Hawk")),
}
HERO_PRONOUNS = {"Batman": "he", "Catwoman": "she", "Spider-Man": "he", "Ant-Man": "he", "Hawkman": "he"}

ANIMALS = [
    "Bat", "Spider", "Ant", "Wasp", "Cat", "Wolf", "Hawk", "Frog", "Shark", "Bee", "Owl", "Fox",
    "Moth", "Snake", "Scorpion", "Rhino", "Panther", "Beetle", "Falcon", "Lizard", "Crab", "Squid",
    "Hornet", "Raven", "Tiger", "Bear", "Gecko", "Mantis",
]
HYBRIDS = ["Man-Bat", "Man-Spider", "Man-Wolf", "Man-Shark"]
CREATURES = ANIMALS + HYBRIDS

RADIOACTIVE_WORDS = ["radioactive", "irradiated"]
ORDINARY_WORDS = ["ordinary", "normal", "regular", "harmless"]


def pronoun(start: str) -> str:
    if start in HERO_PRONOUNS:
        return HERO_PRONOUNS[start]
    return BEINGS.get(start, "it")


def is_proper(name: str) -> bool:
    """Heroes and hybrids read as proper nouns ("Man-Bat"); animals take an article ("a bat")."""
    return name in HEROES or name in HYBRIDS


def surface(name: str) -> str:
    """How a name appears in running text: hybrids keep capitals, animals and beings are lowercase."""
    return name if is_proper(name) else name.lower()
