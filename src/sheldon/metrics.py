import re


def normalize(answer: str) -> str:
    """Compare names, not formatting: case, spaces, hyphens and a trailing period don't matter."""
    return re.sub(r"[\s\-_'\"`]", "", answer.lower().strip().rstrip("."))


def exact_match(predictions: list[str], targets: list[str]) -> float:
    if not targets:
        return 0.0
    return sum(normalize(p) == normalize(t) for p, t in zip(predictions, targets)) / len(targets)
