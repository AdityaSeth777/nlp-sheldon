import json
from pathlib import Path

from sheldon.kr import Bite, Disguise, Event, Riddle, Transform

SHELDON_SET = Path(__file__).resolve().parents[2] / "data" / "sheldon.json"


def read_records(path: str | Path) -> list[dict]:
    """Read a JSON array (.json) or JSON Lines (.jsonl) file of {"input", "target", ...} records."""
    path = Path(path)
    text = path.read_text()
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    return json.loads(text)


def write_records(path: str | Path, records: list[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))


def event_to_dict(event: Event) -> dict:
    match event:
        case Bite(creature, radioactive):
            return {"type": "bite", "creature": creature, "radioactive": radioactive}
        case Transform(creature):
            return {"type": "transform", "creature": creature}
        case Disguise(costume):
            return {"type": "disguise", "creature": costume}
    raise TypeError(f"unknown event: {event!r}")


def event_from_dict(d: dict) -> Event:
    if d["type"] == "bite":
        return Bite(d["creature"], d.get("radioactive"))
    if d["type"] == "transform":
        return Transform(d["creature"])
    return Disguise(d["creature"])


def riddle_to_dict(riddle: Riddle) -> dict:
    return {
        "start": riddle.start,
        "events": [event_to_dict(e) for e in riddle.events],
        "suit_persists": riddle.suit_persists,
    }


def riddle_from_dict(d: dict) -> Riddle:
    return Riddle(d["start"], tuple(event_from_dict(e) for e in d["events"]), d.get("suit_persists"))
