import pytest

from sheldon.data import SHELDON_SET, read_records, riddle_from_dict
from sheldon.extract import ExtractionError, extract, looks_like_riddle, parse, suit_answer, unknown_names
from sheldon.generate import generate
from sheldon.kr import Bite, Disguise, solve

SHELDON = read_records(SHELDON_SET)


@pytest.mark.parametrize("record", SHELDON, ids=[r["id"] for r in SHELDON])
def test_sheldon_set_parses_to_its_facts(record):
    assert extract(record["input"]) == riddle_from_dict(record)


@pytest.mark.parametrize("record", SHELDON, ids=[r["id"] for r in SHELDON])
def test_sheldon_set_targets_match_the_reasoner(record):
    assert solve(riddle_from_dict(record)).answer == record["target"]


def test_penny_question_as_a_question_is_not_an_answer():
    text = "If Batman were bitten by a radioactive Man-Bat, what is he called? Does he still wear the suit underneath?"
    assert extract(text).suit_persists is None


@pytest.mark.parametrize("sentence, expected", [
    ("He still wears his old suit underneath.", True),
    ("He keeps his old costume on underneath.", True),
    ("He doesn't wear his old suit underneath.", False),
    ("Costumes come off before any transformation.", False),
    ("He removes his old costume first.", False),
])
def test_suit_assumption_cues_and_negation(sentence, expected):
    assert extract(f"If Batman were bitten by a radioactive wolf, what would he be called? {sentence}").suit_persists is expected


def test_batman_suit_in_assumption_is_not_a_disguise():
    riddle = extract("Batman becomes a wolf. What is his name? He still wears the Batman suit underneath.")
    assert not any(isinstance(e, Disguise) for e in riddle.events)


def test_active_voice_bite():
    riddle = extract("What if a radioactive wolf bit Catwoman?")
    assert riddle.start == "Catwoman"
    assert riddle.events == (Bite("Wolf", True),)


def test_no_events_is_an_error():
    with pytest.raises(ExtractionError):
        extract("Batman likes coffee. What is his name?")


def test_round_trip_on_generated_riddles():
    splits = generate(seed=3, sizes={"train": 300, "val": 0, "test_iid": 0, "test_combo": 100, "test_long": 100})
    records = [r for rs in splits.values() for r in rs]
    wrong = [r["input"] for r in records if extract(r["input"]) != riddle_from_dict(r)]
    assert not wrong, f"{len(wrong)}/{len(records)} misparsed, e.g. {wrong[:3]}"


@pytest.mark.parametrize("text, riddle, unknown", [
    ("What if Superman got bitten by a radioactive dog?", True, ["Superman", "dog"]),
    ("What if Wonder Woman got bitten by a radioactive spider?", True, ["Wonder Woman"]),
    ("Suppose a man puts on a dog costume to fight crime. What is he called?", True, ["dog"]),
    ("If Batman were bitten by a radioactive Man-Bat, what is he called?", True, []),
    ("How do I become a programmer?", False, []),
    ("Why do mosquitoes bite?", False, []),
    ("Who is Man-Bat?", False, []),
])
def test_riddle_detection_and_unknown_names(text, riddle, unknown):
    doc = parse(text)
    assert looks_like_riddle(doc) is riddle
    if riddle:
        assert unknown_names(doc) == unknown


@pytest.mark.parametrize("reply, expected", [
    ("yes", True), ("Yep.", True), ("he keeps it on", True),
    ("no", False), ("he took it off", False), ("he doesn't wear it", False),
    ("maybe", None),
])
def test_replies_to_penny_question(reply, expected):
    assert suit_answer(reply) is expected
