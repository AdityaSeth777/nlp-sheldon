from pathlib import Path

import pytest

import sheldon.engine as engine_module
from sheldon.engine import Sheldon
from sheldon.views import stages

MODEL = Path("models/t5-sheldon")
pytestmark = pytest.mark.skipif(not MODEL.exists(), reason="train the model first: sheldon generate && sheldon train")

RIDDLE = ("If Batman were bitten by a radioactive Man-Bat, and then fought crime disguised as Man-Bat, "
          "would he be Man-Bat-Man-Bat-Man or simply Man-Bat-Man-Bat-Batman?")


@pytest.fixture(scope="module")
def sheldon():
    return Sheldon(str(MODEL))


@pytest.fixture(autouse=True)
def ollama_offline(monkeypatch):
    monkeypatch.setattr(engine_module, "installed_models", lambda: None)


def test_riddle_gives_both_worlds_and_asks_penny(sheldon):
    turn = sheldon.respond(RIDDLE)
    assert turn.route == "riddle"
    assert turn.solution.depends_on_axiom
    assert "Man-Bat-Man-Bat-Batman" in turn.reply and "Man-Bat-Man-Bat-Man\n" in turn.reply
    assert turn.t5 is not None and turn.t5.steps
    assert "suit underneath" in turn.followup


def test_answering_penny_settles_the_last_riddle(sheldon):
    sheldon.respond(RIDDLE)
    turn = sheldon.respond("no")
    assert turn.route == "followup"
    assert turn.solution.answer == "Man-Bat-Man-Bat-Man"


def test_why_explains_the_last_answer(sheldon):
    sheldon.respond(RIDDLE)
    turn = sheldon.respond("Why?")
    assert turn.route == "knowledge"
    assert "R1" in turn.reply and "R4" in turn.reply


def test_unknown_names_get_an_honest_answer(sheldon):
    turn = sheldon.respond("What if Superman got bitten by a radioactive dog?")
    assert turn.route == "unknown"
    assert "Superman" in turn.reply and "no data" in turn.reply


def test_knowledge_base_question(sheldon):
    turn = sheldon.respond("Who is Man-Bat?")
    assert turn.route == "knowledge"
    assert "Langstrom" in turn.reply


def test_a_similar_question_about_an_unknown_name_is_not_answered_from_the_wrong_entry(sheldon):
    turn = sheldon.respond("Who is Superman?")
    assert turn.route == "general"


def test_general_question_without_ollama_admits_it_does_not_know(sheldon):
    turn = sheldon.respond("What is the capital of France?")
    assert turn.route == "general"
    assert turn.handoff.status == "offline"
    assert "I don't know" in turn.reply
    assert turn.stream is None


def test_pronouns_follow_the_character(sheldon):
    turn = sheldon.respond("What if Catwoman got bitten by a radioactive wolf?")
    assert "does she still wear the suit" in turn.followup.lower()
    penny = " ".join(line for speaker, line in turn.chimes if speaker == "penny")
    assert "she still wear" in penny and "the Catwoman suit" in penny
    assert turn.suggestions[0].startswith("Yes, she")


@pytest.mark.parametrize("question", [RIDDLE, "Who is Man-Bat?", "What is the capital of France?",
                                      "What if Superman got bitten by a radioactive dog?"])
def test_every_route_renders_brain_stages(sheldon, question):
    for stage in stages(sheldon.respond(question)):
        assert stage.frames and stage.summary is not None


def test_penny_asks_her_question_when_the_suit_matters(sheldon):
    turn = sheldon.respond(RIDDLE)
    assert turn.chimes[0][0] == "penny"
    assert "Batman suit" in turn.chimes[0][1]


def test_general_question_tags_for_the_cast(sheldon):
    turn = sheldon.respond("What is the capital of France?")
    assert "llm_offline" in turn.tags
