import pytest

from sheldon.kr import Bite, Disguise, Riddle, Transform, solve

SHELDON = (Bite("Man-Bat", True), Disguise("Man-Bat"))


def test_sheldon_riddle_has_two_answers_when_penny_question_is_open():
    solution = solve(Riddle("Batman", SHELDON))
    assert solution.depends_on_axiom
    assert solution.answer == "suit on: Man-Bat-Man-Bat-Batman; suit off: Man-Bat-Man-Bat-Man"


@pytest.mark.parametrize("suit, name", [(True, "Man-Bat-Man-Bat-Batman"), (False, "Man-Bat-Man-Bat-Man")])
def test_answering_penny_question_picks_one_answer(suit, name):
    assert solve(Riddle("Batman", SHELDON, suit)).answer == name


def test_spider_man_origin_recovers_known_hero():
    assert solve(Riddle("Man", (Bite("Spider", True),))).answer == "Spider-Man"


def test_ordinary_bite_changes_nothing():
    assert solve(Riddle("Batman", (Bite("Man-Bat", False), Disguise("Man-Bat")))).answer == "Man-Bat-Batman"


def test_closed_world_assumption_treats_unstated_radioactivity_as_false():
    solution = solve(Riddle("Batman", (Bite("Man-Bat", None),)))
    assert solution.answer == "Batman"
    assert "closed-world" in solution.worlds[0].steps[0].note


def test_transformation_is_a_mutation():
    assert solve(Riddle("Batman", (Transform("Wolf"),), False)).answer == "Wolf-Man"


def test_costume_over_a_mutation_does_not_depend_on_the_suit():
    solution = solve(Riddle("Man", (Bite("Spider", True), Disguise("Bat"))))
    assert not solution.depends_on_axiom
    assert solution.answer == "Bat-Spider-Man"


def test_man_bat_dressed_as_a_man():
    assert solve(Riddle("Man-Bat", (Disguise("Man"),))).answer == "Man-Man-Bat"


def test_trace_names_the_rules_that_fired():
    world = solve(Riddle("Batman", SHELDON, True)).worlds[0]
    assert [s.rule for s in world.steps] == ["R1", "R4"]
    assert [s.after for s in world.steps] == ["Man-Bat-Batman", "Man-Bat-Man-Bat-Batman"]
