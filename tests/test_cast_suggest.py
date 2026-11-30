import asyncio

from sheldon.cast import ALWAYS, CAST, SOMETIMES, YOU, Cast
from sheldon.persona import parse_scene
from sheldon.suggest import Autocomplete, NGramModel, next_messages


def test_every_speaker_in_the_line_banks_has_an_avatar():
    speakers = {s for bank in (ALWAYS, SOMETIMES) for exchanges in bank.values() for ex in exchanges for s, _ in ex}
    assert speakers <= set(CAST)
    assert all(c.avatar.exists() for c in [*CAST.values(), YOU])


def test_penny_always_asks_when_the_suit_is_open():
    lines = Cast(seed=0).chime(["suit_open"], pronoun="she", suit="the Catwoman suit")
    assert lines[0][0] == "penny" and "she" in lines[0][1] and "Catwoman suit" in lines[0][1]


def test_cast_does_not_repeat_itself_immediately():
    cast = Cast(seed=0, chance=1.0)
    first = [cast.chime(["llm"])[0][1] for _ in range(3)]
    assert len(set(first)) == 3


def test_scene_parsing_splits_speakers_and_holds_back_partial_tags():
    text = "SHELDON: Rayleigh scattering. Bazinga!\nPENNY: I just asked about the sky.\nHOW"
    assert parse_scene(text, partial=True) == [("sheldon", "Rayleigh scattering. Bazinga!"), ("penny", "I just asked about the sky.")]
    assert parse_scene("No tags at all.") == [("sheldon", "No tags at all.")]
    assert parse_scene("**Leonard**: Hi\nmore") == [("leonard", "Hi\nmore")]


def test_ngram_completes_words_and_sentences():
    model = NGramModel().train(["If Batman were bitten by a radioactive spider, what would he be called?"] * 3)
    assert model.complete("If Batman were bitten by a radio") == \
        "If Batman were bitten by a radioactive spider, what would he be called?"
    assert model.complete("zzz") is None


def test_autocomplete_prefers_known_questions():
    auto = Autocomplete(NGramModel().train(["Who is Batman?"]), ["Who is Man-Bat?"])
    assert asyncio.run(auto.get_suggestion("Who is M")) == "Who is Man-Bat?"
    assert asyncio.run(auto.get_suggestion("/he")) is None


def test_next_messages_follow_the_conversation():
    assert next_messages("riddle", ambiguous=True, pronoun="she")[0].startswith("Yes, she")
    assert next_messages("unknown")[0] == "Which heroes do you know?"
