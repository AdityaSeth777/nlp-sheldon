import pytest

from sheldon.llm import LLMSolver, parse_answer, pick_model


@pytest.mark.parametrize("raw, expected", [
    ("Man-Bat-Man-Bat-Batman", "Man-Bat-Man-Bat-Batman"),
    ("Answer: Spider-Man.", "Spider-Man"),
    ("**Wolf-Batman**\n\nBecause the suit stays on...", "Wolf-Batman"),
    ("<think>hmm, the bite is radioactive</think>\nSpider-Man", "Spider-Man"),
    ("suit on: Man-Bat-Man-Bat-Batman; suit off: Man-Bat-Man-Bat-Man",
     "suit on: Man-Bat-Man-Bat-Batman; suit off: Man-Bat-Man-Bat-Man"),
    ("It depends.\nSuit on: Wolf-Batman\nSuit off: Wolf-Man.", "suit on: Wolf-Batman; suit off: Wolf-Man"),
])
def test_parse_answer(raw, expected):
    assert parse_answer(raw) == expected


def test_rules_mode_puts_rules_in_the_system_prompt():
    solver = LLMSolver("any-model", mode="rules")
    assert "Naming rules" in solver.prefix[0]["content"]
    assert len(solver.prefix) == 1


@pytest.mark.parametrize("ram, model", [(2, "qwen2.5:0.5b"), (6, "gemma3:1b"), (8, "gemma3:4b"),
                                        (16, "gemma3:12b"), (36, "gemma3:27b"), (128, "gemma3:27b")])
def test_model_is_sized_to_ram(ram, model, monkeypatch):
    monkeypatch.delenv("SHELDON_LLM_MODEL", raising=False)
    assert pick_model(ram)[0] == model


def test_model_override(monkeypatch):
    monkeypatch.setenv("SHELDON_LLM_MODEL", "llama3.2:3b")
    assert pick_model(4)[0] == "llama3.2:3b"
