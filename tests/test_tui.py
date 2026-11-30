from pathlib import Path

import pytest

import sheldon.engine as engine_module
from sheldon.tui import SheldonApp

pytestmark = pytest.mark.skipif(not Path("models/t5-sheldon").exists(), reason="train the model first")


def chat_text(app) -> str:
    return "\n".join(str(message.render()) for message in app.query(".msg"))


async def wait_for_boot(app, pilot):
    for _ in range(600):
        await pilot.pause(0.1)
        if app.engine is not None and app.query_one("#choice").display:
            return
    raise AssertionError("Sheldon never finished booting")


async def ask(app, pilot, text):
    app.query_one("#ask").value = text
    await pilot.press("enter")
    await pilot.pause(0.2)
    await app.workers.wait_for_complete()
    await pilot.pause(0.2)


async def test_choice_conversation_and_a_riddle(monkeypatch):
    monkeypatch.setattr(engine_module, "installed_models", lambda: None)
    app = SheldonApp()
    async with app.run_test(size=(180, 50)) as pilot:
        await wait_for_boot(app, pilot)
        text = chat_text(app)
        assert "expanded version or the quick version" in text
        assert "how come we never get that choice" in text

        await pilot.click("#quick")
        await ask(app, pilot, "If a man were bitten by a radioactive spider, what would he be called?")
        assert "Spider-Man" in chat_text(app)
        assert len(app.query(".stage")) >= 3

        await ask(app, pilot, "What is the capital of France?")
        assert "I don't know" in chat_text(app)
