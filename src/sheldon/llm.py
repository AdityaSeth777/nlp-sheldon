"""Local large language model via Ollama, sized to the machine's RAM.

Used two ways: the chat hands it general questions, and the evaluation scores it on riddles,
prompted zero-shot, few-shot, or with the KR rules written into the prompt.
"""

from __future__ import annotations

import json
import math
import os
import random
import re
import urllib.error
import urllib.request
from typing import Iterator

import psutil

from sheldon.data import read_records

OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")

# (RAM below this many GB, Ollama model, approximate download size)
MODEL_TIERS = [
    (4, "qwen2.5:0.5b", "0.4 GB"),
    (8, "gemma3:1b", "0.8 GB"),
    (16, "gemma3:4b", "3.3 GB"),
    (32, "gemma3:12b", "8.1 GB"),
    (math.inf, "gemma3:27b", "17 GB"),
]

INSTRUCTIONS = (
    "You answer riddles about superhero names. Reply with the name only, no explanation. "
    "If the answer depends on whether old costumes stay on underneath and the riddle doesn't say, "
    "reply exactly as: suit on: <name>; suit off: <name>"
)

RULES = """Naming rules:
1. A bite from a radioactive creature, or turning into a creature, is a mutation: the creature's name goes in front of the current name. A man bitten by a radioactive spider is Spider-Man.
2. A bite from an ordinary creature changes nothing. If the riddle doesn't say a creature is radioactive, assume it is not.
3. Fighting crime disguised or dressed as something is a costume: its name goes in front of the current name. A man dressed as a bat is Batman.
4. If old costumes stay on underneath, a mutation goes in front of the full current name: Batman bitten by a radioactive wolf is Wolf-Batman. If costumes come off first, they are removed before the mutation: that Batman becomes Wolf-Man.
5. Batman, Catwoman, Spider-Man, Ant-Man and Hawkman keep their names when they are the innermost part of a name."""


class LLMUnavailable(RuntimeError):
    pass


def total_ram_gb() -> float:
    return psutil.virtual_memory().total / 2**30


def pick_model(ram_gb: float | None = None) -> tuple[str, str]:
    """The model for this machine: SHELDON_LLM_MODEL if set, otherwise by RAM tier."""
    if override := os.environ.get("SHELDON_LLM_MODEL"):
        return override, next((size for _, model, size in MODEL_TIERS if model == override), "")
    ram_gb = total_ram_gb() if ram_gb is None else ram_gb
    return next((model, size) for limit, model, size in MODEL_TIERS if ram_gb < limit)


def _request(path: str, body: dict | None = None, host: str = OLLAMA_HOST, timeout: float = 300):
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(f"{host}{path}", data=data, headers={"Content-Type": "application/json"})
    try:
        return urllib.request.urlopen(request, timeout=timeout)
    except urllib.error.HTTPError as e:
        raise LLMUnavailable(f"Ollama error {e.code}: {e.read().decode(errors='replace')}") from e
    except (urllib.error.URLError, OSError) as e:
        raise LLMUnavailable(f"Ollama is not reachable at {host}") from e


def installed_models(host: str = OLLAMA_HOST) -> list[str] | None:
    """Models Ollama has pulled, or None if Ollama isn't running."""
    try:
        with _request("/api/tags", host=host, timeout=3) as response:
            return [m["name"] for m in json.loads(response.read())["models"]]
    except LLMUnavailable:
        return None


def is_installed(model: str, installed: list[str]) -> bool:
    return model in installed or f"{model}:latest" in installed


def chat(model: str, messages: list[dict], host: str = OLLAMA_HOST) -> str:
    body = {"model": model, "messages": messages, "stream": False, "options": {"temperature": 0, "seed": 0}}
    with _request("/api/chat", body, host) as response:
        return json.loads(response.read())["message"]["content"]


def stream_chat(model: str, messages: list[dict], host: str = OLLAMA_HOST) -> Iterator[str]:
    body = {"model": model, "messages": messages, "stream": True, "options": {"temperature": 0.3}}
    with _request("/api/chat", body, host) as response:
        for line in response:
            if line.strip():
                chunk = json.loads(line)
                yield chunk.get("message", {}).get("content", "")
                if chunk.get("done"):
                    return


def pull(model: str, host: str = OLLAMA_HOST) -> Iterator[dict]:
    """Download a model, yielding Ollama's progress updates ({"status", "completed", "total"})."""
    with _request("/api/pull", {"model": model, "stream": True}, host, timeout=3600) as response:
        for line in response:
            if line.strip():
                yield json.loads(line)


def parse_answer(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    both = re.search(r"suit on:\s*([^;\n]+?)\s*[;,\n]\s*suit off:\s*([^\n]+)", text, flags=re.IGNORECASE)
    if both:
        on, off = (s.strip().strip("*`\"'.").strip() for s in both.groups())
        return f"suit on: {on}; suit off: {off}"
    line = next((ln for ln in text.splitlines() if ln.strip()), "")
    line = re.sub(r"^\s*(final answer|answer)\s*:\s*", "", line, flags=re.IGNORECASE)
    return line.strip().strip("*`\"'").rstrip(".").strip()


def few_shot_examples(train_file: str = "data/generated/train.jsonl", k: int = 8, seed: int = 0) -> list[dict]:
    """A fixed, varied sample: both-answer riddles, stated suit assumptions, and anything else."""
    records = read_records(train_file)
    random.Random(seed).shuffle(records)
    picks = [r for r in records if r["ambiguous"]][:2]
    picks += [r for r in records if not r["ambiguous"] and r["suit_persists"] is not None][:2]
    picks += [r for r in records if r not in picks][: k - len(picks)]
    return picks


class LLMSolver:
    def __init__(self, model: str | None = None, mode: str = "rules", train_file: str = "data/generated/train.jsonl"):
        self.model = model or pick_model()[0]
        system = INSTRUCTIONS + ("\n\n" + RULES if mode == "rules" else "")
        self.prefix = [{"role": "system", "content": system}]
        if mode == "few":
            for r in few_shot_examples(train_file):
                self.prefix += [{"role": "user", "content": r["input"]}, {"role": "assistant", "content": r["target"]}]

    def __call__(self, texts: list[str]) -> list[str]:
        return [parse_answer(chat(self.model, self.prefix + [{"role": "user", "content": t}])) for t in texts]
