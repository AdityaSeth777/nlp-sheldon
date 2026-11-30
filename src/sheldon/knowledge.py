"""Semantic search over a curated knowledge base, with an honest "I don't know" threshold.

Questions are embedded with MiniLM (a 6-layer sentence-embedding transformer, mean-pooled to
384 numbers) and compared to every known question by cosine similarity.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer

KB_PATH = Path(__file__).resolve().parents[2] / "data" / "knowledge.json"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
THRESHOLD = 0.55


@dataclass
class Hit:
    entry: dict
    question: str
    score: float
    allowed: bool  # False when the entry is about a name the question never mentions


@dataclass
class Retrieval:
    pieces: list[str]
    vector: list[float]
    hits: list[Hit]
    best: Hit | None
    threshold: float = THRESHOLD
    known_questions: int = 0


class Embedder:
    def __init__(self, name: str = EMBED_MODEL):
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.model = AutoModel.from_pretrained(name).eval()
        self.dims = self.model.config.hidden_size
        self.layers = self.model.config.num_hidden_layers

    @torch.no_grad()
    def encode(self, texts: list[str]) -> torch.Tensor:
        batch = self.tokenizer(texts, padding=True, truncation=True, max_length=128, return_tensors="pt")
        hidden = self.model(**batch).last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1).float()
        pooled = (hidden * mask).sum(1) / mask.sum(1)
        return torch.nn.functional.normalize(pooled, dim=-1)

    def pieces(self, text: str) -> list[str]:
        return self.tokenizer.tokenize(text)


class KnowledgeBase:
    def __init__(self, embedder: Embedder, path: str | Path = KB_PATH):
        self.embedder = embedder
        self.entries = json.loads(Path(path).read_text())
        self.index = [(i, q) for i, entry in enumerate(self.entries) for q in entry["questions"]]
        self.matrix = embedder.encode([q for _, q in self.index])

    def search(self, text: str, top: int = 5) -> Retrieval:
        vector = self.embedder.encode([text])[0]
        scores = self.matrix @ vector
        best_per_entry: dict[int, tuple[float, str]] = {}
        for (i, question), score in zip(self.index, scores.tolist()):
            if score > best_per_entry.get(i, (-1.0, ""))[0]:
                best_per_entry[i] = (score, question)
        lowered = text.lower()
        hits = []
        for i, (score, question) in sorted(best_per_entry.items(), key=lambda kv: -kv[1][0])[:top]:
            entry = self.entries[i]
            allowed = not entry.get("requires") or any(k in lowered for k in entry["requires"])
            hits.append(Hit(entry, question, score, allowed))
        best = next((h for h in hits if h.allowed and h.score >= THRESHOLD), None)
        return Retrieval(self.embedder.pieces(text), vector.tolist(), hits, best, THRESHOLD, len(self.index))
