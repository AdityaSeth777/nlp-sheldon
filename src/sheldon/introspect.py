"""Run T5 once and record its real internals for the "brain" view: subword pieces, embeddings,
per-layer encoder activity, and every decoding step's probabilities and cross-attention."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from sheldon.t5 import MAX_LENGTH, PREFIX


@dataclass
class LayerInfo:
    index: int
    most_changed: list[tuple[str, float]]  # words this layer rewrote most (relative)
    strongest_link: tuple[str, str, float]  # (word, word it attends to, weight), averaged over heads


@dataclass
class DecodeStep:
    piece: str
    prob: float
    top: list[tuple[str, float]]
    looked_at: list[tuple[str, float]]  # cross-attention, averaged over layers and heads, per word
    so_far: str


@dataclass
class T5Trace:
    pieces: list[str]
    ids: list[int]
    words: list[str]
    embeddings: list[tuple[str, list[float]]]
    layers: list[LayerInfo]
    steps: list[DecodeStep]
    answer: str
    confidence: float
    seconds: float
    config: dict = field(default_factory=dict)


def _words(pieces: list[str], skip: int) -> tuple[list[str], list[int]]:
    """Group SentencePiece pieces into words; return words and each piece's word index (-1 = ignore)."""
    words, owner = [], []
    for i, piece in enumerate(pieces):
        if i < skip or piece in {"</s>", "<pad>"}:
            owner.append(-1)
            continue
        if piece.startswith("▁") or not words or owner[-1] == -1:
            words.append(piece.lstrip("▁"))
        else:
            words[-1] += piece
        owner.append(len(words) - 1)
    seen: dict[str, int] = {}
    labels = []
    for word in (w.strip(",.?!;:") or w for w in words):
        seen[word] = seen.get(word, 0) + 1
        labels.append(word if seen[word] == 1 else f"{word} ({seen[word]})")
    return labels, owner


def _per_word(values: torch.Tensor, owner: list[int], n_words: int) -> torch.Tensor:
    out = torch.zeros(n_words)
    for i, w in enumerate(owner):
        if w >= 0:
            out[w] += values[i]
    return out


def _content(word: str) -> bool:
    return any(c.isalpha() for c in word) and word.lower() not in {"a", "an", "the", "and", "then", "by", "as", "if"}


class T5Introspector:
    def __init__(self, path: str):
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(path, attn_implementation="eager").eval()
        cfg = self.model.config
        self.config = {
            "params": sum(p.numel() for p in self.model.parameters()),
            "encoder_layers": cfg.num_layers,
            "decoder_layers": cfg.num_decoder_layers,
            "heads": cfg.num_heads,
            "d_model": cfg.d_model,
            "vocab": cfg.vocab_size,
        }
        self.prefix_len = len(self.tokenizer(PREFIX, add_special_tokens=False).input_ids)

    @torch.no_grad()
    def run(self, text: str) -> T5Trace:
        started = time.perf_counter()
        enc = self.tokenizer(PREFIX + text, return_tensors="pt", truncation=True, max_length=MAX_LENGTH)
        out = self.model.generate(
            **enc, max_new_tokens=64, output_attentions=True, output_hidden_states=True,
            output_logits=True, return_dict_in_generate=True,
        )
        seconds = time.perf_counter() - started

        ids = enc.input_ids[0].tolist()
        pieces = self.tokenizer.convert_ids_to_tokens(ids)
        words, owner = _words(pieces, self.prefix_len)
        content = torch.tensor([_content(w) for w in words])

        embed = self.model.shared.weight[enc.input_ids[0]]
        embeddings = []
        for w in range(len(words)):
            if content[w] and len(embeddings) < 6:
                i = owner.index(w)
                embeddings.append((words[w], embed[i, :24].tolist()))

        layers = []
        hidden = out.encoder_hidden_states
        for layer in range(len(hidden) - 1):
            change = (hidden[layer + 1][0] - hidden[layer][0]).norm(dim=-1)
            per_word = _per_word(change, owner, len(words)) * content
            per_word = per_word / (per_word.max() or 1)
            top = per_word.topk(min(3, len(words)))
            most_changed = [(words[i], float(v)) for v, i in zip(top.values, top.indices) if v > 0]

            attn = out.encoder_attentions[layer][0].mean(0)  # (src, src) averaged over heads
            link = (-1, -1, 0.0)
            for q in range(len(pieces)):
                wq = owner[q]
                if wq < 0 or not content[wq]:
                    continue
                row = _per_word(attn[q], owner, len(words)) * content
                row[wq] = 0
                k = int(row.argmax())
                if row[k] > link[2]:
                    link = (wq, k, float(row[k]))
            strongest = (words[link[0]], words[link[1]], link[2]) if link[0] >= 0 else ("", "", 0.0)
            layers.append(LayerInfo(layer + 1, most_changed, strongest))

        steps, log_prob = [], 0.0
        generated = out.sequences[0][1:].tolist()
        so_far_ids: list[int] = []
        for s, token_id in enumerate(generated):
            probs = torch.softmax(out.logits[s][0].float(), dim=-1)
            top = probs.topk(5)
            cross = torch.stack([layer[0].mean(0)[0] for layer in out.cross_attentions[s]]).mean(0)
            per_word = _per_word(cross, owner, len(words)) * content
            looked = per_word.topk(min(3, len(words)))
            prob = float(probs[token_id])
            log_prob += float(torch.log(probs[token_id]))
            if token_id == self.tokenizer.eos_token_id:
                break
            so_far_ids.append(token_id)
            steps.append(DecodeStep(
                piece=self.tokenizer.convert_ids_to_tokens(token_id),
                prob=prob,
                top=[(self.tokenizer.convert_ids_to_tokens(int(i)), float(p)) for p, i in zip(top.values, top.indices)],
                looked_at=[(words[int(i)], float(v)) for v, i in zip(looked.values, looked.indices) if v > 0],
                so_far=self.tokenizer.decode(so_far_ids, skip_special_tokens=True),
            ))

        answer = self.tokenizer.decode(out.sequences[0], skip_special_tokens=True)
        return T5Trace(
            pieces=pieces, ids=ids, words=words, embeddings=embeddings, layers=layers, steps=steps,
            answer=answer, confidence=float(torch.exp(torch.tensor(log_prob))), seconds=seconds, config=self.config,
        )
