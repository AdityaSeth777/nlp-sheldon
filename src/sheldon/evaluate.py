"""Evaluation: score every system on every split with exact match, and write reports/."""

from __future__ import annotations

import collections
import json
import re
from pathlib import Path
from typing import Callable

from sheldon.data import SHELDON_SET, read_records, write_records
from sheldon.metrics import exact_match, normalize

System = Callable[[list[str]], list[str]]

SPLIT_TITLES = {
    "sheldon": "Sheldon set",
    "test_iid": "test_iid",
    "test_combo": "test_combo",
    "test_long": "test_long",
}


def kr_system() -> System:
    from sheldon.extract import ExtractionError, extract
    from sheldon.kr import solve

    def predict(texts: list[str]) -> list[str]:
        out = []
        for text in texts:
            try:
                out.append(solve(extract(text)).answer)
            except ExtractionError:
                out.append("")
        return out

    return predict


def memorizer_system(train_file: str) -> System:
    """Look the riddle up in the training data; otherwise give the most common answer."""
    records = read_records(train_file)
    table = {normalize(r["input"]): r["target"] for r in records}
    fallback = collections.Counter(r["target"] for r in records).most_common(1)[0][0]
    return lambda texts: [table.get(normalize(t), fallback) for t in texts]


def build_system(spec: str) -> tuple[str, System, bool]:
    """Return (label, system, is_llm) for a spec like 'kr', 't5=models/t5-sheldon' or 'llm=llama3.2@rules'."""
    kind, _, arg = spec.partition("=")
    if kind == "kr":
        return "KR (spaCy + reasoner)", kr_system(), False
    if kind == "memorizer":
        return "Memorizer (lookup table)", memorizer_system(arg or "data/generated/train.jsonl"), False
    if kind == "t5":
        from sheldon.t5 import T5Solver

        return f"T5 ({Path(arg).name})", T5Solver(arg), False
    if kind == "llm":
        from sheldon.llm import LLMSolver

        model, _, mode = arg.partition("@")
        mode = mode or "rules"
        solver = LLMSolver(model or None, mode)
        return f"LLM ({solver.model}, {mode})", solver, True
    raise SystemExit(f"unknown system {spec!r}; use kr, memorizer[=FILE], t5=DIR or llm=MODEL[@MODE]")


def load_split(split: str, data_dir: str | Path) -> list[dict]:
    if split == "sheldon":
        return read_records(SHELDON_SET)
    path = Path(data_dir) / f"{split}.jsonl"
    if not path.exists():
        raise SystemExit(f"{path} not found; run `sheldon generate` first")
    return read_records(path)


def _slug(label: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", label.lower()).strip("-")


def _cell(text: str) -> str:
    return text.replace("|", "\\|") or "∅"


def evaluate(specs: list[str], splits: list[str], data_dir: str = "data/generated", limit: int | None = None,
             llm_limit: int = 100, out_dir: str = "reports") -> dict:
    out = Path(out_dir)
    data = {split: load_split(split, data_dir) for split in splits}
    results: dict[str, dict] = {}
    sheldon_predictions: dict[str, list[str]] = {}

    for spec in specs:
        label, system, is_llm = build_system(spec)
        results[label] = {}
        for split, records in data.items():
            cap = llm_limit if is_llm else limit
            records = records if split == "sheldon" or not cap else records[:cap]
            predictions = system([r["input"] for r in records])
            entry = {"n": len(records), "exact_match": exact_match(predictions, [r["target"] for r in records])}
            both = [(p, r["target"]) for p, r in zip(predictions, records) if r.get("ambiguous")]
            if both:
                entry["n_both"] = len(both)
                entry["exact_match_both"] = exact_match(*map(list, zip(*both)))
            results[label][split] = entry
            print(f"{label:<36} {split:<11} {entry['exact_match']:7.1%}  (n={len(records)})")
            write_records(out / "predictions" / f"{_slug(label)}__{split}.jsonl", [
                {**r, "prediction": p, "correct": normalize(p) == normalize(r["target"])}
                for r, p in zip(records, predictions)
            ])
            if split == "sheldon":
                sheldon_predictions[label] = predictions

    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(results, indent=2))
    (out / "results.md").write_text(_markdown(results, data, sheldon_predictions))
    print(f"wrote {out / 'results.md'} and {out / 'results.json'}")
    return results


def _markdown(results: dict, data: dict, sheldon_predictions: dict) -> str:
    splits = list(data)
    lines = [
        "# Results",
        "",
        "Exact match (%), higher is better. Case, spaces and hyphens are ignored. "
        "A riddle whose answer depends on Penny's question only counts if *both* answers are right.",
        "",
        "| System | " + " | ".join(f"{SPLIT_TITLES.get(s, s)} (n={len(data[s])})" for s in splits) + " |",
        "|---|" + "---:|" * len(splits),
    ]
    for label, by_split in results.items():
        cells = []
        for s in splits:
            e = by_split[s]
            cells.append(f"{100 * e['exact_match']:.1f}" + (f" (n={e['n']})" if e["n"] != len(data[s]) else ""))
        lines.append(f"| {label} | " + " | ".join(cells) + " |")

    with_both = [s for s in splits if any("n_both" in results[l][s] for l in results)]
    if with_both:
        lines += [
            "",
            "## Riddles where Penny's question decides the answer",
            "",
            "Exact match (%) on the riddles whose correct answer is `suit on: …; suit off: …`.",
            "",
            "| System | " + " | ".join(SPLIT_TITLES.get(s, s) for s in with_both) + " |",
            "|---|" + "---:|" * len(with_both),
        ]
        for label, by_split in results.items():
            cells = [
                f"{100 * by_split[s]['exact_match_both']:.1f} (n={by_split[s]['n_both']})" if "n_both" in by_split[s] else "–"
                for s in with_both
            ]
            lines.append(f"| {label} | " + " | ".join(cells) + " |")

    if sheldon_predictions:
        records = data["sheldon"]
        lines += ["", "## Sheldon set, riddle by riddle", ""]
        lines += [f"- **{r['id']}**: {r['input']}  \n  _{r['note']}_" for r in records]
        labels = list(sheldon_predictions)
        lines += ["", "| Riddle | Expected | " + " | ".join(labels) + " |", "|---|---|" + "---|" * len(labels)]
        for i, r in enumerate(records):
            cells = []
            for label in labels:
                p = sheldon_predictions[label][i]
                mark = "✓" if normalize(p) == normalize(r["target"]) else "✗"
                cells.append(f"{mark} {_cell(p)}")
            lines.append(f"| {r['id']} | {_cell(r['target'])} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"
