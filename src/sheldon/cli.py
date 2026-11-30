"""Command-line interface: `sheldon <command> --help` for details."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

SUIT = {"on": True, "off": False}


def cmd_generate(args) -> None:
    from sheldon.data import write_records
    from sheldon.generate import extend_train, generate, save

    if args.extend:
        records = extend_train(args.out, args.extend)
        path = Path(args.out) / f"train_{len(records) // 1000}k.jsonl"
        write_records(path, records)
        print(f"{len(records)} training riddles (existing + {args.extend} new, test splits untouched) → {path}")
        return

    sizes = {"train": args.train, "val": args.val, "test_iid": args.test_iid,
             "test_combo": args.test_combo, "test_long": args.test_long}
    splits = generate(seed=args.seed, sizes=sizes)
    save(splits, args.out)
    for split, records in splits.items():
        print(f"{split:>10}: {len(records):>6} riddles → {Path(args.out) / f'{split}.jsonl'}")


def cmd_train(args) -> None:
    from sheldon.t5 import TrainConfig, train

    train(TrainConfig(
        train_file=args.train_file, val_file=args.val_file, out_dir=args.out, base_model=args.base_model,
        from_scratch=args.from_scratch, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
        train_limit=args.train_limit, seed=args.seed,
    ))


def cmd_reason(args) -> None:
    from dataclasses import replace

    from sheldon.extract import ExtractionError, extract
    from sheldon.kr import explain, solve

    try:
        riddle = extract(args.text)
    except ExtractionError as e:
        sys.exit(f"Could not parse the riddle: {e}")
    if args.suit:
        riddle = replace(riddle, suit_persists=SUIT[args.suit])
    print(explain(solve(riddle)))


def cmd_solve(args) -> None:
    from sheldon.evaluate import kr_system

    print(f"Riddle: {args.text}\n")
    print(f"{'KR (spaCy → reasoner)':<28} {kr_system()([args.text])[0] or '(could not parse)'}")
    if Path(args.t5).exists():
        from sheldon.t5 import T5Solver

        print(f"{'T5 (' + Path(args.t5).name + ')':<28} {T5Solver(args.t5)([args.text])[0]}")
    else:
        print(f"{'T5':<28} (no model at {args.t5}; run `sheldon train`)")
    if args.llm:
        from sheldon.llm import LLMSolver, LLMUnavailable

        try:
            print(f"{'LLM (' + args.llm + ', ' + args.llm_mode + ')':<28} {LLMSolver(args.llm, args.llm_mode)([args.text])[0]}")
        except LLMUnavailable as e:
            print(f"{'LLM':<28} ({e})")


def cmd_evaluate(args) -> None:
    from sheldon.evaluate import evaluate

    evaluate(args.systems, args.splits, data_dir=args.data_dir, limit=args.limit,
             llm_limit=args.llm_limit, out_dir=args.out)


def cmd_chat(args) -> None:
    from sheldon.tui import run

    run(args.t5, args.mode)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="sheldon",
        description="Can NLP and KR solve Sheldon's riddle? Run with no command to chat with Sheldon.",
    )
    sub = parser.add_subparsers(dest="command")

    p = sub.add_parser("chat", help="talk to Sheldon in the interactive terminal (the default)")
    p.add_argument("--t5", default="models/t5-sheldon")
    p.add_argument("--mode", choices=["expanded", "quick"], help="skip Sheldon's question and pick a mode")
    p.set_defaults(func=cmd_chat)

    p = sub.add_parser("generate", help="generate the synthetic riddle dataset")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="data/generated")
    p.add_argument("--train", type=int, default=20000)
    p.add_argument("--val", type=int, default=1000)
    p.add_argument("--test-iid", type=int, default=1000)
    p.add_argument("--test-combo", type=int, default=500)
    p.add_argument("--test-long", type=int, default=500)
    p.add_argument("--extend", type=int, metavar="N",
                   help="write a bigger training set: the existing one plus N new problems, test splits unchanged")
    p.set_defaults(func=cmd_generate)

    p = sub.add_parser("train", help="fine-tune T5 on the generated riddles")
    p.add_argument("--train-file", default="data/generated/train.jsonl")
    p.add_argument("--val-file", default="data/generated/val.jsonl")
    p.add_argument("--out", default="models/t5-sheldon")
    p.add_argument("--base-model", default="t5-small")
    p.add_argument("--from-scratch", action="store_true", help="random init: no pre-training")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--train-limit", type=int, help="train on a seeded random subset of this many riddles")
    p.add_argument("--seed", type=int, default=42)
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("reason", help="parse a riddle with spaCy and solve it with the KR reasoner, step by step")
    p.add_argument("text")
    p.add_argument("--suit", choices=SUIT, help="answer Penny's question: does the old suit stay on underneath?")
    p.set_defaults(func=cmd_reason)

    p = sub.add_parser("solve", help="answer a riddle with every available system, side by side")
    p.add_argument("text")
    p.add_argument("--t5", default="models/t5-sheldon")
    p.add_argument("--llm", help="Ollama model name, e.g. llama3.2")
    p.add_argument("--llm-mode", choices=["zero", "few", "rules"], default="rules")
    p.set_defaults(func=cmd_solve)

    p = sub.add_parser("evaluate", help="score systems on the test splits and write reports/")
    p.add_argument("--systems", nargs="+", default=["kr", "memorizer", "t5=models/t5-sheldon"],
                   help="kr | memorizer[=TRAIN_FILE] | t5=MODEL_DIR | llm=OLLAMA_MODEL[@zero|few|rules]")
    p.add_argument("--splits", nargs="+", default=["sheldon", "test_iid", "test_combo", "test_long"])
    p.add_argument("--data-dir", default="data/generated")
    p.add_argument("--limit", type=int, default=None, help="max riddles per split")
    p.add_argument("--llm-limit", type=int, default=100, help="max riddles per split for LLM systems")
    p.add_argument("--out", default="reports")
    p.set_defaults(func=cmd_evaluate)

    args = parser.parse_args(argv)
    if args.command is None:
        args = parser.parse_args(["chat", *(argv or [])])
    args.func(args)


if __name__ == "__main__":
    main()
