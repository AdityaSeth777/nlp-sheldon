"""Deep learning: fine-tune T5, an encoder–decoder Transformer, to answer riddles as text-to-text."""

from __future__ import annotations

import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import (
    AutoConfig,
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
    set_seed,
)

from sheldon.data import read_records
from sheldon.metrics import exact_match

PREFIX = "solve riddle: "
MAX_LENGTH = 128


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def generate(model, tokenizer, texts: list[str], device, batch_size: int = 64, num_beams: int = 1) -> list[str]:
    model.eval()
    out = []
    for i in range(0, len(texts), batch_size):
        batch = tokenizer(
            [PREFIX + t for t in texts[i : i + batch_size]],
            return_tensors="pt", padding=True, truncation=True, max_length=MAX_LENGTH,
        ).to(device)
        ids = model.generate(**batch, max_new_tokens=64, num_beams=num_beams)
        out += tokenizer.batch_decode(ids, skip_special_tokens=True)
    return out


class T5Solver:
    def __init__(self, path: str | Path, num_beams: int = 1):
        self.device = pick_device()
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(path).to(self.device)
        self.num_beams = num_beams

    def __call__(self, texts: list[str]) -> list[str]:
        return generate(self.model, self.tokenizer, texts, self.device, num_beams=self.num_beams)


@dataclass
class TrainConfig:
    train_file: str = "data/generated/train.jsonl"
    val_file: str = "data/generated/val.jsonl"
    out_dir: str = "models/t5-sheldon"
    base_model: str = "t5-small"
    from_scratch: bool = False
    epochs: int = 3
    batch_size: int = 32
    lr: float = 3e-4
    warmup_ratio: float = 0.06
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    val_limit: int = 500
    train_limit: int | None = None  # a seeded random subset, for learning curves
    seed: int = 42


def _collate(tokenizer):
    def collate(records: list[dict]) -> dict:
        batch = tokenizer(
            [PREFIX + r["input"] for r in records],
            text_target=[r["target"] for r in records],
            padding=True, truncation=True, max_length=MAX_LENGTH, return_tensors="pt",
        )
        # Padding positions are ignored by the cross-entropy loss.
        batch["labels"][batch["labels"] == tokenizer.pad_token_id] = -100
        return batch
    return collate


@torch.no_grad()
def _val_loss(model, loader, device) -> float:
    model.eval()
    total, n = 0.0, 0
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        total += model(**batch).loss.item() * len(batch["input_ids"])
        n += len(batch["input_ids"])
    return total / n


def train(cfg: TrainConfig) -> dict:
    set_seed(cfg.seed)
    device = pick_device()
    out_dir = Path(cfg.out_dir)
    tokenizer = AutoTokenizer.from_pretrained(cfg.base_model)
    if cfg.from_scratch:
        model = AutoModelForSeq2SeqLM.from_config(AutoConfig.from_pretrained(cfg.base_model))
    else:
        model = AutoModelForSeq2SeqLM.from_pretrained(cfg.base_model)
    model.to(device)

    train_records = read_records(cfg.train_file)
    if cfg.train_limit:
        random.Random(0).shuffle(train_records)
        train_records = train_records[: cfg.train_limit]
    val_records = read_records(cfg.val_file)[: cfg.val_limit]
    collate = _collate(tokenizer)
    train_loader = DataLoader(
        train_records, batch_size=cfg.batch_size, shuffle=True, collate_fn=collate,
        generator=torch.Generator().manual_seed(cfg.seed),
    )
    val_loader = DataLoader(val_records, batch_size=64, collate_fn=collate)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    total_steps = cfg.epochs * len(train_loader)
    scheduler = get_linear_schedule_with_warmup(optimizer, math.ceil(cfg.warmup_ratio * total_steps), total_steps)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"device={device} params={n_params / 1e6:.1f}M train={len(train_records)} val={len(val_records)} "
          f"steps={total_steps} init={'random' if cfg.from_scratch else cfg.base_model}")

    log = {"config": asdict(cfg), "device": str(device), "params": n_params, "steps": [], "epochs": []}
    log_every = max(1, len(train_loader) // 20)
    best_em, step, running = -1.0, 0, []
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        for batch in tqdm(train_loader, desc=f"epoch {epoch}/{cfg.epochs}", leave=False):
            batch = {k: v.to(device) for k, v in batch.items()}
            loss = model(**batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            step += 1
            running.append(loss.item())
            if step % log_every == 0:
                log["steps"].append({"step": step, "loss": sum(running) / len(running), "lr": scheduler.get_last_lr()[0]})
                running = []

        val_loss = _val_loss(model, val_loader, device)
        predictions = generate(model, tokenizer, [r["input"] for r in val_records], device)
        val_em = exact_match(predictions, [r["target"] for r in val_records])
        log["epochs"].append({"epoch": epoch, "step": step, "val_loss": val_loss, "val_exact_match": val_em})
        print(f"epoch {epoch}: train_loss={log['steps'][-1]['loss']:.4f} val_loss={val_loss:.4f} val_exact_match={val_em:.1%}")
        if val_em > best_em:
            best_em = val_em
            model.save_pretrained(out_dir)
            tokenizer.save_pretrained(out_dir)

    log["best_val_exact_match"] = best_em
    (out_dir / "training_log.json").write_text(json.dumps(log, indent=2))
    plot_training(log, out_dir / "training_curve.png")
    print(f"saved best checkpoint (val exact match {best_em:.1%}) to {out_dir}")
    return log


def plot_training(log: dict, path: str | Path, title: str | None = None) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted, grid, series = "#191919", "#666666", "#e6e6e6", "#257de0"
    fig, (ax_loss, ax_em) = plt.subplots(1, 2, figsize=(10, 3.6), dpi=150)
    steps = [s["step"] for s in log["steps"]]
    ax_loss.plot(steps, [s["loss"] for s in log["steps"]], color=series, linewidth=2)
    ax_loss.set_yscale("log")
    ax_loss.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax_loss.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax_loss.set_title("Training loss (log scale)", loc="left", color=ink, fontsize=11)
    ax_loss.set_xlabel("step", color=muted)

    epochs = [e["epoch"] for e in log["epochs"]]
    ems = [100 * e["val_exact_match"] for e in log["epochs"]]
    ax_em.plot(epochs, ems, color=series, linewidth=2, marker="o", markersize=8,
               markeredgecolor="white", markeredgewidth=2)
    for x, y in zip(epochs, ems):
        ax_em.annotate(f"{y:.1f}%", (x, y), textcoords="offset points", xytext=(0, 10),
                       ha="center", color=ink, fontsize=9)
    ax_em.set_ylim(0, 118)
    ax_em.set_yticks(range(0, 101, 20))
    ax_em.set_xticks(epochs)
    ax_em.set_xlim(epochs[0] - 0.3, epochs[-1] + 0.3)
    ax_em.set_title("Validation exact match (%)", loc="left", color=ink, fontsize=11)
    ax_em.set_xlabel("epoch", color=muted)

    for ax in (ax_loss, ax_em):
        ax.grid(True, color=grid, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=muted, labelsize=9)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(grid)
    if title:
        fig.suptitle(title, x=0.01, ha="left", color=ink, fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)
