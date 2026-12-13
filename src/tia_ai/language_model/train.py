"""Train TiaGPT from random initialization."""

from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

from .checkpoint import load_checkpoint, save_checkpoint
from .data import TokenCorpus
from .model import TiaGPT
from .model_config import ModelConfig


def choose_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available in this PyTorch installation")
    return device


@torch.no_grad()
def estimate_loss(
    model: TiaGPT,
    corpus: TokenCorpus,
    *,
    batch_size: int,
    sequence_length: int,
    device: torch.device,
    batches: int = 8,
) -> float:
    model.eval()
    values: list[float] = []
    for _ in range(batches):
        x, y = corpus.batch(
            batch_size=batch_size,
            sequence_length=sequence_length,
            device=device,
            split="val",
        )
        _, loss = model(x, y)
        assert loss is not None
        values.append(float(loss.item()))
    model.train()
    return sum(values) / len(values)


def train(args: argparse.Namespace) -> Path:
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = choose_device(args.device)
    config = ModelConfig.from_json(args.config)
    if args.sequence_length > config.block_size:
        raise ValueError("--sequence-length cannot exceed block_size in the selected config")
    corpus = TokenCorpus(args.data)
    boundary, total = corpus.split()
    if boundary < args.sequence_length + 2 or total - boundary < args.sequence_length + 2:
        raise ValueError("Corpus is too small for the selected sequence length; add more text")

    model = TiaGPT(config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    start_step = 0
    latest = Path(args.output_dir) / "latest.pt"
    if args.resume:
        if not latest.is_file():
            raise FileNotFoundError(f"Cannot resume: {latest} does not exist")
        resumed_model, payload = load_checkpoint(latest, device)
        if resumed_model.config != config:
            raise ValueError("Checkpoint architecture does not match the selected config")
        model.load_state_dict(resumed_model.state_dict())
        if "optimizer_state" in payload:
            optimizer.load_state_dict(payload["optimizer_state"])
        start_step = int(payload.get("step", 0))
        print(f"Resuming from step {start_step}")

    model.train()
    started = time.time()
    for step in range(start_step + 1, args.steps + 1):
        x, y = corpus.batch(
            batch_size=args.batch_size,
            sequence_length=args.sequence_length,
            device=device,
            split="train",
        )
        _, loss = model(x, y)
        assert loss is not None
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()

        if step == 1 or step % args.log_interval == 0:
            print(
                f"step {step:>7}/{args.steps} | train loss {loss.item():.4f} "
                f"| {time.time() - started:.1f}s"
            )

        if step % args.eval_interval == 0:
            val_loss = estimate_loss(
                model,
                corpus,
                batch_size=args.batch_size,
                sequence_length=args.sequence_length,
                device=device,
            )
            print(f"validation loss: {val_loss:.4f}")
            save_checkpoint(
                latest,
                model,
                optimizer=optimizer,
                step=step,
                extra={"val_loss": val_loss, "seed": args.seed},
            )

    save_checkpoint(latest, model, optimizer=optimizer, step=args.steps, extra={"seed": args.seed})
    print(f"Saved checkpoint: {latest}")
    return latest


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the Tia AI language model from scratch")
    parser.add_argument("--data", type=Path, default=Path("data/processed/corpus.bin"))
    parser.add_argument("--config", type=Path, default=Path("configs/tiny.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--sequence-length", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--log-interval", type=int, default=50)
    parser.add_argument("--eval-interval", type=int, default=250)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--resume", action="store_true", help="Continue from checkpoints/latest.pt")
    args = parser.parse_args()
    if min(
        args.steps,
        args.batch_size,
        args.sequence_length,
        args.log_interval,
        args.eval_interval,
    ) < 1:
        parser.error("steps, batch-size, sequence-length and intervals must be positive")
    try:
        train(args)
    except (OSError, ValueError, RuntimeError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()
