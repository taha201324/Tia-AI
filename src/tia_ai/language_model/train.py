"""Train TiaGPT from random initialization."""

from __future__ import annotations

import argparse
import random
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import ContextManager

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


def autocast_context(device: torch.device, precision: str) -> ContextManager:
    """Return a safe mixed-precision context; parameters and optimizer stay FP32."""
    if precision == "fp32" or device.type != "cuda":
        if precision == "bf16" and device.type != "cuda":
            raise RuntimeError("BF16 training currently requires a CUDA device")
        return nullcontext()
    if precision == "bf16":
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("This CUDA device does not support BF16")
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    if precision == "auto" and torch.cuda.is_bf16_supported():
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


def check_large_model_hardware(
    config: ModelConfig, device: torch.device, precision: str
) -> None:
    """Fail before allocating a billion-parameter model on unsuitable hardware."""
    parameter_count = (
        config.n_layer * (12 * config.n_embd * config.n_embd + 9 * config.n_embd)
        + (config.vocab_size + config.block_size + 2) * config.n_embd
    )
    if parameter_count < 900_000_000:
        return
    if device.type != "cuda":
        raise RuntimeError(
            "The ~1B model requires a CUDA GPU. CPU or the current 16 GB desktop is not a "
            "practical training target."
        )
    total_vram = torch.cuda.get_device_properties(device).total_memory
    supports_bf16 = torch.cuda.is_bf16_supported()
    minimum_gib = 24 if (precision == "bf16" or (precision == "auto" and supports_bf16)) else 32
    if total_vram < minimum_gib * 1024**3:
        available_gib = total_vram / 1024**3
        raise RuntimeError(
            f"The ~1B model needs at least {minimum_gib} GiB VRAM for this precision; "
            f"detected {available_gib:.1f} GiB."
        )
    if precision == "bf16" and not supports_bf16:
        raise RuntimeError("The selected GPU does not support BF16; use another GPU or FP32.")


@torch.no_grad()
def estimate_loss(
    model: TiaGPT,
    corpus: TokenCorpus,
    *,
    batch_size: int,
    sequence_length: int,
    device: torch.device,
    precision: str = "auto",
    batches: int = 8,
) -> float:
    was_training = model.training
    model.eval()
    values: list[float] = []
    try:
        for _ in range(batches):
            x, y = corpus.batch(
                batch_size=batch_size,
                sequence_length=sequence_length,
                device=device,
                split="val",
            )
            with autocast_context(device, precision):
                _, loss = model(x, y)
            assert loss is not None
            values.append(float(loss.item()))
    finally:
        model.train(was_training)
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
    check_large_model_hardware(config, device, args.precision)

    corpus = TokenCorpus(args.data)
    boundary, total = corpus.split()
    if boundary < args.sequence_length + 2 or total - boundary < args.sequence_length + 2:
        raise ValueError("Corpus is too small for the selected sequence length; add more text")

    model = TiaGPT(config).to(device)
    model.gradient_checkpointing = args.gradient_checkpointing
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
        fused=device.type == "cuda",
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
        if start_step >= args.steps:
            raise ValueError(
                f"Checkpoint is already at step {start_step}; choose a larger --steps target."
            )
        print(f"Resuming from step {start_step}")

    model.train()
    started = time.time()
    print(
        f"parameters={model.parameter_count():,} | device={device} | "
        f"precision={args.precision} | gradient_checkpointing={args.gradient_checkpointing} | "
        f"effective_batch={args.batch_size * args.gradient_accumulation_steps}"
    )

    for step in range(start_step + 1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        loss_total = 0.0
        for _micro_step in range(args.gradient_accumulation_steps):
            x, y = corpus.batch(
                batch_size=args.batch_size,
                sequence_length=args.sequence_length,
                device=device,
                split="train",
            )
            with autocast_context(device, args.precision):
                _, loss = model(x, y)
                assert loss is not None
                scaled_loss = loss / args.gradient_accumulation_steps
            scaled_loss.backward()
            loss_total += float(loss.detach().item())

        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()
        mean_loss = loss_total / args.gradient_accumulation_steps

        if step == 1 or step % args.log_interval == 0:
            print(
                f"step {step:>7}/{args.steps} | train loss {mean_loss:.4f} "
                f"| {time.time() - started:.1f}s"
            )

        if step % args.eval_interval == 0:
            val_loss = estimate_loss(
                model,
                corpus,
                batch_size=args.batch_size,
                sequence_length=args.sequence_length,
                device=device,
                precision=args.precision,
            )
            print(f"validation loss: {val_loss:.4f}")
            save_checkpoint(
                latest,
                model,
                optimizer=optimizer,
                step=step,
                extra={
                    "val_loss": val_loss,
                    "seed": args.seed,
                    "precision": args.precision,
                    "gradient_checkpointing": args.gradient_checkpointing,
                },
            )

    save_checkpoint(
        latest,
        model,
        optimizer=optimizer,
        step=args.steps,
        extra={
            "seed": args.seed,
            "precision": args.precision,
            "gradient_checkpointing": args.gradient_checkpointing,
        },
    )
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
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--precision", choices=["auto", "fp32", "bf16"], default="auto")
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--log-interval", type=int, default=50)
    parser.add_argument("--eval-interval", type=int, default=250)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--resume", action="store_true", help="Continue from checkpoints/latest.pt")
    args = parser.parse_args()
    positive_values = (
        args.steps,
        args.batch_size,
        args.sequence_length,
        args.gradient_accumulation_steps,
        args.log_interval,
        args.eval_interval,
    )
    if min(positive_values) < 1:
        parser.error("steps, batch sizes, sequence length and intervals must be positive")
    try:
        train(args)
    except (OSError, ValueError, RuntimeError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()
