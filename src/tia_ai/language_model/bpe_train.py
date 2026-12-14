"""Train and resume the BPE-based Tia language model."""

from __future__ import annotations

import argparse
import hashlib
import math
import random
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch

from .bpe_model import BPEModelConfig, BPETiaGPT


class TokenFiles:
    def __init__(self, directory: Path) -> None:
        train_path = directory / "train.bin"
        val_path = directory / "val.bin"
        for path in (train_path, val_path):
            if not path.is_file() or path.stat().st_size % 2:
                raise FileNotFoundError(f"Missing or invalid token file: {path}")
        self.train = np.memmap(train_path, dtype=np.uint16, mode="r")
        self.val = np.memmap(val_path, dtype=np.uint16, mode="r")
        if len(self.train) < 1000 or len(self.val) < 1000:
            raise ValueError("Train and validation files must each contain at least 1000 tokens")

    def batch(
        self, split: str, batch_size: int, sequence_length: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        tokens = self.train if split == "train" else self.val
        max_start = len(tokens) - sequence_length - 1
        if max_start < 1:
            raise ValueError(f"{split} split is too small for sequence length")
        starts = np.random.randint(0, max_start + 1, size=batch_size)
        rows = np.stack([
            tokens[start:start + sequence_length + 1] for start in starts
        ]).astype(np.int64)
        batch = torch.from_numpy(rows).to(device=device, dtype=torch.long)
        return batch[:, :-1], batch[:, 1:]


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_checkpoint(
    path: Path, model: BPETiaGPT, optimizer: torch.optim.Optimizer,
    scaler: torch.cuda.amp.GradScaler, step: int, best_val_loss: float,
    tokenizer_sha256: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_config": model.config.to_dict(),
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scaler_state": scaler.state_dict(),
        "step": step,
        "best_val_loss": best_val_loss,
        "tokenizer_sha256": tokenizer_sha256,
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


@torch.no_grad()
def evaluate(
    model: BPETiaGPT, corpus: TokenFiles, args: argparse.Namespace,
    device: torch.device, amp_dtype: torch.dtype | None, batches: int = 16,
) -> float:
    was_training = model.training
    model.eval()
    values = []
    try:
        for _ in range(batches):
            x, y = corpus.batch("val", args.batch_size, args.sequence_length, device)
            context = (
                torch.autocast("cuda", dtype=amp_dtype)
                if device.type == "cuda" and amp_dtype is not None
                else nullcontext()
            )
            with context:
                _, loss = model(x, y)
            if loss is None or not torch.isfinite(loss):
                raise RuntimeError("Validation loss became non-finite")
            values.append(float(loss.item()))
    finally:
        model.train(was_training)
    return sum(values) / len(values)


def train(args: argparse.Namespace) -> None:
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if args.device == "cuda" else "cpu")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")

    config = BPEModelConfig.from_json(args.config)
    if args.sequence_length > config.block_size:
        raise ValueError("sequence_length cannot exceed model block_size")
    corpus = TokenFiles(args.data_dir)
    tokenizer_sha = file_sha256(args.tokenizer)

    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    latest_path = output / "latest.pt"
    best_path = output / "best.pt"

    model = BPETiaGPT(config).to(device)
    model.gradient_checkpointing = args.gradient_checkpointing
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay,
        fused=(device.type == "cuda"),
    )

    if device.type == "cuda":
        if args.precision == "bf16" or (
            args.precision == "auto" and torch.cuda.is_bf16_supported()
        ):
            amp_dtype = torch.bfloat16
        elif args.precision in ("auto", "fp16"):
            amp_dtype = torch.float16
        else:
            amp_dtype = None
    else:
        amp_dtype = None

    scaler = torch.cuda.amp.GradScaler(
        enabled=(device.type == "cuda" and amp_dtype == torch.float16)
    )

    start_step = 0
    best_val_loss = float("inf")
    if args.resume:
        if not latest_path.is_file():
            raise FileNotFoundError(f"Cannot resume without {latest_path}")
        payload = torch.load(latest_path, map_location=device, weights_only=True)
        if payload["model_config"] != config.to_dict():
            raise ValueError("Checkpoint model configuration does not match")
        if payload["tokenizer_sha256"] != tokenizer_sha:
            raise ValueError("Tokenizer differs from checkpoint; refusing unsafe resume")
        model.load_state_dict(payload["model_state"])
        optimizer.load_state_dict(payload["optimizer_state"])
        if payload.get("scaler_state"):
            scaler.load_state_dict(payload["scaler_state"])
        start_step = int(payload["step"])
        best_val_loss = float(payload.get("best_val_loss", float("inf")))
        if start_step >= args.steps:
            raise ValueError(f"Already at step {start_step}; choose a larger --steps target")
        print(f"Resuming from step {start_step}")

    if args.precision == "fp32":
        amp_dtype = None
        scaler = torch.cuda.amp.GradScaler(enabled=False)

    model.train()
    started = time.time()
    print(
        f"parameters={model.parameter_count():,} | device={device} | "
        f"amp={amp_dtype} | batch={args.batch_size} x {args.grad_accum} "
        f"| sequence={args.sequence_length}"
    )

    def learning_rate(step: int) -> float:
        if step <= args.warmup_steps:
            return args.learning_rate * step / max(1, args.warmup_steps)
        progress = (step - args.warmup_steps) / max(1, args.steps - args.warmup_steps)
        progress = min(1.0, max(0.0, progress))
        return args.learning_rate * (
            0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))
        )

    for step in range(start_step + 1, args.steps + 1):
        lr = learning_rate(step)
        for group in optimizer.param_groups:
            group["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        total_loss = 0.0
        for _ in range(args.grad_accum):
            x, y = corpus.batch("train", args.batch_size, args.sequence_length, device)
            context = (
                torch.autocast("cuda", dtype=amp_dtype)
                if device.type == "cuda" and amp_dtype is not None
                else nullcontext()
            )
            with context:
                _, loss = model(x, y)
                if loss is None or not torch.isfinite(loss):
                    raise RuntimeError("Training loss became non-finite")
                scaled_loss = loss / args.grad_accum
            scaler.scale(scaled_loss).backward()
            total_loss += float(loss.detach().item())

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        scaler.step(optimizer)
        scaler.update()

        if step == 1 or step % args.log_interval == 0:
            print(
                f"step {step}/{args.steps} | train {total_loss / args.grad_accum:.4f} "
                f"| lr {lr:.2e} | {time.time() - started:.1f}s",
                flush=True,
            )

        if step % args.eval_interval == 0 or step == args.steps:
            val_loss = evaluate(model, corpus, args, device, amp_dtype)
            print(f"validation loss: {val_loss:.4f}", flush=True)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                save_checkpoint(
                    best_path, model, optimizer, scaler, step, best_val_loss, tokenizer_sha
                )
                print(f"NEW BEST checkpoint | step {step}", flush=True)

            save_checkpoint(
                latest_path, model, optimizer, scaler, step, best_val_loss, tokenizer_sha
            )

    save_checkpoint(
        latest_path, model, optimizer, scaler, args.steps, best_val_loss, tokenizer_sha
    )
    print(f"Training finished. Best validation loss: {best_val_loss:.4f}")
    print(f"Latest checkpoint: {latest_path}")
    print(f"Best checkpoint: {best_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Tia BPE model")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=100000,
                        help="Final target step, not additional steps")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--sequence-length", type=int, default=512)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--eval-interval", type=int, default=1000)
    parser.add_argument("--log-interval", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--precision", choices=["auto", "fp32", "fp16", "bf16"],
                        default="auto")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    positive = (
        args.steps, args.batch_size, args.sequence_length, args.grad_accum,
        args.eval_interval, args.log_interval,
    )
    if min(positive) < 1:
        parser.error("step counts, batch sizes and intervals must be positive")
    try:
        train(args)
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()
