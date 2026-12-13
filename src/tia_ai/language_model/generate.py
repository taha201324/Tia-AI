"""Generate text using a trained Tia AI checkpoint."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

from .checkpoint import load_checkpoint
from .tokenizer import BOS_ID, ByteTokenizer


def generate_text(
    checkpoint: Path,
    prompt: str,
    *,
    max_new_tokens: int = 160,
    temperature: float = 0.8,
    top_k: int = 40,
    device: str = "auto",
) -> str:
    if device == "auto":
        target = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        target = torch.device(device)
    model, _ = load_checkpoint(checkpoint, target)
    tokenizer = ByteTokenizer()
    ids = tokenizer.encode(prompt)
    if not ids:
        ids = [BOS_ID]
    input_ids = torch.tensor([ids], dtype=torch.long, device=target)
    output = model.generate(
        input_ids,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
    )
    return tokenizer.decode(output[0].tolist())


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate text with Tia AI")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/latest.pt"))
    parser.add_argument("--prompt", default="سلام! من تیا هستم.")
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()
    try:
        print(
            generate_text(
                args.checkpoint,
                args.prompt,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_k=args.top_k,
                device=args.device,
            )
        )
    except (OSError, ValueError, RuntimeError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()
