"""Generate text from a BPE Tia checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from tokenizers import Tokenizer

from .bpe_model import BPEModelConfig, BPETiaGPT


def generate(
    checkpoint: Path, tokenizer_path: Path, prompt: str, max_new_tokens: int,
    temperature: float, top_k: int, device_name: str,
) -> str:
    device = torch.device(
        "cuda" if device_name == "cuda" and torch.cuda.is_available() else "cpu"
    )
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    payload = torch.load(checkpoint, map_location=device, weights_only=True)
    config = BPEModelConfig.from_dict(payload["model_config"])
    model = BPETiaGPT(config).to(device)
    model.load_state_dict(payload["model_state"])
    model.eval()

    ids = tokenizer.encode(prompt).ids
    if not ids:
        bos_id = tokenizer.token_to_id("<|bos|>")
        ids = [bos_id if bos_id is not None else 0]
    input_ids = torch.tensor([ids], dtype=torch.long, device=device)
    eos_id = tokenizer.token_to_id("<|eos|>")
    output = model.generate(
        input_ids,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        eos_id=eos_id if eos_id is not None else -1,
    )
    return tokenizer.decode(output[0].tolist(), skip_special_tokens=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate with Tia BPE")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--prompt", default="هوش مصنوعی چیست؟")
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = parser.parse_args()
    print(generate(
        args.checkpoint, args.tokenizer, args.prompt, args.max_new_tokens,
        args.temperature, args.top_k, args.device,
    ))


if __name__ == "__main__":
    main()
