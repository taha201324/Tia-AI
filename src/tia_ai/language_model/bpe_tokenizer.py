"""Train and inspect Tia's Persian byte-level BPE tokenizer."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Iterator

from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

SPECIAL_TOKENS = ["<|pad|>", "<|bos|>", "<|eos|>", "<|unk|>"]


def is_validation_document(text: str) -> bool:
    digest = hashlib.blake2b(text.encode("utf-8"), digest_size=2).digest()
    return int.from_bytes(digest, "little") % 100 < 2


def iter_text(path: Path) -> Iterator[str]:
    with path.open("r", encoding="utf-8") as source:
        for line in source:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            text = row.get("text", "")
            if isinstance(text, str) and text.strip() and not is_validation_document(text):
                yield text


def count_lines(path: Path) -> int:
    with path.open("rb") as source:
        return sum(1 for _ in source)


def train_tokenizer(
    corpus: Path, output: Path, vocab_size: int = 8192, min_frequency: int = 2
) -> None:
    if not corpus.is_file():
        raise FileNotFoundError(f"Corpus not found: {corpus}")
    output.parent.mkdir(parents=True, exist_ok=True)

    tokenizer = Tokenizer(models.BPE(unk_token="<|unk|>"))
    tokenizer.normalizer = normalizers.Sequence([
        normalizers.NFKC(),
        normalizers.Replace("ي", "ی"),
        normalizers.Replace("ك", "ک"),
    ])
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )
    tokenizer.train_from_iterator(
        iter_text(corpus),
        trainer=trainer,
        length=count_lines(corpus),
    )
    tokenizer.save(str(output))

    print(f"Tokenizer saved: {output}")
    print(f"Vocabulary size: {tokenizer.get_vocab_size()}")
    for token in SPECIAL_TOKENS:
        print(f"{token}: {tokenizer.token_to_id(token)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Tia Persian BPE tokenizer")
    parser.add_argument("--corpus", type=Path, required=True, help="JSONL corpus")
    parser.add_argument("--output", type=Path, required=True, help="tokenizer.json")
    parser.add_argument("--vocab-size", type=int, default=8192)
    parser.add_argument("--min-frequency", type=int, default=2)
    args = parser.parse_args()
    train_tokenizer(args.corpus, args.output, args.vocab_size, args.min_frequency)


if __name__ == "__main__":
    main()
