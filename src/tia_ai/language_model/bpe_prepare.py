"""Encode JSONL documents into train/validation uint16 streams."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer


def prepare(corpus: Path, tokenizer_path: Path, output_dir: Path) -> None:
    if not corpus.is_file():
        raise FileNotFoundError(corpus)
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    eos_id = tokenizer.token_to_id("<|eos|>")
    if eos_id is None:
        raise ValueError("Tokenizer is missing <|eos|>")
    if tokenizer.get_vocab_size() > 65535:
        raise ValueError("uint16 storage supports vocabularies up to 65535")

    output_dir.mkdir(parents=True, exist_ok=True)
    train_path = output_dir / "train.bin"
    val_path = output_dir / "val.bin"
    train_docs = val_docs = train_tokens = val_tokens = 0

    with corpus.open("r", encoding="utf-8") as source, \
         train_path.open("wb") as train_file, val_path.open("wb") as val_file:
        for line_number, line in enumerate(source, 1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            text = row.get("text", "")
            if not isinstance(text, str) or not text.strip():
                continue

            ids = tokenizer.encode(text).ids
            if not ids:
                continue
            ids.append(eos_id)
            values = np.asarray(ids, dtype=np.uint16)

            digest = hashlib.blake2b(
                text.encode("utf-8"), digest_size=2
            ).digest()
            is_validation = int.from_bytes(digest, "little") % 100 < 2
            if is_validation:
                values.tofile(val_file)
                val_docs += 1
                val_tokens += len(values)
            else:
                values.tofile(train_file)
                train_docs += 1
                train_tokens += len(values)

            if line_number % 10000 == 0:
                print(
                    f"Processed {line_number:,} rows | "
                    f"train tokens {train_tokens:,} | val tokens {val_tokens:,}",
                    flush=True,
                )

    if train_tokens < 10000 or val_tokens < 1000:
        raise ValueError("Encoded corpus is too small; verify the JSONL and tokenizer.")

    manifest = {
        "source": str(corpus),
        "tokenizer": str(tokenizer_path),
        "vocab_size": tokenizer.get_vocab_size(),
        "dtype": "uint16",
        "split_method": "document-level blake2b hash, 2% validation",
        "train_documents": train_docs,
        "validation_documents": val_docs,
        "train_tokens": train_tokens,
        "validation_tokens": val_tokens,
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare BPE token files")
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.corpus, args.tokenizer, args.output_dir)


if __name__ == "__main__":
    main()
