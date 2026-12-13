"""Convert local text files into a compact uint16 token stream."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from .tokenizer import BYTE_OFFSET, EOS_ID

DEFAULT_EXTENSIONS = {".txt", ".md", ".csv", ".json"}


def prepare(
    source_dir: Path, output_file: Path, extensions: set[str] | None = None
) -> tuple[int, int]:
    extensions = extensions or DEFAULT_EXTENSIONS
    files = sorted(
        path
        for path in source_dir.rglob("*")
        if path.is_file()
        and path.name.lower() != "readme.md"
        and not path.name.startswith(".")
        and path.suffix.lower() in extensions
    )
    files = [path for path in files if path.resolve() != output_file.resolve()]
    if not files:
        raise FileNotFoundError(f"No supported text files found under {source_dir}")
    output_file.parent.mkdir(parents=True, exist_ok=True)
    token_count = 0
    byte_count = 0
    with output_file.open("wb") as destination:
        for path in files:
            with path.open("rb") as source:
                while chunk := source.read(1024 * 1024):
                    ids = np.frombuffer(chunk, dtype=np.uint8).astype(np.uint16) + BYTE_OFFSET
                    ids.tofile(destination)
                    token_count += int(ids.size)
                    byte_count += len(chunk)
            np.asarray([EOS_ID], dtype=np.uint16).tofile(destination)
            token_count += 1
    if token_count < 2:
        output_file.unlink(missing_ok=True)
        raise ValueError("The corpus is too small; add more text before training")
    return token_count, byte_count


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare a text corpus for Tia AI")
    parser.add_argument("--source", type=Path, default=Path("data/raw"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/corpus.bin"))
    parser.add_argument("--extensions", default=".txt,.md,.csv,.json")
    args = parser.parse_args()
    extensions = {suffix.strip().lower() for suffix in args.extensions.split(",") if suffix.strip()}
    try:
        tokens, byte_count = prepare(args.source, args.output, extensions)
    except (OSError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(1) from error
    print(f"Prepared {tokens:,} tokens from {byte_count:,} UTF-8 bytes -> {args.output}")


if __name__ == "__main__":
    main()
