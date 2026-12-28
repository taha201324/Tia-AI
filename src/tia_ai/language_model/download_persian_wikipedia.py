"""Resumably download the CC BY-SA Persian Wikipedia pretraining dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from datasets import load_dataset

DATASET_ID = "AIgenius1/persian-pretraining-dataset"


def complete_line_count(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open("r+b") as file:
        data_end = file.seek(0, 2)
        if data_end == 0:
            return 0
        file.seek(-1, 2)
        if file.read(1) != b"\n":
            position = data_end - 1
            while position >= 0:
                file.seek(position)
                if file.read(1) == b"\n":
                    file.truncate(position + 1)
                    break
                position -= 1
            else:
                file.truncate(0)
    with path.open("rb") as file:
        return sum(1 for _ in file)


def download(output: Path, max_articles: int = 0) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    completed = complete_line_count(output)
    print(f"Existing complete records: {completed:,}")

    dataset = load_dataset(DATASET_ID, split="train", streaming=True)
    if completed:
        dataset = dataset.skip(completed)

    written = completed
    mode = "a" if output.exists() else "w"
    with output.open(mode, encoding="utf-8") as target:
        for row in dataset:
            if max_articles and written >= max_articles:
                break
            text = row.get("text", "")
            if not isinstance(text, str):
                text = ""
            record = {
                "text": text,
                "title": row.get("title", ""),
                "topic": row.get("topic", ""),
                "article_url": row.get("article_url", ""),
            }
            target.write(json.dumps(record, ensure_ascii=False) + "\n")
            written += 1
            if written % 1000 == 0:
                target.flush()
                print(f"Downloaded {written:,} records", flush=True)

    print(f"Finished records: {written:,}")
    print(f"JSONL size: {output.stat().st_size / 1024**3:.2f} GiB")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-articles", type=int, default=0,
                        help="0 downloads the complete dataset")
    args = parser.parse_args()
    download(args.output, args.max_articles)


if __name__ == "__main__":
    main()
