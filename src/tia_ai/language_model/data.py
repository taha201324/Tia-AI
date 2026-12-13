"""Memory-mapped corpus access and random next-token batches."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch


class TokenCorpus:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(f"Token corpus not found: {self.path}")
        if self.path.stat().st_size % np.dtype(np.uint16).itemsize:
            raise ValueError("Corpus file is corrupt: uint16 token stream has an odd byte size")
        self.tokens = np.memmap(self.path, dtype=np.uint16, mode="r")
        if self.tokens.size < 10:
            raise ValueError("Corpus needs at least 10 tokens")

    def split(self, train_fraction: float = 0.9) -> tuple[int, int]:
        if not 0.5 < train_fraction < 1.0:
            raise ValueError("train_fraction must be between 0.5 and 1.0")
        boundary = int(self.tokens.size * train_fraction)
        return boundary, int(self.tokens.size)

    def batch(
        self,
        *,
        batch_size: int,
        sequence_length: int,
        device: torch.device,
        split: str = "train",
        train_fraction: float = 0.9,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        boundary, total = self.split(train_fraction)
        low, high = (0, boundary) if split == "train" else (boundary, total)
        max_start = high - sequence_length - 1
        if max_start <= low:
            raise ValueError(
                f"Not enough tokens in {split} split for sequence_length={sequence_length}"
            )
        starts = np.random.randint(low, max_start + 1, size=batch_size)
        rows = np.stack(
            [self.tokens[start : start + sequence_length + 1] for start in starts]
        ).astype(np.int64)
        batch = torch.from_numpy(rows).to(device=device, dtype=torch.long)
        return batch[:, :-1], batch[:, 1:]
