"""Checkpoint helpers."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch

from .model import TiaGPT
from .model_config import ModelConfig


def save_checkpoint(
    path: str | Path,
    model: TiaGPT,
    *,
    optimizer: torch.optim.Optimizer | None = None,
    step: int = 0,
    extra: dict[str, Any] | None = None,
) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "model_config": model.config.to_dict(),
        "model_state": model.state_dict(),
        "step": int(step),
        "extra": extra or {},
    }
    if optimizer is not None:
        payload["optimizer_state"] = optimizer.state_dict()
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, destination)


def load_checkpoint(
    path: str | Path, device: torch.device | str = "cpu"
) -> tuple[TiaGPT, dict[str, Any]]:
    try:
        payload = torch.load(Path(path), map_location=device, weights_only=True)
    except TypeError:
        payload = torch.load(Path(path), map_location=device)
    if (
        not isinstance(payload, dict)
        or "model_config" not in payload
        or "model_state" not in payload
    ):
        raise ValueError("Invalid Tia AI checkpoint")
    config = ModelConfig.from_dict(payload["model_config"])
    model = TiaGPT(config).to(device)
    model.load_state_dict(payload["model_state"])
    return model, payload
