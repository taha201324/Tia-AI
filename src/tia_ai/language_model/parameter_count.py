"""Count parameters from a model config without allocating the model."""

from __future__ import annotations

import argparse
from pathlib import Path

from .model_config import ModelConfig

GIB = 1024**3


def count_parameters(config: ModelConfig) -> int:
    """Return exact parameters for the current TiaGPT module definitions.

    Each block has 12*d*d matrix parameters and 9*d bias/norm parameters.
    The output head shares the token embedding weights.
    """
    width = config.n_embd
    block_parameters = 12 * width * width + 9 * width
    embeddings = (config.vocab_size + config.block_size) * width
    final_norm = 2 * width
    return config.n_layer * block_parameters + embeddings + final_norm


def adamw_fp32_floor_gib(parameters: int) -> float:
    """Lower bound for FP32 weights, gradients and Adam first/second moments."""
    return parameters * 16 / GIB


def main() -> None:
    parser = argparse.ArgumentParser(description="Count TiaGPT parameters without model allocation")
    parser.add_argument("--config", type=Path, default=Path("configs/tiny.json"))
    args = parser.parse_args()
    config = ModelConfig.from_json(args.config)
    parameters = count_parameters(config)
    print(f"config={args.config}")
    print(f"parameters={parameters:,}")
    print(f"fp32_adamw_floor_gib={adamw_fp32_floor_gib(parameters):.2f}")
    print("memory note=excludes activations, CUDA workspaces, fragmentation and data buffers")


if __name__ == "__main__":
    main()
