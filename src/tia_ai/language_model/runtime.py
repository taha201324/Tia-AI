"""Thread-safe, lazy checkpoint loader used by the local HTTP API."""

from __future__ import annotations

import threading
from pathlib import Path

import torch

from .checkpoint import load_checkpoint
from .model import TiaGPT
from .tokenizer import ByteTokenizer, EOS_ID


class ModelRuntime:
    """Load a trained TiaGPT checkpoint on first use and cache it in memory."""

    def __init__(self, checkpoint_path: str | Path, device: str = "auto") -> None:
        self.checkpoint_path = Path(checkpoint_path)
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available in this PyTorch installation")
        self._model: TiaGPT | None = None
        self._checkpoint_mtime: int | None = None
        self._lock = threading.Lock()
        self._tokenizer = ByteTokenizer()

    def _get_model(self) -> TiaGPT:
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(
                f"Trained checkpoint not found at {self.checkpoint_path}. Train Tia AI first."
            )
        modified = self.checkpoint_path.stat().st_mtime_ns
        if self._model is None or modified != self._checkpoint_mtime:
            model, _ = load_checkpoint(self.checkpoint_path, self.device)
            model.eval()
            self._model = model
            self._checkpoint_mtime = modified
        return self._model

    def generate(
        self,
        prompt: str,
        *,
        max_new_tokens: int = 128,
        temperature: float = 0.8,
        top_k: int = 40,
    ) -> str:
        if not prompt.strip():
            raise ValueError("prompt must not be empty")
        with self._lock:
            model = self._get_model()
            encoded = self._tokenizer.encode(prompt)
            input_ids = torch.tensor([encoded], dtype=torch.long, device=self.device)
            output = model.generate(
                input_ids,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                eos_id=EOS_ID,
            )
            decoded = self._tokenizer.decode(output[0].tolist())
            return decoded[len(prompt):]
