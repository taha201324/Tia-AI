"""Thread-safe lazy inference runtime for BPE Tia checkpoints."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import torch

from .bpe_model import BPEModelConfig, BPETiaGPT


class BPEModelRuntime:
    """Load a BPE model/tokenizer once and reload them when either file changes."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        tokenizer_path: str | Path,
        device: str = "auto",
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self.tokenizer_path = Path(tokenizer_path)
        if device == "auto":
            self.device = torch.device(
                "cuda" if torch.cuda.is_available() else "cpu"
            )
        else:
            self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available in this PyTorch installation")

        self._model: BPETiaGPT | None = None
        self._tokenizer: Any | None = None
        self._eos_id: int | None = None
        self._bos_id: int | None = None
        self._loaded_signature: tuple[int, int, int, int] | None = None
        self._lock = threading.Lock()

    def _load(self) -> tuple[BPETiaGPT, Any]:
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(
                f"BPE checkpoint not found at {self.checkpoint_path}."
            )
        if not self.tokenizer_path.is_file():
            raise FileNotFoundError(
                f"BPE tokenizer not found at {self.tokenizer_path}."
            )

        checkpoint_stat = self.checkpoint_path.stat()
        tokenizer_stat = self.tokenizer_path.stat()
        signature = (
            checkpoint_stat.st_mtime_ns,
            checkpoint_stat.st_size,
            tokenizer_stat.st_mtime_ns,
            tokenizer_stat.st_size,
        )
        if (
            self._model is not None
            and self._tokenizer is not None
            and signature == self._loaded_signature
        ):
            return self._model, self._tokenizer

        try:
            from tokenizers import Tokenizer
        except ImportError as error:
            raise RuntimeError(
                'BPE serving requires the optional dependency. Install with: pip install -e ".[bpe]"'
            ) from error

        payload = torch.load(
            self.checkpoint_path,
            map_location=self.device,
            weights_only=True,
        )
        config = BPEModelConfig.from_dict(payload["model_config"])
        tokenizer = Tokenizer.from_file(str(self.tokenizer_path))
        if tokenizer.get_vocab_size() != config.vocab_size:
            raise ValueError(
                "Tokenizer vocabulary size does not match the BPE checkpoint."
            )

        eos_id = tokenizer.token_to_id("<|eos|>")
        bos_id = tokenizer.token_to_id("<|bos|>")
        if eos_id is None:
            raise ValueError("BPE tokenizer is missing the <|eos|> token.")

        model = BPETiaGPT(config).to(self.device)
        model.load_state_dict(payload["model_state"])
        model.eval()

        self._model = model
        self._tokenizer = tokenizer
        self._eos_id = eos_id
        self._bos_id = bos_id
        self._loaded_signature = signature
        return model, tokenizer

    def generate(
        self,
        prompt: str,
        *,
        max_new_tokens: int = 128,
        temperature: float = 0.8,
        top_k: int = 50,
    ) -> str:
        """Generate only the continuation, not a decoded copy of the prompt."""
        if not prompt.strip():
            raise ValueError("prompt must not be empty")
        if not 1 <= max_new_tokens <= 512:
            raise ValueError("max_new_tokens must be between 1 and 512")
        if not 0.0 < temperature <= 2.0:
            raise ValueError("temperature must be greater than 0 and at most 2")
        if not 1 <= top_k <= 8192:
            raise ValueError("top_k must be between 1 and 8192")

        with self._lock:
            model, tokenizer = self._load()
            token_ids = tokenizer.encode(prompt).ids
            if not token_ids:
                if self._bos_id is None:
                    raise ValueError(
                        "Prompt produced no tokens and tokenizer has no BOS token."
                    )
                token_ids = [self._bos_id]

            token_ids = token_ids[-model.config.block_size:]
            prompt_length = len(token_ids)
            input_ids = torch.tensor(
                [token_ids], dtype=torch.long, device=self.device
            )
            output = model.generate(
                input_ids,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                eos_id=self._eos_id if self._eos_id is not None else -1,
            )
            continuation = output[0, prompt_length:].tolist()
            return tokenizer.decode(continuation, skip_special_tokens=True)
