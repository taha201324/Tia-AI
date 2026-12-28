<div align="center">
  <img src="assets/tia-ai-banner.svg" alt="Tia AI" width="100%" />
  <h1>Tia AI</h1>
  <p><strong>A Persian-first language model built and trained from random initialization.</strong></p>
  <p>Python · PyTorch · Decoder-only Transformer · FastAPI</p>
</div>

Tia AI is the model project for the Tia ecosystem. Its core is a small, inspectable GPT-style model whose parameters are initialized randomly and learned from the corpus you supply. **It does not wrap Ollama, download a pretrained model, or reuse third-party model weights.**

> **Reality check:** this is a working from-scratch research baseline, not a ChatGPT-level model. Good language ability requires a large, diverse, legally usable corpus and substantial training. The included sample corpus only demonstrates the pipeline.

## Implemented

- Decoder-only Transformer with causal multi-head self-attention and tied token embeddings.
- Deterministic UTF-8 byte tokenizer, compatible with Persian, English, punctuation and emoji.
- Streaming corpus preparation to a memory-mapped token file.
- Training from random initialization with AdamW, gradient clipping and validation loss.
- Atomic checkpoints with optimizer state and training-resume support.
- Text generation and interactive terminal chat.
- FastAPI endpoint backed by a locally trained checkpoint.
- Unit tests and GitHub Actions CI.

## Architecture

```text
UTF-8 text -> byte tokenizer -> token + position embeddings
           -> causal Transformer blocks -> language-model head
           -> next-byte prediction
```

| Configuration | Layers | Heads | Width | Context | Approx. parameters |
|---|---:|---:|---:|---:|---:|
| tiny | 4 | 4 | 128 | 128 | 840,832 |
| base | 6 | 6 | 192 | 256 | about 2.7M |
| 1b | 26 | 28 | 1792 | 512 | 1,003,718,912 |

Byte tokenization avoids a downloaded vocabulary but creates longer sequences than subword tokenizers. Start with **tiny** on CPU; **base** needs more memory and time.

## Requirements

- Python 3.11+
- PyTorch 2.1+
- NumPy 1.24+
- FastAPI and Uvicorn for the local HTTP API

## Install (Windows PowerShell)

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[dev]"
```

## 1. Prepare training data

Place UTF-8 text files with .txt, .md, .csv, or .json extensions in data/raw/. The folder is git-ignored to avoid accidentally publishing a private corpus.

```powershell
python -m tia_ai.language_model.prepare_data --source data/raw --output data/processed/corpus.bin
```

To try the pipeline with the tiny sample corpus:

```powershell
python -m tia_ai.language_model.prepare_data --source examples --output data/processed/corpus.bin
```

Only train on content you have permission to use. Remove private information and secrets before preparing data. Do not commit datasets or checkpoints to GitHub.

## 2. Train the model from zero

```powershell
python -m tia_ai.language_model.train --steps 1000 --batch-size 8 --sequence-length 128 --device auto
```

The first run initializes all trainable model weights randomly. The checkpoint is saved to checkpoints/latest.pt.

For a quick pipeline smoke test:

```powershell
python -m tia_ai.language_model.train --steps 5 --batch-size 2 --sequence-length 32 --eval-interval 5 --log-interval 1
```

Resume training to a final target step:

```powershell
python -m tia_ai.language_model.train --steps 2000 --resume
```

Choose the larger architecture with --config configs/base.json. The steps argument is the final target step, not an additional number of steps. A tiny corpus will produce weak, repetitive output; use a larger quality corpus for meaningful experiments.

## 3. Train the 1B configuration through GitHub Actions

The repository includes `configs/1b.json` and a manual workflow at **Actions → Train Tia AI 1B**. It verifies the architecture size without allocating the model on the hosted runner.

Actual training is deliberately gated behind a self-hosted CUDA runner labelled `tia-ai-24gb-gpu`. Standard GitHub-hosted runners and GitHub's documented 16 GB Tesla T4 GPU runner do not have enough memory for this 1B AdamW training setup. The training workflow requires at least 24 GiB VRAM, BF16 support and a prepared corpus at `/srv/tia-ai/data/processed/corpus.bin`; 48 GiB+ VRAM is recommended. The default `run_training` input is false.

See [docs/training-1b.md](docs/training-1b.md) for the hardware estimate, runner setup, dataset preparation and checkpoint location. The workflow does not commit multi-gigabyte weights to Git.

## 3. Generate text or chat

```powershell
python -m tia_ai.language_model.generate --prompt "سلام، من تیا هستم" --max-new-tokens 120
python -m tia_ai.language_model.chat
```

## 4. Run the HTTP API

After training creates checkpoints/latest.pt:

```powershell
uvicorn tia_ai.main:app --reload
```

Open http://127.0.0.1:8000/docs. The generation endpoint is POST /api/generate:

```json
{
  "prompt": "سلام، هوش مصنوعی چیست؟",
  "max_new_tokens": 120,
  "temperature": 0.8,
  "top_k": 40
}
```

Before a checkpoint exists, the endpoint deliberately returns HTTP 503 rather than pretending to generate an AI answer. Configure TIA_AI_CHECKPOINT and TIA_AI_MODEL_DEVICE through environment variables when needed. Keep this development API bound to localhost until authentication and rate limiting are added.

## Tests

```powershell
python -m pytest -q
ruff check .
```

## API and agent integrations

The optional API layer can serve the Persian BPE checkpoint directly and expose web search and voice tools through configured providers. See [docs/agent-tools.md](docs/agent-tools.md) and [skills/tia-ai/SKILL.md](skills/tia-ai/SKILL.md) for setup and agent usage. The BPE endpoint requires the matching checkpoint and tokenizer; it does not silently fall back to another model. External search and speech providers require their own server-side credentials.

## Current limitations and roadmap

This version implements the model, training loop, checkpointing, generation, and a local API. Optional BPE inference, web search, and voice routes are available when configured. It does not yet include instruction tuning, RAG, image understanding, a browser UI, multi-user accounts, or full production deployment hardening.

- [x] Randomly initialized decoder-only Transformer
- [x] Persian-compatible byte tokenizer
- [x] Streaming data preparation
- [x] Training, validation, checkpoints and resume
- [x] Generation and terminal chat
- [x] Local HTTP generation API
- [x] Unit tests and CI
- [ ] Larger licensed Persian corpus and evaluation benchmarks
- [ ] Instruction tuning
- [ ] Retrieval-augmented generation
- [ ] Web chat interface and Tia app integration
- [ ] Authentication, rate limiting and production hardening

See docs/DESIGN.md, CONTRIBUTING.md and SECURITY.md.

## License

MIT. See LICENSE.