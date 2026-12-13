# Architecture

Tia AI contains a decoder-only Transformer language model initialized from random weights, a local training pipeline, and a FastAPI generation endpoint.

## Runtime overview

```text
Tia app / local client
        |
        v
FastAPI: POST /api/generate
        |
        v
ModelRuntime (lazy checkpoint loading + request lock)
        |
        v
TiaGPT decoder-only Transformer
        ^
        |
Local checkpoint produced by the training pipeline
        ^
        |
UTF-8 corpus -> byte tokenizer -> next-token training
```

## Language model

The model uses token and position embeddings, pre-normalized causal Transformer blocks, multi-head self-attention, GELU feed-forward layers, a final layer normalization, and a tied output embedding. The default tiny configuration has 4 layers, 4 attention heads, width 128, context length 128, and 840,832 trainable parameters.

The byte tokenizer reserves IDs 0, 1, and 2 for PAD, BOS, and EOS. UTF-8 byte values map to IDs 3 through 258. No pretrained tokenizer or weights are loaded.

## Training

The corpus preparation tool streams UTF-8 text files into a memory-mapped uint16 token file. Training predicts the next token using cross entropy and AdamW, applies gradient clipping, evaluates on a held-out tail split, and writes atomic checkpoints containing model and optimizer state.

## API

The API loads checkpoints/latest.pt lazily on the first generation request. Set TIA_AI_CHECKPOINT and TIA_AI_MODEL_DEVICE to override the default location and device. Until a trained checkpoint exists, POST /api/generate returns HTTP 503.

## Safety and deployment

This is a local development API. Do not expose it publicly until authentication, rate limiting, request quotas, audit-safe logging, and per-user authorization are implemented. Keep corpora, checkpoints, and credentials out of Git.