# Model design

Tia AI contains a decoder-only Transformer language model that starts from randomly initialized parameters. It does not import, download, or load a pretrained model.

## Tokenization

The built-in tokenizer maps UTF-8 bytes to IDs 3..258. IDs 0, 1, and 2 are reserved for padding, beginning-of-sequence, and end-of-sequence. This makes Persian and all other Unicode text representable without training or downloading a vocabulary. The trade-off is longer sequences than a learned subword tokenizer.

## Architecture

Token and position embeddings feed pre-normalized Transformer blocks. Each block contains causal multi-head self-attention and a GELU MLP. A final layer normalization and tied token-embedding output head produce logits over the byte vocabulary.

## Training objective

The model is autoregressive. Given tokens x[0:t], it predicts x[t+1] at every position. Training uses next-token cross entropy, AdamW, gradient clipping, a held-out validation split, and atomic checkpoints. Checkpoints include the configuration and optimizer state so training can resume.

## Data

The preparation tool streams UTF-8 files into a memory-mapped uint16 token file. Users are responsible for ensuring that their data is licensed for training and does not contain secrets or personal data.

## Scope

The tiny model is an educational baseline, not a production-scale assistant. Language quality depends on corpus quality and size, training steps, parameter count, and compute. The HTTP generation endpoint remains unavailable until a checkpoint is trained.
