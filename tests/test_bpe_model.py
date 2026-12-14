import torch

from tia_ai.language_model.bpe_model import BPEModelConfig, BPETiaGPT


def test_bpe_model_forward_and_parameter_count():
    config = BPEModelConfig(
        vocab_size=512,
        block_size=32,
        n_layer=1,
        n_head=2,
        n_embd=16,
        dropout=0.0,
    )
    model = BPETiaGPT(config)
    x = torch.randint(0, config.vocab_size, (2, 16))
    logits, loss = model(x, x)
    assert logits.shape == (2, 16, config.vocab_size)
    assert loss is not None
    assert torch.isfinite(loss)
    assert model.parameter_count() > 0
