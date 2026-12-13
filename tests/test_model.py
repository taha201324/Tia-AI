import torch

from tia_ai.language_model.model import TiaGPT
from tia_ai.language_model.model_config import ModelConfig


def small_config():
    return ModelConfig(block_size=32, n_layer=2, n_head=2, n_embd=32, dropout=0.0)


def test_forward_and_loss():
    model = TiaGPT(small_config())
    inputs = torch.randint(0, 259, (2, 16))
    logits, loss = model(inputs, inputs)
    assert logits.shape == (2, 16, 259)
    assert loss is not None and torch.isfinite(loss)


def test_generate_extends_sequence():
    model = TiaGPT(small_config())
    inputs = torch.tensor([[1, 10, 11]])
    output = model.generate(inputs, max_new_tokens=4, top_k=5, eos_id=-1)
    assert output.shape == (1, 7)


def test_parameter_count_is_small():
    model = TiaGPT(small_config())
    assert 0 < model.parameter_count() < 1_000_000


def test_checkpoint_round_trip(tmp_path):
    from tia_ai.language_model.checkpoint import load_checkpoint, save_checkpoint

    model = TiaGPT(small_config())
    checkpoint = tmp_path / "model.pt"
    save_checkpoint(checkpoint, model, step=7)
    restored, payload = load_checkpoint(checkpoint)
    assert restored.config == model.config
    assert payload["step"] == 7
    for name, value in model.state_dict().items():
        assert torch.equal(value, restored.state_dict()[name])



def test_activation_checkpointing_forward_and_backward():
    model = TiaGPT(small_config())
    model.gradient_checkpointing = True
    inputs = torch.randint(0, 259, (2, 16))
    _, loss = model(inputs, inputs)
    assert loss is not None
    loss.backward()
    assert model.token_embedding.weight.grad is not None
