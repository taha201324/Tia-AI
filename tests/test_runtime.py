from tia_ai.language_model.checkpoint import save_checkpoint
from tia_ai.language_model.model import TiaGPT
from tia_ai.language_model.model_config import ModelConfig
from tia_ai.language_model.runtime import ModelRuntime


def test_runtime_generates_from_a_trained_checkpoint(tmp_path):
    model = TiaGPT(
        ModelConfig(block_size=32, n_layer=1, n_head=1, n_embd=16, dropout=0.0)
    )
    checkpoint = tmp_path / "trained.pt"
    save_checkpoint(checkpoint, model, step=1)
    runtime = ModelRuntime(checkpoint, device="cpu")
    completion = runtime.generate("سلام", max_new_tokens=2, top_k=4)
    assert isinstance(completion, str)
