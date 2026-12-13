from tia_ai.language_model.model_config import ModelConfig
from tia_ai.language_model.parameter_count import adamw_fp32_floor_gib, count_parameters


def test_one_billion_config_is_over_one_billion_parameters():
    config = ModelConfig.from_json("configs/1b.json")
    assert count_parameters(config) == 1_003_718_912
    assert count_parameters(config) >= 1_000_000_000


def test_one_billion_model_has_large_optimizer_memory_floor():
    config = ModelConfig.from_json("configs/1b.json")
    assert adamw_fp32_floor_gib(count_parameters(config)) > 14.0


def test_one_billion_training_refuses_cpu_before_model_allocation():
    import pytest
    import torch

    from tia_ai.language_model.train import check_large_model_hardware

    config = ModelConfig.from_json("configs/1b.json")
    with pytest.raises(RuntimeError, match="requires a CUDA GPU"):
        check_large_model_hardware(config, torch.device("cpu"), "bf16")
