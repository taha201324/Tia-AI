import pytest
import torch

from tia_ai.language_model.data import TokenCorpus
from tia_ai.language_model.prepare_data import prepare


def test_prepare_and_load_corpus(tmp_path):
    source = tmp_path / "raw"
    source.mkdir()
    (source / "one.txt").write_text("سلام تیا " * 20, encoding="utf-8")
    output = tmp_path / "tokens.bin"
    token_count, byte_count = prepare(source, output)
    assert token_count > byte_count
    corpus = TokenCorpus(output)
    x, y = corpus.batch(
        batch_size=2,
        sequence_length=8,
        device=torch.device("cpu"),
        split="train",
    )
    assert x.shape == y.shape == (2, 8)
    assert x.dtype == y.dtype == torch.long


def test_empty_source_fails(tmp_path):
    source = tmp_path / "empty"
    source.mkdir()
    with pytest.raises(FileNotFoundError):
        prepare(source, tmp_path / "out.bin")


def test_readme_is_not_added_to_training_data(tmp_path):
    source = tmp_path / "raw"
    source.mkdir()
    (source / "README.md").write_text(
        "This is folder guidance, not a training document.", encoding="utf-8"
    )
    with pytest.raises(FileNotFoundError):
        prepare(source, tmp_path / "tokens.bin")
