import hashlib
import json

from tokenizers import Tokenizer

from tia_ai.language_model.bpe_prepare import prepare
from tia_ai.language_model.bpe_tokenizer import train_tokenizer


def test_bpe_tokenizer_and_document_split(tmp_path):
    corpus = tmp_path / "mini_corpus.jsonl"
    tokenizer_path = tmp_path / "tokenizer.json"
    output_dir = tmp_path / "tokens"

    train_docs = 0
    val_docs = 0
    rows = []
    candidate = 0

    while train_docs < 120 or val_docs < 20:
        text = (
            f"مقاله شماره {candidate} درباره دانش، فناوری و زندگی روزمره. "
            + (
                "دانشگاه کتابخانه آزمایشگاه پژوهش آموزش فناوری رایانه "
                "زبان فارسی تاریخ طبیعت جامعه فرهنگ و علم. "
                * 100
            )
        )
        digest = hashlib.blake2b(text.encode("utf-8"), digest_size=2).digest()
        is_val = int.from_bytes(digest, "little") % 100 < 2
        if is_val and val_docs < 20:
            rows.append({"text": text})
            val_docs += 1
        elif not is_val and train_docs < 120:
            rows.append({"text": text})
            train_docs += 1
        candidate += 1
        assert candidate < 10000

    with corpus.open("w", encoding="utf-8") as target:
        for row in rows:
            target.write(json.dumps(row, ensure_ascii=False) + "\n")

    train_tokenizer(corpus, tokenizer_path, vocab_size=512, min_frequency=1)
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    sample = "سلام، این یک آزمایش فارسی است."
    assert tokenizer.decode(tokenizer.encode(sample).ids) == sample
    assert tokenizer.token_to_id("<|eos|>") is not None

    prepare(corpus, tokenizer_path, output_dir)
    manifest = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["train_documents"] == 120
    assert manifest["validation_documents"] == 20
    assert manifest["train_tokens"] > 10_000
    assert manifest["validation_tokens"] > 1_000
    assert (output_dir / "train.bin").stat().st_size % 2 == 0
    assert (output_dir / "val.bin").stat().st_size % 2 == 0
