from tia_ai.language_model.tokenizer import BOS_ID, EOS_ID, VOCAB_SIZE, ByteTokenizer


def test_persian_round_trip():
    text = "سلام تیا! Python 🚀"
    tokenizer = ByteTokenizer()
    assert tokenizer.decode(tokenizer.encode(text)) == text


def test_special_tokens_are_reserved():
    tokenizer = ByteTokenizer()
    tokens = tokenizer.encode("hi", add_bos=True, add_eos=True)
    assert tokens[0] == BOS_ID
    assert tokens[-1] == EOS_ID
    assert max(tokens) < VOCAB_SIZE


def test_invalid_utf8_decodes_safely():
    tokenizer = ByteTokenizer()
    assert "�" in tokenizer.decode([3 + 0xFF])
