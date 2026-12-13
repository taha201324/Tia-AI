"""A deterministic UTF-8 byte tokenizer; no pretrained vocabulary is used."""

from __future__ import annotations

PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
BYTE_OFFSET = 3
VOCAB_SIZE = 259


class ByteTokenizer:
    """Encode Unicode as UTF-8 bytes plus three reserved token IDs."""

    vocab_size = VOCAB_SIZE
    pad_id = PAD_ID
    bos_id = BOS_ID
    eos_id = EOS_ID

    def encode(self, text: str, *, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        if not isinstance(text, str):
            raise TypeError("text must be str")
        tokens = [byte + BYTE_OFFSET for byte in text.encode("utf-8")]
        if add_bos:
            tokens.insert(0, BOS_ID)
        if add_eos:
            tokens.append(EOS_ID)
        return tokens

    def decode(self, tokens: list[int] | tuple[int, ...]) -> str:
        raw = bytearray()
        for token in tokens:
            value = int(token)
            if BYTE_OFFSET <= value < VOCAB_SIZE:
                raw.append(value - BYTE_OFFSET)
        return raw.decode("utf-8", errors="replace")
