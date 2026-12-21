
import random
import pytest

from tokenizer import (
    BPETokenizer,
    save_tokenizer,
    load_tokenizer
)


@pytest.fixture
def tokenizer():

    tok = BPETokenizer()

    text = (
        "To be, or not to be. "
        "That is the question. "
        "Machine learning is fascinating. "
    ) * 100

    tok.train(
        text,
        vocab_size=300
    )

    return tok


def test_initial_vocabulary():

    tok = BPETokenizer()

    assert tok.vocab_size == 256

    assert tok.vocab[97] == b"a"

    assert tok.vocab[255] == bytes([255])


def test_pair_counting():

    ids = [1, 2, 1, 2, 1]

    stats = BPETokenizer.get_stats(ids)

    assert stats == {
        (1, 2): 2,
        (2, 1): 2
    }


def test_merge():

    ids = [1, 2, 1, 2, 3]

    result = BPETokenizer.merge(
        ids,
        pair=(1, 2),
        new_id=256
    )

    assert result == [256, 256, 3]


def test_overlapping_merge():

    ids = [1, 1, 1]

    result = BPETokenizer.merge(
        ids,
        pair=(1, 1),
        new_id=256
    )

    assert result == [256, 1]


@pytest.mark.parametrize(
    "text",
    [
        "",
        "Hello world!",
        "Machine learning",
        "こんにちは",
        "你好",
        "안녕하세요",
        "Hello 🌍",
        "café",
        "   ",
        "\n\t\n",
        "def hello():\n    return 42"
    ]
)
def test_roundtrip(tokenizer, text):

    ids = tokenizer.encode(text)

    decoded = tokenizer.decode(ids)

    assert decoded == text


def test_deterministic_encoding(tokenizer):

    text = "To be, or not to be."

    assert tokenizer.encode(text) == (
        tokenizer.encode(text)
    )


def test_valid_token_ids(tokenizer):

    ids = tokenizer.encode(
        "Hello world!"
    )

    assert all(
        0 <= idx < tokenizer.vocab_size
        for idx in ids
    )


def test_special_tokens(tokenizer):

    text = "Hello world!"

    ids = tokenizer.encode_document(text)

    assert ids[0] == tokenizer.bos_id

    assert ids[-1] == tokenizer.eos_id

    assert tokenizer.model_vocab_size == (
        tokenizer.vocab_size + 2
    )

    assert tokenizer.decode_document(ids) == text


def test_serialization(tokenizer, tmp_path):

    path = tmp_path / "tokenizer.json"

    save_tokenizer(tokenizer, path)

    loaded = load_tokenizer(path)

    assert loaded.merges == tokenizer.merges

    assert loaded.vocab == tokenizer.vocab

    text = "Serialization test."

    assert loaded.encode(text) == (
        tokenizer.encode(text)
    )


def test_invalid_vocabulary_size():

    tok = BPETokenizer()

    with pytest.raises(ValueError):

        tok.train(
            "Hello",
            vocab_size=100
        )


def test_random_unicode_roundtrip(tokenizer):

    rng = random.Random(42)

    for _ in range(100):

        chars = []

        for _ in range(20):

            codepoint = rng.randint(
                0,
                0x10FFFF
            )

            # Exclude UTF-16 surrogate code points.
            while 0xD800 <= codepoint <= 0xDFFF:

                codepoint = rng.randint(
                    0,
                    0x10FFFF
                )

            chars.append(chr(codepoint))

        text = "".join(chars)

        ids = tokenizer.encode(text)

        assert tokenizer.decode(ids) == text


def test_learned_merge_is_used():

    tok = BPETokenizer()

    tok.train(
        "abababab",
        vocab_size=257
    )

    assert tok.merges[(97, 98)] == 256

    assert tok.encode("abab") == [256, 256]

    assert tok.decode([256, 256]) == "abab"


def test_retraining_resets_vocabulary():

    tok = BPETokenizer()

    tok.train("abababab", vocab_size=257)

    tok.train("cccccccc", vocab_size=257)

    assert (97, 98) not in tok.merges

    assert tok.merges[(99, 99)] == 256
