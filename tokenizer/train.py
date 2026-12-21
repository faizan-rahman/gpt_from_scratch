
import argparse
import time
import urllib.request

from pathlib import Path

from tokenizer import (
    BPETokenizer,
    save_tokenizer,
    load_tokenizer
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"

DATASET_PATH = DATA_DIR / "shakespeare.txt"

TOKENIZER_PATH = (
    PROJECT_ROOT / "tokenizer" / "tokenizer.json"
)

DATASET_URL = (
    "https://raw.githubusercontent.com/"
    "karpathy/char-rnn/master/data/"
    "tinyshakespeare/input.txt"
)


def download_dataset():

    DATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    if not DATASET_PATH.exists():

        print("Downloading Tiny Shakespeare...")

        urllib.request.urlretrieve(
            DATASET_URL,
            DATASET_PATH
        )

        print("Download complete.")

    else:

        print("Dataset already exists.")


def load_dataset():

    return DATASET_PATH.read_text(
        encoding="utf-8"
    )


def split_dataset(text, train_ratio=0.9):

    split_index = int(
        len(text) * train_ratio
    )

    return (
        text[:split_index],
        text[split_index:]
    )


def evaluate_tokenizer(tokenizer, text):

    start = time.perf_counter()

    ids = tokenizer.encode(text)

    elapsed = time.perf_counter() - start

    decoded = tokenizer.decode(ids)

    assert decoded == text

    num_bytes = len(text.encode("utf-8"))

    num_tokens = len(ids)

    compression = (
        num_bytes / num_tokens
        if num_tokens else 0.0
    )

    print("\nValidation Results")

    print("Original bytes:", num_bytes)

    print("Encoded tokens:", num_tokens)

    print(f"Bytes per token: {compression:.2f}")

    print(f"Encoding time: {elapsed:.4f} seconds")

    print("Round-trip test: PASSED")


def main(args):

    download_dataset()

    text = load_dataset()

    train_text, val_text = split_dataset(text)

    print("Total characters:", len(text))

    print("Training characters:", len(train_text))

    print("Validation characters:", len(val_text))

    train_text = train_text[:args.max_chars]

    print(
        "Tokenizer training characters:",
        len(train_text)
    )

    tokenizer = BPETokenizer()

    print("\nTraining tokenizer...")

    start = time.perf_counter()

    tokenizer.train(
        train_text,
        vocab_size=args.vocab_size,
        verbose=args.verbose
    )

    elapsed = time.perf_counter() - start

    print(f"Training time: {elapsed:.2f} seconds")

    print("Vocabulary size:", tokenizer.vocab_size)

    print("Learned merges:", len(tokenizer.merges))

    print("BOS ID:", tokenizer.bos_id)

    print("EOS ID:", tokenizer.eos_id)

    print(
        "Model vocabulary size:",
        tokenizer.model_vocab_size
    )

    evaluate_tokenizer(
        tokenizer,
        val_text[:10_000]
    )

    save_tokenizer(
        tokenizer,
        TOKENIZER_PATH
    )

    print("\nTokenizer saved to:", TOKENIZER_PATH)

    loaded = load_tokenizer(TOKENIZER_PATH)

    assert loaded.merges == tokenizer.merges

    assert loaded.vocab == tokenizer.vocab

    sample = "To be, or not to be."

    assert loaded.encode(sample) == (
        tokenizer.encode(sample)
    )

    print("Serialization test: PASSED")

    ids = loaded.encode_document(sample)

    print("\nOriginal:", sample)

    print("Token IDs:", ids)

    print(
        "Decoded:",
        loaded.decode_document(ids)
    )


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Train a byte-level BPE tokenizer."
    )

    parser.add_argument(
        "--vocab-size",
        type=int,
        default=512
    )

    parser.add_argument(
        "--max-chars",
        type=int,
        default=100_000
    )

    parser.add_argument(
        "--verbose",
        action="store_true"
    )

    args = parser.parse_args()

    if args.vocab_size < 256:

        parser.error(
            "--vocab-size must be at least 256"
        )

    if args.max_chars <= 0:

        parser.error(
            "--max-chars must be positive"
        )

    main(args)
