import argparse
import time
import urllib.request

from pathlib import Path

from tokenizer.bpe import (
    BPETokenizer,
    save_tokenizer,
    load_tokenizer
)


# Project directory paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"

TOKENIZER_DIR = PROJECT_ROOT / "tokenizer"

DATASET_PATH = DATA_DIR / "shakespeare.txt"

TOKENIZER_PATH = TOKENIZER_DIR / "tokenizer.json"


DATASET_URL = (
    "https://raw.githubusercontent.com/"
    "karpathy/char-rnn/master/data/"
    "tinyshakespeare/input.txt"
)


def download_dataset():
    """Download Tiny Shakespeare if it does not exist."""

    DATA_DIR.mkdir(parents=True, exist_ok=True)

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
    """Read the raw text dataset."""

    with open(
        DATASET_PATH,
        "r",
        encoding="utf-8"
    ) as f:

        text = f.read()

    return text


def split_dataset(text, train_ratio=0.9):
    """Split raw text before tokenizer training."""

    split_index = int(
        len(text) * train_ratio
    )

    train_text = text[:split_index]

    val_text = text[split_index:]

    return train_text, val_text


def evaluate_tokenizer(tokenizer, text):
    """Measure compression and encoding performance."""

    start = time.perf_counter()

    ids = tokenizer.encode(text)

    elapsed = time.perf_counter() - start

    decoded = tokenizer.decode(ids)

    assert decoded == text, (
        "Round-trip correctness test failed."
    )

    num_bytes = len(text.encode("utf-8"))

    num_tokens = len(ids)

    compression_ratio = (
        num_bytes / num_tokens
        if num_tokens else 0.0
    )

    print("\nValidation Results")
    print("-" * 40)

    print("Original bytes:", num_bytes)

    print("Encoded tokens:", num_tokens)

    print(
        f"Compression ratio: "
        f"{compression_ratio:.2f}x"
    )

    print(
        f"Encoding time: "
        f"{elapsed:.4f} seconds"
    )

    print(
        f"Encoding throughput: "
        f"{num_tokens / max(elapsed, 1e-12):,.2f} "
        f"tokens/sec"
    )

    print("Round-trip test: PASSED")


def main(args):

    # 1. Download the dataset
    download_dataset()

    # 2. Load raw text
    text = load_dataset()

    print("Total characters:", len(text))

    # 3. Split training and validation data
    train_text, val_text = split_dataset(text)

    print("Training characters:", len(train_text))
    print("Validation characters:", len(val_text))

    # 4. Select tokenizer training subset
    if args.max_chars is not None:
        train_text = train_text[:args.max_chars]

    print(
        "Tokenizer training characters:",
        len(train_text)
    )

    # 5. Initialize tokenizer
    tokenizer = BPETokenizer()

    # 6. Train tokenizer
    print("\nTraining tokenizer...")

    start = time.perf_counter()

    tokenizer.train(
        train_text,
        vocab_size=args.vocab_size,
        verbose=args.verbose
    )

    elapsed = time.perf_counter() - start

    print("\nTraining complete!")

    print(
        f"Training time: "
        f"{elapsed:.2f} seconds"
    )

    print(
        "Base vocabulary size:",
        tokenizer.vocab_size
    )

    print(
        "Learned merges:",
        len(tokenizer.merges)
    )

    print("BOS ID:", tokenizer.bos_id)

    print("EOS ID:", tokenizer.eos_id)

    print(
        "Model vocabulary size:",
        tokenizer.model_vocab_size
    )

    # 7. Evaluate on held-out validation text
    evaluate_tokenizer(
        tokenizer,
        val_text[:10_000]
    )

    # 8. Save tokenizer
    save_tokenizer(
        tokenizer,
        TOKENIZER_PATH
    )

    print(
        f"\nTokenizer saved to: "
        f"{TOKENIZER_PATH}"
    )

    # 9. Reload and verify tokenizer
    loaded_tokenizer = load_tokenizer(
        TOKENIZER_PATH
    )

    test_text = "To be, or not to be."

    assert tokenizer.encode(test_text) == (
        loaded_tokenizer.encode(test_text)
    )

    assert tokenizer.vocab == (
        loaded_tokenizer.vocab
    )

    assert tokenizer.merges == (
        loaded_tokenizer.merges
    )

    print("Serialization test: PASSED")

    # 10. Demonstrate tokenization
    ids = loaded_tokenizer.encode_document(
        test_text
    )

    print("\nExample")
    print("-" * 40)

    print("Original:", test_text)

    print("Token IDs:", ids)

    print(
        "Decoded:",
        loaded_tokenizer.decode_document(ids)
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
        parser.error("--vocab-size must be at least 256")

    if args.max_chars <= 0:
        parser.error("--max-chars must be positive")

    main(args)
