
import argparse
import json
import platform
import statistics
import time

from pathlib import Path

from tokenizer import (
    BPETokenizer,
    load_tokenizer
)

from tokenizer.train import (
    download_dataset,
    load_dataset,
    split_dataset
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent

TOKENIZER_PATH = (
    PROJECT_ROOT / "tokenizer" / "tokenizer.json"
)

RESULTS_PATH = (
    PROJECT_ROOT
    / "experiments"
    / "03_tokenizer_benchmark_results.json"
)


def benchmark_tokenizer(
    tokenizer,
    text,
    iterations=5
):

    # Warm-up
    ids = tokenizer.encode(text)

    assert tokenizer.decode(ids) == text

    encode_times = []

    decode_times = []

    for _ in range(iterations):

        start = time.perf_counter()

        ids = tokenizer.encode(text)

        encode_times.append(
            time.perf_counter() - start
        )

        start = time.perf_counter()

        decoded = tokenizer.decode(ids)

        decode_times.append(
            time.perf_counter() - start
        )

        assert decoded == text

    encode_time = statistics.median(
        encode_times
    )

    decode_time = statistics.median(
        decode_times
    )

    num_bytes = len(
        text.encode("utf-8")
    )

    num_tokens = len(ids)

    return {
        "vocab_size": tokenizer.vocab_size,

        "input_bytes": num_bytes,

        "num_tokens": num_tokens,

        "bytes_per_token":
            num_bytes / num_tokens,

        "encode_time_ms":
            encode_time * 1000,

        "decode_time_ms":
            decode_time * 1000,

        "encode_tokens_per_second":
            num_tokens / encode_time,

        "decode_tokens_per_second":
            num_tokens / decode_time,

        "encode_bytes_per_second":
            num_bytes / encode_time,

        "decode_bytes_per_second":
            num_bytes / decode_time
    }


def vocabulary_experiment(
    train_text,
    val_text,
    vocab_sizes,
    iterations
):

    results = []

    for vocab_size in vocab_sizes:

        print(
            f"Benchmarking vocabulary size "
            f"{vocab_size}..."
        )

        tokenizer = BPETokenizer()

        start = time.perf_counter()

        tokenizer.train(
            train_text,
            vocab_size=vocab_size
        )

        train_time = (
            time.perf_counter() - start
        )

        result = benchmark_tokenizer(
            tokenizer,
            val_text,
            iterations=iterations
        )

        result["requested_vocab_size"] = (
            vocab_size
        )

        result["training_time_seconds"] = (
            train_time
        )

        results.append(result)

        print(
            json.dumps(result, indent=2)
        )

    return results


def main(args):

    download_dataset()

    text = load_dataset()

    train_text, val_text = split_dataset(text)

    train_text = train_text[:args.train_chars]

    val_text = val_text[:args.val_chars]

    tokenizer = load_tokenizer(
        TOKENIZER_PATH
    )

    baseline = benchmark_tokenizer(
        tokenizer,
        val_text,
        iterations=args.iterations
    )

    print("\nSaved tokenizer benchmark:")

    print(
        json.dumps(baseline, indent=2)
    )

    experiments = vocabulary_experiment(
        train_text,
        val_text,
        vocab_sizes=[256, 300, 400, 512, 768, 1024],
        iterations=args.iterations
    )

    results = {
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "processor": platform.processor()
        },

        "configuration": {
            "train_characters": len(train_text),
            "validation_characters": len(val_text),
            "iterations": args.iterations
        },

        "saved_tokenizer": baseline,

        "vocabulary_experiment": experiments
    }

    RESULTS_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        RESULTS_PATH,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            results,
            f,
            indent=2
        )

    print("\nResults saved to:", RESULTS_PATH)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--train-chars",
        type=int,
        default=50_000
    )

    parser.add_argument(
        "--val-chars",
        type=int,
        default=5_000
    )

    parser.add_argument(
        "--iterations",
        type=int,
        default=5
    )

    args = parser.parse_args()

    if min(
        args.train_chars,
        args.val_chars,
        args.iterations
    ) <= 0:

        parser.error(
            "All arguments must be positive."
        )

    main(args)
