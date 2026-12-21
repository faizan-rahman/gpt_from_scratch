
# Byte-Level BPE Tokenizer Experiments

## Objective

Implement a byte-level Byte Pair Encoding tokenizer
from scratch using Python.

Investigate how vocabulary size affects compression,
training time, and encoding performance.

## Implementation

- UTF-8 byte-level tokenization
- Adjacent pair frequency counting
- Iterative BPE merge training
- Rank-based encoding
- Byte-level decoding
- BOS and EOS special tokens
- JSON serialization
- Automated correctness tests

## Dataset

Tiny Shakespeare.

The raw corpus is divided into:

- 90% training text
- 10% validation text

The main tokenizer is trained on the first
100,000 characters of the training split.

Vocabulary experiments use a smaller controlled
training subset.

## Hypotheses

1. Larger vocabularies will generally improve
   compression on held-out text.

2. Larger vocabularies will increase training time.

3. Encoding throughput may decrease as the
   number of learned merge rules increases.

## Experimental Methodology

Vocabulary sizes:

256, 300, 400, 512, 768, 1024.

All experimental tokenizers use the same training
and validation subsets.

Performance measurements use the median of
multiple repetitions after a warm-up.

## Correctness Tests

Run:

    python -m pytest tests/test_tokenizer.py -v

Record the actual test results here.

## Benchmark Results

See:

03_tokenizer_benchmark_results.json

## Limitations

- Naive Python implementation.
- Repeated pair counting during training.
- No regex-based pretokenization.
- Small training corpus.
- CPU-only benchmarks.
- No comparison with optimized production tokenizers.

## Future Improvements

- Incremental pair frequency updates.
- More efficient merge operations.
- Larger training corpora.
- Comparison against tiktoken.
- Parallel tokenization.
