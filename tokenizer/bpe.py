
import json


class BPETokenizer:

    def __init__(self):

        self.merges = {}

        self.vocab = {
            idx: bytes([idx])
            for idx in range(256)
        }

    @staticmethod
    def get_stats(ids):
        """Count adjacent token pairs."""

        counts = {}

        for pair in zip(ids, ids[1:]):

            counts[pair] = counts.get(pair, 0) + 1

        return counts

    @staticmethod
    def merge(ids, pair, new_id):
        """Merge non-overlapping occurrences of a pair."""

        new_ids = []

        i = 0

        while i < len(ids):

            if (
                i < len(ids) - 1
                and ids[i] == pair[0]
                and ids[i + 1] == pair[1]
            ):

                new_ids.append(new_id)

                i += 2

            else:

                new_ids.append(ids[i])

                i += 1

        return new_ids

    def train(self, text, vocab_size, verbose=False):
        """Learn BPE merge rules."""

        if vocab_size < 256:

            raise ValueError(
                "Vocabulary size must be at least 256."
            )

        ids = list(text.encode("utf-8"))

        self.merges = {}

        self.vocab = {
            idx: bytes([idx])
            for idx in range(256)
        }

        num_merges = vocab_size - 256

        for i in range(num_merges):

            stats = self.get_stats(ids)

            if not stats:
                break

            pair = max(stats, key=stats.get)

            new_id = 256 + i

            ids = self.merge(ids, pair, new_id)

            self.merges[pair] = new_id

            self.vocab[new_id] = (
                self.vocab[pair[0]]
                + self.vocab[pair[1]]
            )

            if verbose:

                print(
                    f"Merge {i + 1}/{num_merges}: "
                    f"{pair} -> {new_id}"
                )

    def encode(self, text):
        """Convert text into token IDs."""

        ids = list(text.encode("utf-8"))

        while len(ids) >= 2:

            stats = self.get_stats(ids)

            pair = min(
                stats,
                key=lambda p: self.merges.get(
                    p, float("inf")
                )
            )

            if pair not in self.merges:
                break

            ids = self.merge(
                ids,
                pair,
                self.merges[pair]
            )

        return ids

    def decode(self, ids):
        """Convert ordinary token IDs into text."""

        text_bytes = b"".join(
            self.vocab[idx]
            for idx in ids
        )

        return text_bytes.decode(
            "utf-8",
            errors="replace"
        )

    @property
    def vocab_size(self):

        return len(self.vocab)

    @property
    def bos_id(self):

        return self.vocab_size

    @property
    def eos_id(self):

        return self.vocab_size + 1

    @property
    def model_vocab_size(self):

        return self.vocab_size + 2

    def encode_document(
        self,
        text,
        add_bos=True,
        add_eos=True
    ):

        ids = self.encode(text)

        if add_bos:
            ids = [self.bos_id] + ids

        if add_eos:
            ids = ids + [self.eos_id]

        return ids

    def decode_document(self, ids):

        special_ids = {
            self.bos_id,
            self.eos_id
        }

        normal_ids = [
            idx for idx in ids
            if idx not in special_ids
        ]

        return self.decode(normal_ids)


def save_tokenizer(tokenizer, path):
    """Save learned merge rules."""

    data = {
        "version": 1,
        "type": "byte_level_bpe",
        "merges": [
            [p0, p1, new_id]
            for (p0, p1), new_id
            in tokenizer.merges.items()
        ]
    }

    with open(path, "w", encoding="utf-8") as f:

        json.dump(data, f, indent=2)


def load_tokenizer(path):
    """Reconstruct a trained tokenizer."""

    with open(path, "r", encoding="utf-8") as f:

        data = json.load(f)

    tokenizer = BPETokenizer()

    for p0, p1, new_id in data["merges"]:

        tokenizer.merges[(p0, p1)] = new_id

        tokenizer.vocab[new_id] = (
            tokenizer.vocab[p0]
            + tokenizer.vocab[p1]
        )

    return tokenizer
