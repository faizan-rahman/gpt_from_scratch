from os import replace
class BPETokenizer:

  def __init__(self):

    self.merges = {}

    self.vocab = {idx: bytes([idx]) for idx in range(256)}


  @staticmethod
  def get_stats(ids):

    counts = {}

    for pair in zip(ids, ids[1:]):
      counts[pair] = (counts.get(pair, 0) + 1)

    return counts

  @staticmethod
  def merge(ids, pair, new_id):

    new_ids = []
    i = 0

    while i < len(ids):

      if (i < len(ids) - 1 and ids[i] == pair[0] and ids[i+1] == pair[1]):
        new_ids.append(new_id)
        i += 2

      else:
        new_ids.append(ids[i])
        i += 1

    return new_ids

  def train(self, text, vocab_size, verbose=False):

    if vocab_size < 256:
      raise ValueError("Vocabulary must have atleast 256 tokens.")

    ids = list(text.encode('utf-8'))

    self.merges = {}

    self.vocab = {idx: bytes([idx]) for idx in range(256)}

    num_merges = vocab_size - 256

    for i in range(num_merges):

      stats = self.get_stats(ids)

      if not stats:
        break

      pair = max(stats, key = stats.get)

      new_id = 256 + i

      ids = self.merge(ids, pair, new_id)

      self.merges[pair] = new_id

      self.vocab[new_id] = (self.vocab[pair[0]] + self.vocab[pair[1]])

      if verbose:

        print(f"Merge {i + 1}/{num_merges}: "f"{pair} -> {new_id}")

  def encode(self, text):

    ids = list(text.encode('utf-8'))

    while len(ids) >= 2:

      stats = self.get_stats(ids)

      pair = min(stats, key = lambda p: self.merges.get(p, float('inf')))

      if pair not in self.merges:
        break

      new_id = self.merges[pair]

      ids = self.merge(ids, pair, new_id)

    return ids

  def decode(self, ids):

    text_bytes = b"".join(self.vocab[idx] for idx in ids)

    return text_bytes.decode("utf-8", errors="replace")

  @property
  def vocab_size(self):

    return len(self.vocab)
