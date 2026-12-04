"""Byte-level BPE tokenizer, implemented from scratch and trained on the Harry Potter corpus.

How it works:
  - Text is first split into chunks (words, punctuation runs, whitespace) with a regex,
    so merges never cross word boundaries.
  - Every chunk starts as its UTF-8 bytes (ids 0-255), so any text can be encoded.
  - Training repeatedly merges the most frequent adjacent pair into a new token id
    until the vocabulary reaches `vocab_size`.
"""
import json
import re
from collections import Counter, defaultdict

# words (with an optional leading space), punctuation runs, and whitespace
PRETOKENIZE = re.compile(r"\s?\w+|\s?[^\w\s]+|\s+")


class BPETokenizer:
    """Byte-level BPE with encode/decode and a vocab_size property."""

    def __init__(self):
        self.merges = {}                                  # (id_a, id_b) -> merged id
        self.vocab = {i: bytes([i]) for i in range(256)}  # id -> bytes
        self.cache = {}

    @property
    def vocab_size(self):
        return len(self.vocab)

    def get_vocab_size(self):
        return len(self.vocab)

    @staticmethod
    def _merge(ids, pair, new_id):
        """Replace every occurrence of `pair` in `ids` with `new_id`."""
        out, i = [], 0
        while i < len(ids):
            if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
                out.append(new_id); i += 2
            else:
                out.append(ids[i]); i += 1
        return out

    def train(self, text, vocab_size):
        """Learn merges on `text` until the vocab reaches `vocab_size`."""
        assert vocab_size >= 256, "vocab_size must be at least 256 (the byte alphabet)"

        # work on unique chunks with their counts instead of the full text (much faster)
        chunk_freq = Counter(PRETOKENIZE.findall(text))
        words = [list(c.encode("utf-8")) for c in chunk_freq]
        freqs = list(chunk_freq.values())

        # initial pair counts, plus which words contain each pair
        pair_counts, pair_words = Counter(), defaultdict(set)
        for i, w in enumerate(words):
            for p in zip(w, w[1:]):
                pair_counts[p] += freqs[i]
                pair_words[p].add(i)

        # main loop: merge the most frequent pair, then update counts only for affected words
        for new_id in range(256, vocab_size):
            if not pair_counts: break
            best = max(pair_counts, key=pair_counts.get)
            if pair_counts[best] < 2: break
            self.merges[best] = new_id
            self.vocab[new_id] = self.vocab[best[0]] + self.vocab[best[1]]

            for i in list(pair_words.pop(best)):
                w, f = words[i], freqs[i]
                for p in zip(w, w[1:]):
                    pair_counts[p] -= f
                    if pair_counts[p] <= 0: del pair_counts[p]
                words[i] = w = self._merge(w, best, new_id)
                for p in zip(w, w[1:]):
                    pair_counts[p] += f
                    pair_words[p].add(i)

        self.cache = {}
        return self

    def save(self, path):
        """Write the merges in learned order as JSON ([[id_a, id_b, new_id], ...])."""
        merges = sorted(self.merges.items(), key=lambda kv: kv[1])
        with open(path, "w") as f: json.dump([[a, b, n] for (a, b), n in merges], f)

    @classmethod
    def load(cls, path):
        """Rebuild a tokenizer (merges + vocab) from a file written by save()."""
        tok = cls()
        with open(path) as f:
            for a, b, n in json.load(f):
                tok.merges[(a, b)] = n
                tok.vocab[n] = tok.vocab[a] + tok.vocab[b]
        return tok

    def _encode_chunk(self, chunk):
        """Encode one chunk by applying learned merges in the order they were learned."""
        if chunk in self.cache: return self.cache[chunk]
        ids = list(chunk.encode("utf-8"))
        while len(ids) > 1:
            pair = min(zip(ids, ids[1:]), key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges: break
            ids = self._merge(ids, pair, self.merges[pair])
        self.cache[chunk] = ids
        return ids

    def encode(self, text):
        """Text -> list of token ids."""
        ids = []
        for chunk in PRETOKENIZE.findall(text): ids.extend(self._encode_chunk(chunk))
        return ids

    def decode(self, ids):
        """List of token ids -> text (invalid byte sequences become the replacement character)."""
        return b"".join(self.vocab[int(i)] for i in ids).decode("utf-8", errors="replace")


def train_tokenizer(train_text: str, vocab_size: int):
    """Train a byte-level BPE tokenizer on `train_text` and return it."""
    return BPETokenizer().train(train_text, vocab_size)
