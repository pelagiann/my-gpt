"""Byte-level BPE tokenizer (GPT-2 style), written from scratch."""
import json
from collections import Counter, defaultdict
from pathlib import Path

import regex  # like `re`, but supports \p{L} (any letter) and \p{N} (any digit)

# GPT-2's pre-tokenization pattern: contractions | words | numbers | punctuation | whitespace.
# A leading space stays attached to the word (" cat"), so "cat" and " cat" are different chunks.
GPT2_PATTERN = r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
EOT = "<|endoftext|>"


class BPETokenizer:
    def __init__(self, merges=(), pattern=GPT2_PATTERN, special=(EOT,)):
        self.pattern = pattern
        self.split_re = regex.compile(pattern)
        self.merges = {tuple(p): 256 + i for i, p in enumerate(merges)}  # (a, b) -> new id; also its rank
        self.vocab = {i: bytes([i]) for i in range(256)}                 # id -> bytes
        for (a, b), new in self.merges.items():
            self.vocab[new] = self.vocab[a] + self.vocab[b]
        self.special = {s: len(self.vocab) + i for i, s in enumerate(special)}
        self.special_inv = {i: s for s, i in self.special.items()}
        self.special_re = regex.compile("(" + "|".join(regex.escape(s) for s in special) + ")")
        self.cache = {}  # chunk -> ids (TinyStories reuses the same words constantly)

    @property
    def vocab_size(self):
        return len(self.vocab) + len(self.special)

    # ---------------- training ----------------
    @classmethod
    def train(cls, text, vocab_size, verbose=True):
        n_merges = vocab_size - 256 - 1  # minus the 256 bytes and the 1 special token
        # 1) pre-tokenize; count each distinct chunk once (special token is removed, never merged)
        counts = Counter()
        split_re = regex.compile(GPT2_PATTERN)
        for story in text.split(EOT):
            counts.update(split_re.findall(story))
        words = [list(w.encode("utf-8")) for w in counts]
        freqs = list(counts.values())
        if verbose:
            print(f"{sum(freqs):,} chunks, {len(words):,} distinct")

        # 2) count adjacent pairs, weighted by word frequency; remember which words hold each pair
        pair_count = Counter()
        where = defaultdict(set)  # pair -> indices of words containing it
        for wi, (w, f) in enumerate(zip(words, freqs)):
            for p in zip(w, w[1:]):
                pair_count[p] += f
                where[p].add(wi)

        # 3) repeatedly merge the most frequent pair
        merges = []
        for m in range(n_merges):
            best = max(pair_count, key=pair_count.get)
            if pair_count[best] <= 0:
                break
            new = 256 + m
            merges.append(best)
            for wi in list(where[best]):  # only words containing `best` change
                w, f = words[wi], freqs[wi]
                for p in zip(w, w[1:]):   # remove this word's old pairs...
                    pair_count[p] -= f
                    where[p].discard(wi)
                words[wi] = w = merge(w, best, new)
                for p in zip(w, w[1:]):   # ...and add its new ones
                    pair_count[p] += f
                    where[p].add(wi)
            del pair_count[best]
            if verbose and (m < 10 or (m + 1) % 500 == 0):
                tok = cls(merges)
                print(f"merge {m+1:4d}: {tok.vocab[best[0]]!r} + {tok.vocab[best[1]]!r} -> {tok.vocab[new]!r}")
        return cls(merges)

    # ---------------- encode / decode ----------------
    def _encode_chunk(self, chunk):
        if chunk in self.cache:
            return self.cache[chunk]
        ids = list(chunk.encode("utf-8"))
        while len(ids) >= 2:
            # apply the merge that was LEARNED EARLIEST among the pairs present
            pair = min(zip(ids, ids[1:]), key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges:
                break
            ids = merge(ids, pair, self.merges[pair])
        self.cache[chunk] = ids
        return ids

    def encode(self, text):
        out = []
        for part in self.special_re.split(text):  # keeps the special tokens as separate parts
            if part in self.special:
                out.append(self.special[part])
            else:
                for chunk in self.split_re.findall(part):
                    out.extend(self._encode_chunk(chunk))
        return out

    def decode(self, ids):
        b = b"".join(self.special_inv[i].encode() if i in self.special_inv else self.vocab[i] for i in ids)
        return b.decode("utf-8", errors="replace")  # model may emit half a multi-byte char -> '�'

    # ---------------- save / load ----------------
    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        data = {"pattern": self.pattern, "special": list(self.special), "merges": list(self.merges)}
        Path(path).write_text(json.dumps(data))

    @classmethod
    def load(cls, path):
        d = json.loads(Path(path).read_text())
        return cls(d["merges"], d["pattern"], d["special"])


def merge(ids, pair, new):
    """Replace every occurrence of `pair` in `ids` with `new` (left to right, non-overlapping)."""
    out, i = [], 0
    while i < len(ids):
        if i + 1 < len(ids) and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            out.append(new)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


if __name__ == "__main__":
    import time
    from char_tokenizer import CharTokenizer

    root = Path(__file__).parent
    tok_path = root / "tokenizer" / "bpe_4096.json"
    SAMPLE_CHARS = 50_000_000

    if tok_path.exists():
        tok = BPETokenizer.load(tok_path)
    else:
        with open(root / "data" / "TinyStoriesV2-GPT4-train.txt", encoding="utf-8") as f:
            sample = f.read(SAMPLE_CHARS)
        sample = sample[: sample.rfind(EOT)]  # don't end mid-story
        t = time.perf_counter()
        tok = BPETokenizer.train(sample, vocab_size=4096)
        print(f"trained in {time.perf_counter() - t:.0f}s")
        tok.save(tok_path)
    print("vocab size:", tok.vocab_size)

    # (a) round trip, including chars never seen in training
    val = (root / "data" / "TinyStoriesV2-GPT4-valid.txt").read_text(encoding="utf-8")
    t = time.perf_counter()
    ids = tok.encode(val)
    print(f"\nencoded val in {time.perf_counter() - t:.1f}s")
    assert tok.decode(ids) == val
    for s in ["naïve café 🙂", "Hello<|endoftext|>World"]:
        assert tok.decode(tok.encode(s)) == s
        print(f"round trip OK: {s!r} -> {tok.encode(s)}")

    # (b) compression
    print(f"\nval: {len(val):,} chars -> {len(ids):,} tokens = {len(val)/len(ids):.2f} chars/token")

    # (c) learned tokens
    print("\nlast 20 merges:", [tok.vocab[i].decode("utf-8", "replace") for i in range(4075, 4095)])

    # (d) side by side
    s = "Once upon a time, there was a little cat named Lily."
    ct = CharTokenizer(val)
    b = tok.encode(s)
    print(f"\nchar: {len(ct.encode(s))} tokens")
    print(f"BPE : {len(b)} tokens -> {[tok.decode([i]) for i in b]}")
    print(f"ids : {b}")
