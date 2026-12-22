"""Phase 2a: character-level tokenizer. Every distinct character gets one integer id."""
from pathlib import Path

class CharTokenizer:
    def __init__(self, text):
        self.chars = sorted(set(text))                       # the vocabulary
        self.stoi = {c: i for i, c in enumerate(self.chars)}  # string -> id
        self.itos = {i: c for i, c in enumerate(self.chars)}  # id -> string

    @property
    def vocab_size(self):
        return len(self.chars)

    def encode(self, s):
        return [self.stoi[c] for c in s]

    def decode(self, ids):
        return "".join(self.itos[i] for i in ids)

if __name__ == "__main__":
    text = (Path(__file__).parent / "data" / "TinyStoriesV2-GPT4-valid.txt").read_text(encoding="utf-8")
    tok = CharTokenizer(text)
    print("vocab size:", tok.vocab_size)
    print("vocab:", repr("".join(tok.chars)))

    s = "Once upon a time, there was a little cat."
    ids = tok.encode(s)
    print("\ntext :", s)
    print("ids  :", ids)
    print("back :", tok.decode(ids))
    assert tok.decode(tok.encode(text)) == text  # lossless round trip on the whole val set
    print(f"\nround trip OK on {len(text):,} chars -> {len(text):,} tokens (1 token per char)")
