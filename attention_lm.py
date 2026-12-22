"""A language model with one self-attention head (and, for comparison, one that only averages)."""
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from bpe_tokenizer import BPETokenizer
from scoreboard import record, sample_prompts
from trainer import train

BATCH_SIZE, BLOCK_SIZE = 64, 256
N_EMBD = 128          # C: width of every token vector
STEPS, LR = 3000, 1e-3
DEVICE = "cuda"


class AverageHead(nn.Module):
    """No learning: position t takes the plain mean of x[0..t]."""
    def __init__(self, n_embd, block_size):
        super().__init__()
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))

    def forward(self, x):
        B, T, C = x.shape
        scores = torch.zeros(T, T, device=x.device)
        scores = scores.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        return F.softmax(scores, dim=-1) @ x  # (T, T) @ (B, T, C) -> (B, T, C)


class Head(nn.Module):
    """One head of causal self-attention: the averaging weights are computed from the data."""
    def __init__(self, n_embd, head_size, block_size):
        super().__init__()
        self.query = nn.Linear(n_embd, head_size, bias=False)  # "what am I looking for?"
        self.key = nn.Linear(n_embd, head_size, bias=False)    # "what do I contain?"
        self.value = nn.Linear(n_embd, head_size, bias=False)  # "what do I hand over if chosen?"
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))  # not a parameter
        self.last_weights = None

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.query(x), self.key(x), self.value(x)          # each (B, T, hs)
        scores = q @ k.transpose(-2, -1) * k.shape[-1] ** -0.5       # (B, T, hs) @ (B, hs, T) -> (B, T, T)
        scores = scores.masked_fill(self.tril[:T, :T] == 0, float("-inf"))  # no peeking at the future
        weights = F.softmax(scores, dim=-1)                          # each row sums to 1
        self.last_weights = weights.detach()
        return weights @ v                                           # (B, T, T) @ (B, T, hs) -> (B, T, hs)


class AttentionLM(nn.Module):
    def __init__(self, vocab_size, n_embd, block_size, learned=True):
        super().__init__()
        self.block_size = block_size
        self.tok_emb = nn.Embedding(vocab_size, n_embd)  # what the token is
        self.pos_emb = nn.Embedding(block_size, n_embd)  # where it is (position 0..T-1)
        self.head = Head(n_embd, n_embd, block_size) if learned else AverageHead(n_embd, block_size)
        self.lm_head = nn.Linear(n_embd, vocab_size)     # vector -> 4096 next-token scores

    def forward(self, idx, targets=None):
        B, T = idx.shape
        x = self.tok_emb(idx) + self.pos_emb(torch.arange(T, device=idx.device))  # (B,T,C) + (T,C) broadcast
        x = self.head(x)                                                           # (B, T, C)
        logits = self.lm_head(x)                                                   # (B, T, V)
        if targets is None:
            return logits, None
        loss = F.cross_entropy(logits.view(B * T, -1), targets.view(B * T))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            logits, _ = self(idx[:, -self.block_size :])  # only 256 positions have embeddings
            probs = F.softmax(logits[:, -1, :], dim=-1)
            idx = torch.cat([idx, torch.multinomial(probs, 1)], dim=1)
        return idx


def show_attention(model, tok, text):
    idx = torch.tensor([tok.encode(text)], device=DEVICE)
    model(idx)
    w = model.head.last_weights[0, -1]  # last token's weights over all earlier tokens
    pieces = [tok.decode([i]) for i in idx[0].tolist()]
    print(f"\nwhat {pieces[-1]!r} attends to in {text!r}:")
    for p, wt in sorted(zip(pieces, w.tolist()), key=lambda z: -z[1])[:6]:
        print(f"  {p!r:12} {wt:.3f}")


if __name__ == "__main__":
    tok = BPETokenizer.load(Path(__file__).parent / "tokenizer" / "bpe_4096.json")
    for name, learned in (("average-only", False), ("1-head attention", True)):
        torch.manual_seed(1337)
        model = AttentionLM(tok.vocab_size, N_EMBD, BLOCK_SIZE, learned).to(DEVICE)
        n_params = sum(p.numel() for p in model.parameters())
        print(f"\n=== {name}: {n_params:,} params ===")
        l = train(model, STEPS, LR, BATCH_SIZE, BLOCK_SIZE)
        samples = sample_prompts(model, tok)
        for s in samples:
            print(" ->", repr(s))
        record(name, n_params, STEPS, l["train"], l["val"], samples,
               "uniform causal average, no Q/K/V" if not learned else "one causal self-attention head, C=128")
        if learned:
            show_attention(model, tok, "Lily had a red ball. She threw the ball to her dog, and the dog")
            show_attention(model, tok, "Tom and Sam went to the park. Tom was happy because")
