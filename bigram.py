"""Bigram language model: predicts the next token from the current token only."""
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from bpe_tokenizer import BPETokenizer
from data import DATA, get_batch
from scoreboard import record, sample_prompts

# hyperparameters
BATCH_SIZE, BLOCK_SIZE = 64, 256
STEPS, EVAL_EVERY, EVAL_ITERS = 3000, 300, 50
LR = 1e-2
DEVICE = "cuda"


class BigramLM(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        # row i = the logits (unnormalised scores) for "which token comes after token i"
        self.table = nn.Embedding(vocab_size, vocab_size)

    def forward(self, idx, targets=None):
        logits = self.table(idx)  # (B, T) -> (B, T, V)
        if targets is None:
            return logits, None
        B, T, V = logits.shape
        loss = F.cross_entropy(logits.view(B * T, V), targets.view(B * T))  # mean over all B*T predictions
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            logits, _ = self(idx)
            probs = F.softmax(logits[:, -1, :], dim=-1)          # only the last position matters
            nxt = torch.multinomial(probs, num_samples=1)        # sample, don't just take the max
            idx = torch.cat([idx, nxt], dim=1)
        return idx


@torch.no_grad()
def estimate_loss(model):
    model.eval()
    out = {}
    for split in ("train", "val"):
        losses = [model(*get_batch(split, BATCH_SIZE, BLOCK_SIZE))[1].item() for _ in range(EVAL_ITERS)]
        out[split] = sum(losses) / len(losses)  # average many batches: one batch is noisy
    model.train()
    return out


def counting_baseline(V, alpha=0.01):
    """The best a bigram can do: count every (current, next) pair in train, evaluate on val."""
    train = np.memmap(DATA / "train.bin", dtype=np.uint16, mode="r")
    counts = np.zeros(V * V, dtype=np.int64)
    for s in range(0, len(train) - 1, 50_000_000):  # chunks, to keep RAM small
        a = train[s : s + 50_000_001].astype(np.int64)
        counts += np.bincount(a[:-1] * V + a[1:], minlength=V * V)
    counts = counts.reshape(V, V) + alpha  # smoothing: never assign probability exactly 0
    logp = np.log(counts / counts.sum(1, keepdims=True))
    val = np.memmap(DATA / "val.bin", dtype=np.uint16, mode="r").astype(np.int64)
    return -logp[val[:-1], val[1:]].mean()


if __name__ == "__main__":
    torch.manual_seed(1337)
    tok = BPETokenizer.load(Path(__file__).parent / "tokenizer" / "bpe_4096.json")
    V = tok.vocab_size
    model = BigramLM(V).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    print(f"params: {n_params:,}  |  uniform-guess loss ln(V) = {math.log(V):.3f}")

    t = time.perf_counter()
    for step in range(STEPS + 1):
        if step % EVAL_EVERY == 0:
            l = estimate_loss(model)
            print(f"step {step:5d} | train {l['train']:.3f} | val {l['val']:.3f} | {time.perf_counter() - t:.0f}s")
        if step == STEPS:
            break
        x, y = get_batch("train", BATCH_SIZE, BLOCK_SIZE)
        _, loss = model(x, y)              # 1. forward: predictions + loss
        opt.zero_grad(set_to_none=True)    # 2. clear old gradients (they accumulate otherwise)
        loss.backward()                    # 3. backward: d(loss)/d(every parameter)
        opt.step()                         # 4. update parameters

    print(f"\ncounting baseline (best possible bigram) val loss: {counting_baseline(V):.3f}")
    samples = sample_prompts(model, tok)
    for s in samples:
        print(" ->", repr(s))
    record("bigram", n_params, STEPS, l["train"], l["val"], samples, "baseline: next token from current token only")
