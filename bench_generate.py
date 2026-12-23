"""KV cache: check it gives identical tokens, then measure generation speed with and without it."""
import argparse
import time
from pathlib import Path

import torch

from bpe_tokenizer import BPETokenizer
from gpt import load_model

p = argparse.ArgumentParser()
p.add_argument("--ckpt", default="runs/gpt_6L_384_epoch/ckpt.pt")
p.add_argument("--new_tokens", type=int, default=200)
args = p.parse_args()

tok = BPETokenizer.load(Path("tokenizer") / "bpe_4096.json")
model = load_model(args.ckpt)
idx = torch.tensor([tok.encode("Once upon a time, there was a little girl named Lily.")], device="cuda")
n = min(args.new_tokens, model.cfg.block_size - idx.shape[1])  # stay inside the context window

# 1) correctness: greedy decoding is deterministic, so both paths must produce the same tokens
a = model.generate(idx, n, greedy=True, use_cache=False)
b = model.generate(idx, n, greedy=True, use_cache=True)
print("identical tokens with and without cache:", torch.equal(a, b))

# 2) speed
for use_cache in (False, True):
    model.generate(idx, 10, greedy=True, use_cache=use_cache)  # warm-up
    torch.cuda.synchronize()
    t = time.perf_counter()
    model.generate(idx, n, greedy=True, use_cache=use_cache)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t
    print(f"cache={str(use_cache):5s}: {n} tokens in {dt:.2f}s = {n / dt:6.0f} tokens/s")
