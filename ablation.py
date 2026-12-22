"""Add the GPT block's parts one at a time and measure what each buys (same C=128, steps, lr, seed)."""
from pathlib import Path

import torch

from bpe_tokenizer import BPETokenizer
from gpt import GPT, GPTConfig
from scoreboard import record, sample_prompts
from trainer import train

STEPS, LR, B, T = 3000, 1e-3, 64, 256
RUNS = [  # (name, config changes)
    ("4 heads",                     dict(n_layer=1, use_ffn=False, use_residual=False, use_layernorm=False)),
    ("4 heads + MLP",               dict(n_layer=1, use_residual=False, use_layernorm=False)),
    ("4 heads + MLP + residual",    dict(n_layer=1, use_layernorm=False)),
    ("full block (+ LayerNorm)",    dict(n_layer=1)),
    ("full GPT, 4 blocks",          dict(n_layer=4)),
]

if __name__ == "__main__":
    tok = BPETokenizer.load(Path(__file__).parent / "tokenizer" / "bpe_4096.json")
    results = []
    for name, changes in RUNS:
        torch.manual_seed(1337)
        model = GPT(GPTConfig(**changes)).cuda()
        n_params = sum(p.numel() for p in model.parameters())
        print(f"\n=== {name}: {n_params:,} params ===")
        l = train(model, STEPS, LR, B, T, eval_every=1000)
        results.append((name, n_params, l["val"]))
        if name.startswith("full GPT"):
            samples = sample_prompts(model, tok)
            for s in samples:
                print(" ->", repr(s))
            record("GPT 4L-4H-128", n_params, STEPS, l["train"], l["val"], samples,
                   "4 blocks, 4 heads, C=128, pre-LN, weight tying")
            Path("runs").mkdir(exist_ok=True)
            torch.save({"cfg": model.cfg, "model": model.state_dict()}, "runs/gpt_4L_128.pt")

    print("\nreference: bigram 3.568 | 1 head (step 5) 3.367")
    for name, n, v in results:
        print(f"  {name:28s} {n/1e6:5.2f}M params   val {v:.3f}")
