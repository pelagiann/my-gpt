"""Generate text from a trained checkpoint with any decoding strategy.

python sample.py --prompt "Once upon a time," --temperature 0.8 --top_p 0.9
python sample.py --compare          # same prompt under every strategy, side by side
"""
import argparse
from pathlib import Path

import torch

from bpe_tokenizer import EOT, BPETokenizer
from gpt import load_model

p = argparse.ArgumentParser()
p.add_argument("--ckpt", default="runs/gpt_6L_384_epoch/ckpt.pt")
p.add_argument("--prompt", default="Once upon a time,")
p.add_argument("--max_new", type=int, default=150)
p.add_argument("--temperature", type=float, default=1.0)
p.add_argument("--top_k", type=int, default=None)
p.add_argument("--top_p", type=float, default=None)
p.add_argument("--rep", type=float, default=1.0, help="repetition penalty, e.g. 1.2")
p.add_argument("--greedy", action="store_true")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--compare", action="store_true")
args = p.parse_args()

tok = BPETokenizer.load(Path("tokenizer") / "bpe_4096.json")
model = load_model(args.ckpt)
eos = tok.special[EOT]


def run(**kw):
    torch.manual_seed(args.seed)
    idx = torch.tensor([tok.encode(args.prompt)], device="cuda")
    out = model.generate(idx, args.max_new, use_cache=True, eos_id=eos, **kw)[0].tolist()
    return tok.decode(out).split(EOT)[0]


if args.compare:
    strategies = {
        "greedy": dict(greedy=True),
        "greedy + repetition penalty 1.3": dict(greedy=True, repetition_penalty=1.3),
        "temperature 0.2": dict(temperature=0.2),
        "temperature 0.8": dict(temperature=0.8),
        "temperature 1.5": dict(temperature=1.5),
        "top-k 20": dict(top_k=20),
        "top-p 0.9": dict(top_p=0.9),
        "temperature 0.8 + top-p 0.9": dict(temperature=0.8, top_p=0.9),
    }
    for name, kw in strategies.items():
        print(f"\n=== {name} ===\n{run(**kw)}")
else:
    print(run(temperature=args.temperature, top_k=args.top_k, top_p=args.top_p,
              repetition_penalty=args.rep, greedy=args.greedy))
