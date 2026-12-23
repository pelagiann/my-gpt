"""Real training run: AdamW + warmup/cosine LR, gradient clipping, bf16, checkpoints, loss log."""
import argparse
import csv
import math
import os
import time
from dataclasses import asdict
from pathlib import Path

import torch

from bpe_tokenizer import BPETokenizer
from data import ShuffledLoader, get_batch
from gpt import GPT, GPTConfig
from scoreboard import record, sample_prompts
from trainer import estimate_loss

p = argparse.ArgumentParser()
p.add_argument("--run", default="gpt_6L_384")
p.add_argument("--steps", type=int, default=15000)
p.add_argument("--resume", action="store_true")
p.add_argument("--no_record", action="store_true", help="don't add this run to scoreboard.md (speed tests)")
p.add_argument("--compile", action="store_true", help="torch.compile the model (Triton-fused GPU kernels)")
p.add_argument("--sampler", choices=["shuffled", "random"], default="shuffled",
               help="shuffled: every token once per epoch; random: random windows (the first run)")
args = p.parse_args()

# ---- config ----
cfg = GPTConfig(n_layer=6, n_head=6, n_embd=384, block_size=256, dropout=0.0, flash=True)
BATCH_SIZE = 64                  # 64 x 256 = 16,384 tokens per step
MAX_LR, MIN_LR = 1e-3, 1e-4      # cosine decays from MAX_LR to MIN_LR
WARMUP = 500                     # steps of linear warmup from 0
WEIGHT_DECAY, GRAD_CLIP = 0.1, 1.0
EVAL_EVERY, CKPT_EVERY = 500, 1000
RUN_DIR = Path("runs") / args.run
RUN_DIR.mkdir(parents=True, exist_ok=True)

torch.manual_seed(1337)
torch.set_float32_matmul_precision("high")  # allow TF32 for any fp32 matmuls left


def lr_at(step):
    if step < WARMUP:
        return MAX_LR * (step + 1) / WARMUP                       # ramp up
    progress = (step - WARMUP) / max(1, args.steps - WARMUP)      # 0 -> 1
    return MIN_LR + 0.5 * (MAX_LR - MIN_LR) * (1 + math.cos(math.pi * progress))  # 1 -> 0 along a half cosine


raw = GPT(cfg).cuda()          # the plain model: used for saving and for generation
model = raw
if args.compile:
    os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")
    model = torch.compile(raw)  # same weights; forward/backward run as fused Triton kernels (first steps compile)
n_params = sum(p.numel() for p in raw.parameters())
loader = ShuffledLoader("train", BATCH_SIZE, cfg.block_size, seed=1337) if args.sampler == "shuffled" else None
# weight decay only on matrices (dim >= 2); never on biases or LayerNorm gains
decay = [p for p in raw.parameters() if p.dim() >= 2]
no_decay = [p for p in raw.parameters() if p.dim() < 2]
opt = torch.optim.AdamW([{"params": decay, "weight_decay": WEIGHT_DECAY},
                         {"params": no_decay, "weight_decay": 0.0}], lr=MAX_LR, betas=(0.9, 0.95))

start, log_path = 0, RUN_DIR / "log.csv"
if args.resume and (RUN_DIR / "ckpt.pt").exists():
    ck = torch.load(RUN_DIR / "ckpt.pt", weights_only=False)
    raw.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); start = ck["step"]
    if loader is not None and "loader" in ck:
        loader.load_state_dict(ck["loader"])
    print(f"resumed from step {start}")
elif log_path.exists():
    log_path.unlink()

tok = BPETokenizer.load(Path("tokenizer") / "bpe_4096.json")
tokens_per_step = BATCH_SIZE * cfg.block_size
print(f"params {n_params:,} | {args.steps:,} steps x {tokens_per_step:,} tokens = {args.steps * tokens_per_step / 1e6:.0f}M tokens")


def save(step):
    torch.save({"model": raw.state_dict(), "opt": opt.state_dict(), "step": step, "cfg": asdict(cfg),
                "loader": loader.state_dict() if loader is not None else None}, RUN_DIR / "ckpt.pt")


t0 = t_last = time.perf_counter()
eval_time = 0.0  # time spent evaluating inside the current 100-step window
for step in range(start, args.steps + 1):
    if step % EVAL_EVERY == 0 or step == args.steps:
        t_eval = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            l = estimate_loss(model, BATCH_SIZE, cfg.block_size, eval_iters=40)
        print(f"step {step:6d} | train {l['train']:.3f} | val {l['val']:.3f} | lr {lr_at(step):.2e} | "
              f"{(time.perf_counter() - t0) / 60:.1f} min", flush=True)
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([step, step * tokens_per_step, l["train"], l["val"], lr_at(step)])
        eval_time += time.perf_counter() - t_eval
    if step > start and (step % CKPT_EVERY == 0 or step == args.steps):
        save(step)
    if step == args.steps:
        break

    for g in opt.param_groups:
        g["lr"] = lr_at(step)
    x, y = loader.next_batch() if loader is not None else get_batch("train", BATCH_SIZE, cfg.block_size)
    with torch.autocast("cuda", dtype=torch.bfloat16):   # matmuls in bf16, master weights stay fp32
        _, loss = model(x, y)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)  # cap the gradient's length at 1.0
    opt.step()

    if step % 100 == 0:
        torch.cuda.synchronize()
        dt = time.perf_counter() - t_last - eval_time  # training time only
        t_last, eval_time = time.perf_counter(), 0.0
        print(f"  step {step:6d} | loss {loss.item():.3f} | grad norm {gnorm:.2f} | "
              f"{tokens_per_step * 100 / dt / 1e3:.0f}k tok/s", flush=True)

with torch.autocast("cuda", dtype=torch.bfloat16):
    samples = sample_prompts(raw, tok, max_new_tokens=120)
for s in samples:
    print(" ->", repr(s))
if not args.no_record:
    record(f"GPT 6L-6H-384 ({args.run})", n_params, args.steps, l["train"], l["val"], samples,
           f"{args.steps * tokens_per_step / 1e6:.0f}M tokens, warmup+cosine, bf16, clip 1.0, "
           f"{args.sampler} batches{', compiled' if args.compile else ''}")
