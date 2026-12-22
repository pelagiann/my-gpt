"""Shared training loop: the same 4 steps for every model from here on."""
import time

import torch

from data import get_batch


@torch.no_grad()
def estimate_loss(model, batch_size, block_size, eval_iters=50):
    model.eval()
    out = {}
    for split in ("train", "val"):
        losses = [model(*get_batch(split, batch_size, block_size))[1].item() for _ in range(eval_iters)]
        out[split] = sum(losses) / len(losses)
    model.train()
    return out


def train(model, steps, lr, batch_size, block_size, eval_every=300):
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    t = time.perf_counter()
    for step in range(steps + 1):
        if step % eval_every == 0 or step == steps:
            l = estimate_loss(model, batch_size, block_size)
            print(f"step {step:5d} | train {l['train']:.3f} | val {l['val']:.3f} | {time.perf_counter() - t:.0f}s")
        if step == steps:
            return l
        x, y = get_batch("train", batch_size, block_size)
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
