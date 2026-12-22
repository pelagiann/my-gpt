"""Fixed prompts + a markdown scoreboard, so every run is judged the same way."""
from datetime import date
from pathlib import Path

import torch

ROOT = Path(__file__).parent
BOARD = ROOT / "scoreboard.md"
PROMPTS = [
    "Once upon a time,",
    "Lily wanted to",
    "The dog was very",
    "One day, Tom found a",
    '"Can I play too?" asked',
]


@torch.no_grad()
def sample_prompts(model, tok, max_new_tokens=60, seed=0, device="cuda"):
    torch.manual_seed(seed)  # same seed every run -> differences come from the model, not luck
    out = []
    for p in PROMPTS:
        idx = torch.tensor([tok.encode(p)], device=device)
        ids = model.generate(idx, max_new_tokens)[0].tolist()
        out.append(tok.decode(ids).split("<|endoftext|>")[0])  # stop at end of story
    return out


def record(run, params, steps, train_loss, val_loss, samples, notes=""):
    if not BOARD.exists():
        BOARD.write_text("# Scoreboard\n\n| Date | Run | Params | Steps | Train loss | Val loss | Notes |\n"
                         "|---|---|---|---|---|---|---|\n\n## Samples\n", encoding="utf-8")
    text = BOARD.read_text(encoding="utf-8")
    row = f"| {date.today()} | {run} | {params/1e6:.1f}M | {steps:,} | {train_loss:.3f} | {val_loss:.3f} | {notes} |\n"
    head, tail = text.split("\n## Samples\n")
    block = f"\n### {run}\n" + "".join(f"- {s.strip()!r}\n" for s in samples)
    BOARD.write_text(head.rstrip("\n") + "\n" + row + "\n## Samples\n" + tail + block, encoding="utf-8")
