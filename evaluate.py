"""Evaluate a trained checkpoint: exact val loss, loss by position, embeddings, attention heads, probes."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from bpe_tokenizer import EOT, BPETokenizer
from data import DATA
from gpt import load_model

p = argparse.ArgumentParser()
p.add_argument("--ckpt", default="runs/gpt_6L_384_epoch/ckpt.pt")
args = p.parse_args()

tok = BPETokenizer.load(Path("tokenizer") / "bpe_4096.json")
model = load_model(args.ckpt)
T = model.cfg.block_size
EOS = tok.special[EOT]


def section(title):
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def gen(prompt, n=60, seed=0, **kw):
    torch.manual_seed(seed)
    idx = torch.tensor([tok.encode(prompt)], device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = model.generate(idx, n, use_cache=True, eos_id=EOS, **kw)[0, idx.shape[1]:].tolist()
    return tok.decode(out).split(EOT)[0]


# ---------- 1. exact val loss, and loss at each position in the context ----------
section("1. Val loss over the WHOLE val set, and by position in the context")
val = np.memmap(DATA / "val.bin", dtype=np.uint16, mode="r")
n_win = (len(val) - 1) // T
data = torch.from_numpy(val[: n_win * T + 1].astype(np.int64))
pos_loss, total = torch.zeros(T, device="cuda"), 0
with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
    for s in range(0, n_win, 256):  # 256 non-overlapping windows per batch
        e = min(s + 256, n_win)
        x = torch.stack([data[i * T : i * T + T] for i in range(s, e)]).cuda()
        y = torch.stack([data[i * T + 1 : i * T + T + 1] for i in range(s, e)]).cuda()
        logits, _ = model(x)
        l = F.cross_entropy(logits.float().view(-1, logits.size(-1)), y.view(-1), reduction="none").view(y.shape)
        pos_loss += l.sum(0)
        total += y.shape[0]
pos_loss = (pos_loss / total).cpu()
print(f"{n_win:,} windows x {T} tokens = {n_win * T:,} tokens | val loss {pos_loss.mean():.4f} | "
      f"perplexity {pos_loss.mean().exp():.2f}")
for t in (0, 1, 3, 7, 15, 31, 63, 127, 255):
    print(f"  position {t:3d} (sees {t + 1:3d} tokens): loss {pos_loss[t]:.3f}")

fig, ax = plt.subplots(figsize=(7, 3.5))
ax.plot(np.arange(1, T + 1), pos_loss.numpy(), color="#257de0", linewidth=2)
ax.set_xscale("log")
ax.set_xlabel("tokens of context the model can see (log scale)", color="#666666", fontsize=9)
ax.set_ylabel("val loss (nats)", color="#666666", fontsize=9)
ax.set_title("More context, better predictions", color="#191919", fontsize=11, loc="left")
ax.grid(True, color="#e6e6e6", linewidth=0.8)
ax.set_axisbelow(True)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
for side in ("left", "bottom"):
    ax.spines[side].set_color("#e6e6e6")
ax.tick_params(colors="#666666", labelsize=9)
Path("assets").mkdir(exist_ok=True)
fig.savefig("assets/loss_by_position.png", dpi=150, bbox_inches="tight", facecolor="white")

# ---------- 2. embeddings: nearest neighbours by cosine similarity ----------
section("2. Nearest neighbours in the token embedding table (cosine similarity)")
E = F.normalize(model.tok_emb.weight.detach().float(), dim=1)  # (V, C), each row length 1
for word in [" dog", " happy", " Lily", " ran", " red", " apple", " mom", " big"]:
    ids = tok.encode(word)
    if len(ids) != 1:
        continue
    sims = E @ E[ids[0]]                       # cosine similarity with every token
    top = sims.topk(9).indices.tolist()[1:]    # skip the word itself
    print(f"{word!r:10} -> " + ", ".join(f"{tok.decode([i])!r} {sims[i]:.2f}" for i in top))

# ---------- 3. attention heads ----------
section("3. What individual attention heads look at")
for blk in model.blocks:
    blk.attn.flash, blk.attn.keep_weights = False, True  # manual path, so the weights are kept
text = 'Lily had a red ball. She gave the ball to Tom. Tom said, "Thank you, Lily!" He was happy.'
ids = tok.encode(text)
pieces = [tok.decode([i]) for i in ids]
with torch.no_grad():
    model(torch.tensor([ids], device="cuda"))
W = torch.stack([blk.attn.last_weights[0] for blk in model.blocks])  # (layers, heads, T, T)
L, H, n, _ = W.shape

# summarise each head by where its attention goes on average
prev = torch.stack([W[:, :, t, t - 1] for t in range(1, n)], -1).mean(-1)  # weight on the previous token
selfw = torch.stack([W[:, :, t, t] for t in range(1, n)], -1).mean(-1)     # weight on itself
first = W[:, :, 1:, 0].mean(-1)                                            # weight on token 0
print("per head: [prev-token / self / first-token] average attention")
for l in range(L):
    print(f"  layer {l}: " + "  ".join(f"h{h}[{prev[l, h]:.2f}/{selfw[l, h]:.2f}/{first[l, h]:.2f}]" for h in range(H)))

def show(l, h, positions):
    for t in positions:
        top = W[l, h, t, : t + 1].topk(min(3, t + 1))
        targets = ", ".join(f"{pieces[j]!r} {w:.2f}" for w, j in zip(top.values.tolist(), top.indices.tolist()))
        print(f"    {pieces[t]!r:10} looks at: {targets}")

l, h = divmod(int(prev.flatten().argmax()), H)
print(f"\nmost 'previous-token' head: layer {l} head {h}")
show(l, h, range(5, 10))

she, he = pieces.index(" She"), pieces.index(" He")
l, h = divmod(int(W[:, :, she, 0].flatten().argmax()), H)  # token 0 is "Lily"
print(f"\nhead where ' She' looks most at 'Lily': layer {l} head {h}")
show(l, h, [she, he])
q_close = max(i for i, s in enumerate(pieces) if '"' in s)
l, h = divmod(int(W[:, :, q_close, :q_close].max(-1).values.flatten().argmax()), H)
print(f"\nsharpest head at the closing quote {pieces[q_close]!r}: layer {l} head {h}")
show(l, h, [q_close])

for blk in model.blocks:
    blk.attn.flash, blk.attn.keep_weights = True, False

# ---------- 4. probes ----------
section("4. Probes (greedy unless noted)")
probes = {
    "cause and effect": "Lily dropped the glass on the floor. The glass",
    "counting": "Tom had three apples. He ate one apple. Now Tom had",
    "pronoun (boy)": "Tom was sad because he lost his ball. Then",
    "pronoun (girl)": "Sara was sad because she lost her ball. Then",
    "emotion": "Ben got a new puppy for his birthday. He felt",
    "out of domain: facts": "The capital of France is",
    "out of domain: maths": "What is 2 + 2? The answer is",
    "out of domain: code": "def add(a, b):",
}
for name, prompt in probes.items():
    print(f"\n[{name}] {prompt!r}\n  -> {gen(prompt, n=40, greedy=True)!r}")

# name consistency: does the story keep using the character it introduced?
prompt = "Once upon a time, there was a girl named Mia. One day,"
names = [" Lily", " Tom", " Tim", " Sue", " Ben", " Anna", " Sam", " Max", " Sara", " Lucy"]
keep = drift = 0
N = 20
for s in range(N):
    out = gen(prompt, n=120, seed=s, temperature=0.8, top_p=0.9)
    keep += " Mia" in out or out.startswith("Mia")
    drift += any(nm in out for nm in names)
print(f"\n[name consistency] {N} stories starting with Mia (temperature 0.8, top-p 0.9):")
print(f"  mention Mia again: {keep}/{N}   |   bring in another common name: {drift}/{N}")
print(f"  example: {gen(prompt, n=120, seed=0, temperature=0.8, top_p=0.9)!r}")

# ---------- 5. one long story ----------
section("5. One long story (temperature 0.8, top-p 0.9)")
print(gen("Once upon a time,", n=250, seed=1, temperature=0.8, top_p=0.9))
