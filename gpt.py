"""GPT: token + position embeddings -> N transformer blocks -> LayerNorm -> lm_head."""
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    vocab_size: int = 4096
    block_size: int = 256   # T: max context length
    n_layer: int = 4        # number of stacked blocks
    n_head: int = 4         # heads per attention layer
    n_embd: int = 128       # C; each head has d_k = C / n_head
    dropout: float = 0.0
    # switches for the ablation study only (the real model uses all three)
    use_ffn: bool = True
    use_residual: bool = True
    use_layernorm: bool = True


class CausalSelfAttention(nn.Module):
    """n_head heads computed at once: one big Q/K/V matmul, then split C into n_head pieces of d_k."""
    def __init__(self, cfg):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0
        self.n_head = cfg.n_head
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=False)  # all heads' q, k, v in one matrix
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd)                 # mixes the concatenated heads
        self.drop = nn.Dropout(cfg.dropout)
        self.register_buffer("tril", torch.tril(torch.ones(cfg.block_size, cfg.block_size)))

    def forward(self, x):
        B, T, C = x.shape
        H, dk = self.n_head, C // self.n_head
        q, k, v = self.qkv(x).split(C, dim=2)                         # each (B, T, C)
        # (B, T, C) -> (B, T, H, dk) -> (B, H, T, dk): every head becomes its own "batch" dimension
        q, k, v = (t.view(B, T, H, dk).transpose(1, 2) for t in (q, k, v))
        scores = q @ k.transpose(-2, -1) / math.sqrt(dk)              # (B, H, T, T)
        scores = scores.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        w = self.drop(F.softmax(scores, dim=-1))
        out = w @ v                                                   # (B, H, T, dk)
        out = out.transpose(1, 2).contiguous().view(B, T, C)          # concatenate heads -> (B, T, C)
        return self.drop(self.proj(out))


class MLP(nn.Module):
    """Per-token feed-forward: widen to 4C, nonlinearity, back to C. No mixing between tokens."""
    def __init__(self, cfg):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cfg.n_embd, 4 * cfg.n_embd),
            nn.GELU(),
            nn.Linear(4 * cfg.n_embd, cfg.n_embd),
            nn.Dropout(cfg.dropout),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    """Pre-LN transformer block: x = x + attn(LN(x)); x = x + mlp(LN(x))."""
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.ln1, self.ln2 = nn.LayerNorm(cfg.n_embd), nn.LayerNorm(cfg.n_embd)
        self.attn = CausalSelfAttention(cfg)
        self.mlp = MLP(cfg) if cfg.use_ffn else None

    def _sub(self, f, ln, x):
        h = f(ln(x) if self.cfg.use_layernorm else x)
        return x + h if self.cfg.use_residual else h  # residual: keep x, ADD what the sublayer found

    def forward(self, x):
        x = self._sub(self.attn, self.ln1, x)   # communicate: gather info from earlier tokens
        if self.mlp is not None:
            x = self._sub(self.mlp, self.ln2, x)  # compute: process it within each token
        return x


class GPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer))
        self.ln_f = nn.LayerNorm(cfg.n_embd) if cfg.use_layernorm else nn.Identity()
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight  # weight tying: one (V, C) matrix for input and output
        self.apply(self._init)

    @staticmethod
    def _init(m):
        # GPT-2 style: small random weights (std 0.02) so early logits are near 0 -> loss starts near ln(V)
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        x = self.drop(self.tok_emb(idx) + self.pos_emb(torch.arange(T, device=idx.device)))  # (B, T, C)
        for block in self.blocks:
            x = block(x)                                                                    # (B, T, C)
        logits = self.lm_head(self.ln_f(x))                                                 # (B, T, V)
        if targets is None:
            return logits, None
        return logits, F.cross_entropy(logits.view(B * T, -1), targets.view(B * T))

    @torch.no_grad()
    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            logits, _ = self(idx[:, -self.cfg.block_size :])
            probs = F.softmax(logits[:, -1, :], dim=-1)
            idx = torch.cat([idx, torch.multinomial(probs, 1)], dim=1)
        return idx
