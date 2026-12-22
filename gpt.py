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
    flash: bool = False     # use PyTorch's fused attention kernel (faster, identical result)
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
        self.flash = getattr(cfg, "flash", False)
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=False)  # all heads' q, k, v in one matrix
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd)                 # mixes the concatenated heads
        self.drop = nn.Dropout(cfg.dropout)
        self.register_buffer("tril", torch.tril(torch.ones(cfg.block_size, cfg.block_size)))

    def forward(self, x, kv=None):
        B, T, C = x.shape
        H, dk = self.n_head, C // self.n_head
        q, k, v = self.qkv(x).split(C, dim=2)                         # each (B, T, C)
        # (B, T, C) -> (B, T, H, dk) -> (B, H, T, dk): every head becomes its own "batch" dimension
        q, k, v = (t.view(B, T, H, dk).transpose(1, 2) for t in (q, k, v))
        P = 0                                                         # tokens already in the cache
        if kv is not None:                                            # KV cache: reuse past keys/values
            if kv:
                P = kv[0].shape[2]
                k, v = torch.cat([kv[0], k], dim=2), torch.cat([kv[1], v], dim=2)  # (B, H, P+T, dk)
            kv[:] = [k, v]
        # query i (absolute position P+i) may see keys 0..P+i
        if P == 0:
            mask = self.tril[:T, :T].bool()                           # ordinary causal mask
        elif T == 1:
            mask = None                                               # one new token may see every cached key
        else:
            mask = torch.ones(T, P + T, dtype=torch.bool, device=x.device).tril(diagonal=P)
        if getattr(self, "flash", False):
            # same maths as below, as one fused GPU kernel that never stores the (T, T) matrix
            drop = self.drop.p if self.training else 0.0
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=None if P == 0 else mask,
                                                 is_causal=(P == 0), dropout_p=drop)
        else:
            scores = q @ k.transpose(-2, -1) / math.sqrt(dk)          # (B, H, T, P+T)
            if mask is not None:
                scores = scores.masked_fill(~mask, float("-inf"))
            w = self.drop(F.softmax(scores, dim=-1))
            if getattr(self, "keep_weights", False):                  # for inspecting heads (evaluate.py)
                self.last_weights = w.detach()
            out = w @ v                                               # (B, H, T, dk)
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

    def _sub(self, f, ln, x, **kw):
        h = f(ln(x) if self.cfg.use_layernorm else x, **kw)
        return x + h if self.cfg.use_residual else h  # residual: keep x, ADD what the sublayer found

    def forward(self, x, kv=None):
        x = self._sub(self.attn, self.ln1, x, kv=kv)   # communicate: gather info from earlier tokens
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

    def forward(self, idx, targets=None, cache=None):
        """cache: None (normal), or a list with one [k, v] slot per block, filled as we generate."""
        B, T = idx.shape
        P = cache[0][0].shape[2] if cache and cache[0] else 0             # positions already processed
        pos = torch.arange(P, P + T, device=idx.device)                   # absolute positions of these tokens
        x = self.drop(self.tok_emb(idx) + self.pos_emb(pos))              # (B, T, C)
        for i, block in enumerate(self.blocks):
            x = block(x, kv=None if cache is None else cache[i])         # (B, T, C)
        logits = self.lm_head(self.ln_f(x))                               # (B, T, V)
        if targets is None:
            return logits, None
        return logits, F.cross_entropy(logits.view(B * T, -1), targets.view(B * T))

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None, top_p=None,
                 repetition_penalty=1.0, greedy=False, use_cache=False, eos_id=None):
        cache = [[] for _ in self.blocks] if use_cache else None
        new = idx  # tokens the model has not processed yet
        for _ in range(max_new_tokens):
            if cache is not None and cache[0] and cache[0][0].shape[2] + new.shape[1] > self.cfg.block_size:
                cache, new = [[] for _ in self.blocks], idx[:, -self.cfg.block_size:]  # out of positions: restart
            if cache is None:
                logits, _ = self(idx[:, -self.cfg.block_size:])  # no cache: recompute the whole context
            else:
                logits, _ = self(new, cache=cache)              # cache: only the new token(s)
            nxt = pick_next(logits[:, -1, :], idx, temperature, top_k, top_p, repetition_penalty, greedy)
            idx = torch.cat([idx, nxt], dim=1)
            new = nxt
            if eos_id is not None and (nxt == eos_id).all():
                break
        return idx


def pick_next(logits, idx, temperature=1.0, top_k=None, top_p=None, repetition_penalty=1.0, greedy=False):
    """logits: (B, V) scores for the next token. Returns (B, 1) chosen ids."""
    logits = logits.float().clone()
    if repetition_penalty != 1.0:
        seen = torch.gather(logits, 1, idx)                     # scores of tokens already in the text
        seen = torch.where(seen > 0, seen / repetition_penalty, seen * repetition_penalty)
        logits.scatter_(1, idx, seen)                           # make repeats less attractive
    if greedy:
        return logits.argmax(dim=-1, keepdim=True)              # always the single most likely token
    logits = logits / temperature                               # <1 sharpens, >1 flattens
    if top_k is not None:
        kth = torch.topk(logits, top_k).values[:, -1:]          # k-th largest score
        logits = logits.masked_fill(logits < kth, float("-inf"))
    if top_p is not None:
        sorted_logits, order = torch.sort(logits, descending=True)
        cum = F.softmax(sorted_logits, dim=-1).cumsum(dim=-1)
        drop = cum - F.softmax(sorted_logits, dim=-1) > top_p   # tokens outside the smallest set with mass >= p
        sorted_logits[drop] = float("-inf")
        logits = torch.full_like(logits, float("-inf")).scatter(1, order, sorted_logits)
    return torch.multinomial(F.softmax(logits, dim=-1), 1)


def load_model(path, device="cuda"):
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = ck["cfg"] if isinstance(ck["cfg"], GPTConfig) else GPTConfig(**ck["cfg"])
    model = GPT(cfg).to(device)
    model.load_state_dict(ck["model"])
    return model.eval()
