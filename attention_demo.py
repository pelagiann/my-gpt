"""Two small demos: (1) the masked-matmul averaging trick, (2) why attention scores are scaled by 1/sqrt(d_k)."""
import torch
import torch.nn.functional as F

torch.manual_seed(0)
torch.set_printoptions(precision=3, sci_mode=False)

# ---- 1. averaging trick: out[t] = mean of x[0..t] ----
T, C = 4, 2
x = torch.randn(T, C)

# version A: explicit loop
loop = torch.stack([x[: t + 1].mean(0) for t in range(T)])

# version B: one matmul with a lower-triangular weight matrix whose rows sum to 1
W = torch.tril(torch.ones(T, T))
W = W / W.sum(1, keepdim=True)
mat = W @ x  # (T, T) @ (T, C) -> (T, C)

# version C: same weights built as softmax over scores, with future positions set to -inf
scores = torch.zeros(T, T)  # all-equal scores -> equal weights; attention will LEARN these scores
scores = scores.masked_fill(torch.tril(torch.ones(T, T)) == 0, float("-inf"))
W_soft = F.softmax(scores, dim=-1)

print("x:\n", x)
print("\nweights W (row t = how much position t takes from each position):\n", W_soft)
print("\nloop result:\n", loop)
print("\nmatmul result:\n", W_soft @ x)
print("\nall three equal:", torch.allclose(loop, mat) and torch.allclose(mat, W_soft @ x))

# ---- 2. why divide by sqrt(d_k) ----
print("\n--- scaling ---")
for d_k in (16, 64, 256):
    q, k = torch.randn(1000, d_k), torch.randn(1000, d_k)  # unit-variance entries, like at init
    dots = (q * k).sum(-1)                                 # 1000 dot products q.k
    print(f"d_k={d_k:3d}: var(q.k) = {dots.var():6.1f}   var(q.k / sqrt(d_k)) = {(dots / d_k**0.5).var():.2f}")

d_k = 256
s = torch.randn(8) * d_k**0.5  # 8 raw scores with std sqrt(256) = 16
print(f"\nsoftmax of 8 UNSCALED scores (std 16): {F.softmax(s, -1)}")
print(f"softmax of the same scores / 16      : {F.softmax(s / d_k**0.5, -1)}")
