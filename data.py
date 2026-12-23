"""Random (B, T) training batches cut from the tokenized .bin files."""
from pathlib import Path

import numpy as np
import torch

DATA = Path(__file__).parent / "data"


def get_batch(split, batch_size, block_size, device="cuda"):
    # memmap: the OS maps the file into memory and reads only the pages we touch.
    # Re-opened on every call so pages don't pile up in RAM over a long run.
    data = np.memmap(DATA / f"{split}.bin", dtype=np.uint16, mode="r")
    ix = torch.randint(len(data) - block_size - 1, (batch_size,))  # random window starts
    x = torch.stack([torch.from_numpy(data[i : i + block_size].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(data[i + 1 : i + 1 + block_size].astype(np.int64)) for i in ix])
    if device == "cuda":
        # pinned (page-locked) RAM lets the copy to the GPU run asynchronously
        x, y = x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
    return x, y


class ShuffledLoader:
    """Covers the whole split: cut it into non-overlapping T-token chunks, shuffle their order once per epoch,
    then hand them out B at a time. Every token is seen exactly once per epoch (random windows miss ~40%)."""

    def __init__(self, split, batch_size, block_size, seed=0, device="cuda"):
        self.path, self.B, self.T, self.seed, self.device = DATA / f"{split}.bin", batch_size, block_size, seed, device
        n_tokens = len(np.memmap(self.path, dtype=np.uint16, mode="r"))
        self.n_chunks = (n_tokens - 1) // block_size  # -1: every chunk needs one extra token for its targets
        self.epoch, self.pos = 0, 0
        self.perm = self._shuffle()

    def _shuffle(self):
        g = torch.Generator().manual_seed(self.seed + self.epoch)  # a different but reproducible order per epoch
        return torch.randperm(self.n_chunks, generator=g)

    def next_batch(self):
        if self.pos + self.B > self.n_chunks:  # epoch finished: reshuffle
            self.epoch, self.pos = self.epoch + 1, 0
            self.perm = self._shuffle()
        starts = self.perm[self.pos : self.pos + self.B] * self.T
        self.pos += self.B
        data = np.memmap(self.path, dtype=np.uint16, mode="r")
        x = torch.stack([torch.from_numpy(data[i : i + self.T].astype(np.int64)) for i in starts])
        y = torch.stack([torch.from_numpy(data[i + 1 : i + 1 + self.T].astype(np.int64)) for i in starts])
        if self.device == "cuda":
            x, y = x.pin_memory().to("cuda", non_blocking=True), y.pin_memory().to("cuda", non_blocking=True)
        return x, y

    def state_dict(self):  # saved in checkpoints so --resume continues the same epoch at the same place
        return {"epoch": self.epoch, "pos": self.pos}

    def load_state_dict(self, s):
        self.epoch, self.pos = s["epoch"], s["pos"]
        self.perm = self._shuffle()


if __name__ == "__main__":
    from bpe_tokenizer import BPETokenizer

    tok = BPETokenizer.load(Path(__file__).parent / "tokenizer" / "bpe_4096.json")
    for split in ("train", "val"):
        n = len(np.memmap(DATA / f"{split}.bin", dtype=np.uint16, mode="r"))
        print(f"{split}: {n:,} tokens")

    torch.manual_seed(0)
    x, y = get_batch("train", batch_size=4, block_size=8)
    print("\nx shape:", tuple(x.shape), x.dtype, x.device)
    print("x[0]:", x[0].tolist())
    print("y[0]:", y[0].tolist())
    print("\nthe 8 training examples hidden in row 0:")
    for t in range(8):
        ctx, target = x[0, : t + 1].tolist(), y[0, t].item()
        print(f"  {tok.decode(ctx)!r:45} -> {tok.decode([target])!r}")
