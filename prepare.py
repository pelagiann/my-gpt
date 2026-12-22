"""Tokenize TinyStories once and save the token ids as flat uint16 binary files."""
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from bpe_tokenizer import EOT, BPETokenizer

ROOT = Path(__file__).parent
DATA = ROOT / "data"
TOK_PATH = ROOT / "tokenizer" / "bpe_4096.json"
SPLITS = {"train": "TinyStoriesV2-GPT4-train.txt", "val": "TinyStoriesV2-GPT4-valid.txt"}
STORIES_PER_JOB = 5_000

tok = None  # one tokenizer per worker process (each builds its own cache)


def init_worker():
    global tok
    tok = BPETokenizer.load(TOK_PATH)


def encode_stories(stories):
    ids = []
    for s in stories:
        ids.extend(tok.encode(s))
        ids.append(tok.special[EOT])  # mark the end of every story
    return np.array(ids, dtype=np.uint16)


def story_batches(path, block_chars=8_000_000):
    """Stream the file in blocks and yield lists of complete stories (never load 2.2 GB at once)."""
    batch, rest = [], ""
    with open(path, encoding="utf-8") as f:
        while block := f.read(block_chars):
            parts = (rest + block).split(EOT)
            rest = parts.pop()  # last piece may be cut mid-story: keep it for the next block
            batch.extend(p.strip() for p in parts if p.strip())
            while len(batch) >= STORIES_PER_JOB:
                yield batch[:STORIES_PER_JOB]
                batch = batch[STORIES_PER_JOB:]
    if rest.strip():
        batch.append(rest.strip())
    if batch:
        yield batch


if __name__ == "__main__":  # required on Windows: worker processes re-import this file
    workers = max(1, os.cpu_count() - 2)
    for split, name in SPLITS.items():
        out_path = DATA / f"{split}.bin"
        t, n_tokens, n_chars = time.perf_counter(), 0, 0
        with Pool(workers, initializer=init_worker) as pool, open(out_path, "wb") as out:
            # imap keeps the original order, so stories stay in file order
            for arr in pool.imap(encode_stories, story_batches(DATA / name)):
                arr.tofile(out)  # raw bytes: 2 per token
                n_tokens += len(arr)
        dt = time.perf_counter() - t
        print(f"{split}: {n_tokens:,} tokens -> {out_path.name} "
              f"({out_path.stat().st_size / 2**20:,.0f} MiB) in {dt:.0f}s with {workers} workers")
