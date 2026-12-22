"""Phase 1: download TinyStories (V2, GPT-4-generated) and print basic stats."""
from pathlib import Path
from huggingface_hub import hf_hub_download

DATA = Path(__file__).parent / "data"
REPO = "roneneldan/TinyStories"
FILES = {"train": "TinyStoriesV2-GPT4-train.txt", "val": "TinyStoriesV2-GPT4-valid.txt"}
SEP = "<|endoftext|>"  # marks the end of each story in the raw files

def download():
    DATA.mkdir(exist_ok=True)
    paths = {}
    for split, name in FILES.items():
        paths[split] = Path(hf_hub_download(REPO, name, repo_type="dataset", local_dir=DATA))
    return paths

def stats(path):
    text = path.read_text(encoding="utf-8")
    stories = [s.strip() for s in text.split(SEP) if s.strip()]
    chars = sorted(set(text))
    lens = sorted(len(s) for s in stories)
    print(f"{path.name}: {path.stat().st_size/2**20:,.0f} MiB | {len(text):,} chars | "
          f"{len(stories):,} stories | median {lens[len(lens)//2]} chars/story | "
          f"{len(chars)} unique chars")
    return stories, chars

if __name__ == "__main__":
    paths = download()
    val_stories, _ = stats(paths["val"])
    _, chars = stats(paths["train"])
    print("\nexample story:\n" + val_stories[0])
    print("\nnon-ASCII chars in train:", [c for c in chars if ord(c) > 127][:40])
