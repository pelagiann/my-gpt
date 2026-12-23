"""Type a prompt, get a story. Change settings with commands.

  .venv\\Scripts\\python.exe play.py

Commands:  :temp 0.8   :top_p 0.9   :top_k 40   :len 200   :greedy   :sample   :settings   :quit
"""
from pathlib import Path

import torch

from bpe_tokenizer import EOT, BPETokenizer
from gpt import load_model

CKPT = "runs/gpt_6L_384_epoch/ckpt.pt"
tok = BPETokenizer.load(Path(__file__).parent / "tokenizer" / "bpe_4096.json")
model = load_model(Path(__file__).parent / CKPT)
eos = tok.special[EOT]
s = {"temperature": 0.8, "top_p": 0.9, "top_k": None, "len": 200, "greedy": False}

print(f"Loaded {CKPT}. Type the start of a story (e.g. 'Once upon a time, a dog named Max').")
print("Commands: :temp X  :top_p X  :top_k N  :len N  :greedy  :sample  :settings  :quit\n")
while True:
    try:
        line = input("> ").strip()
    except (EOFError, KeyboardInterrupt):
        break
    if not line:
        continue
    if line.startswith(":"):
        cmd, *val = line[1:].split()
        if cmd == "quit":
            break
        elif cmd == "temp":
            s["temperature"] = float(val[0])
        elif cmd == "top_p":
            s["top_p"] = None if val[0] == "off" else float(val[0])
        elif cmd == "top_k":
            s["top_k"] = None if val[0] == "off" else int(val[0])
        elif cmd == "len":
            s["len"] = int(val[0])
        elif cmd in ("greedy", "sample"):
            s["greedy"] = cmd == "greedy"
        print("settings:", s)
        continue
    idx = torch.tensor([tok.encode(line)], device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = model.generate(idx, s["len"], temperature=s["temperature"], top_k=s["top_k"], top_p=s["top_p"],
                             greedy=s["greedy"], use_cache=True, eos_id=eos)
    print(line + tok.decode(out[0, idx.shape[1]:].tolist()).split(EOT)[0] + "\n")
