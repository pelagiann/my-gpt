# my-gpt

A small GPT-style language model built from scratch in PyTorch. It has its own byte-level BPE tokenizer, data pipeline, transformer, training loop, text-generation strategies and KV cache, and it was trained on the TinyStories dataset on a single laptop GPU. The model writes short, coherent children's stories. The project was built step by step to understand how large language models work from the inside, with each piece measured against simpler baselines along the way.
