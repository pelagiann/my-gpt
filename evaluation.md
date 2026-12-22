# Evaluation: GPT 6L-6H-384 (12.3M params, 492M tokens)

Produced by `evaluate.py` (full output: `runs/gpt_6L_384/eval.txt`).

## Loss
- **Val loss over the whole val set: 1.300** (5.58M tokens), perplexity 3.67.
- **Context helps, up to about one story.** With 1 token of context the loss is 3.67 (bigram level). With 16 tokens it's 1.65, with 64 tokens 1.25, and from about 100 tokens on it stays flat at about 1.20. A median story is about 180 tokens, so tokens further back usually belong to a different, unrelated story.

![loss by position](assets/loss_by_position.png)

## Embeddings
The model learned meaning from usage alone. Nearest neighbours by cosine similarity:
- **`dog`**: dogs, cat, Spot, puppy
- **`red`**: yellow, pink, blue, green
- **`Lily`**: Sara, Anna, Mia (other girls' names)
- **`ran`**: runs, run, running, walked, raced
- **`mom`**: Mom, mommy, mother, mum, dad
- **`happy`**: glad, happily, cheerful, plus its opposite, `sad`. Opposites appear in the same contexts ("felt very ___"), so usage-based embeddings put them close together.

## Attention heads
- **Layer 1, head 0 resolves pronouns:** `She` → `Lily` (0.70), `He` → `Tom` (0.63).
- **Layer 1, head 2 matches quotes:** the closing `!"` → `said` (0.86).
- **Layer 0, head 4 is a local, previous-token head:** 0.42 of its weight goes to the previous token on average.
- **Many later heads put 0.2–0.37 of their weight on token 0.** This is an "attention sink": softmax weights must sum to 1, so a head with nothing useful to look at parks its weight on the first token.

## Strengths
- Coherent 150–250-token stories with dialogue, a problem and a moral.
- Cause and effect: "dropped the glass" → "broke into many pieces… She started to cry."
- Characters stay consistent: all 20 of 20 sampled stories kept using the introduced name (Mia).
- Correct pronouns for the characters it introduces.

## Failures
- **No arithmetic:** "three apples, ate one, now had" → "three apples". "2 + 2" → "10. It is 10. It is 10…" (a greedy loop).
- **Nothing outside TinyStories:** "The capital of France is" → "a bit scary… a friendly captain". Code becomes a story.
- **Occasional slips:** repeated sentences under greedy decoding, broken words at temperature 1, and a plot thread that gets dropped ("they forgot about the cake").
