# SFT Repetition Fix: Before and After

The first `sft-direct` and `sft-cpt70` checkpoints never ended their replies. Every evaluation reply ran to the
256-token cap and most fell into a loop. The cause and the fix are recorded in `docs/DECISION.md` (D27).

## Cause

- Generation settings were correct: greedy decoding, `repetition_penalty` 1.1, and `<|im_end|>` and `<|endoftext|>`
  as stop tokens.
- The chat template and the loss mask were correct: `<|im_end|>` was part of the training labels.
- The base model gives `<|im_end|>` a probability of about 1e-9 at the end of a reply (18–22 nats of loss). LoRA on
  the attention and MLP projections only raised it to about 2e-4 in 188 steps (9–11 nats). The models therefore never
  chose to stop. On 30 held-out replies the old `sft-cpt70` put the stop token first 0 times, against 18 for
  Qwen2.5-0.5B-Instruct.

## Fix

The embedding rows for `<|im_start|>` and `<|im_end|>` are now trained alongside the LoRA adapters (PEFT
`trainable_token_indices`). The embeddings are tied, so this also trains their output logits. That adds 1,792
trainable parameters. Both SFT runs were retrained with otherwise identical settings, and the evaluation was
repeated with unchanged generation settings.

## Results (60 curated prompts, greedy decoding)

| Model | Repetitive | Language consistency | Code-switched | chrF++ | Replies at the length cap |
|---|---|---|---|---|---|
| `sft-direct`, before | 75.0% | 90.0% | 6.7% | 19.66 | 60 / 60 |
| `sft-direct`, after | **0.0%** | **100%** | 1.7% | **27.74** | 1 / 60 |
| `sft-cpt70`, before | 65.0% | 91.7% | 3.3% | 19.95 | 60 / 60 |
| `sft-cpt70`, after | **1.7%** | **100%** | 1.7% | **29.69** | 2 / 60 |
| Qwen2.5-0.5B-Instruct (reference) | 1.7% | 75.0% | 5.0% | 16.40 | 1 / 60 |

chrF++ by task:

| Model | Translation, before | Translation, after | Summarisation, before | Summarisation, after |
|---|---|---|---|---|
| `sft-direct` | 5.76 | 17.82 | 29.13 | 30.51 |
| `sft-cpt70` | 5.69 | 17.57 | 29.60 | 33.09 |

Retraining left perplexity unchanged and slightly improved English retention:

| Model | Urdu PPL (before / after) | English PPL (before / after) | ARC-Easy (before / after) | HellaSwag (before / after) |
|---|---|---|---|---|
| `sft-direct` | 12.36 / 12.36 | 22.04 / 22.07 | 0.615 / 0.635 | 0.505 / 0.505 |
| `sft-cpt70` | 9.70 / 9.70 | 21.89 / 21.94 | 0.615 / 0.660 | 0.515 / 0.510 |

A reply is repetitive when at least 30% of its word 4-grams (and at least 8 of them) are repeats. Language
consistency is the share of replies written in the language the prompt asks for.
