# Semester Project: Bilingual (Urdu–English) Compact LM

Adapts `Qwen/Qwen2.5-0.5B` (base) into a bilingual Urdu–English instruction-following assistant
via LoRA continual pre-training (CPT) and LoRA supervised fine-tuning (SFT). The Urdu corpus is
the Assignment 1 corpus (`data/final/{train,val,test}.txt`).

All project code lives in `bilingual/`; the Assignment 1 code (`collection/`, `cleaning/`,
`tokenizer/`, `analysis/`) is unchanged and reused (`cleaning.normalize`).

## Pipeline

```
data/final/*.txt ──clean_urdu──► data/llm/urdu/*.jsonl ─┐
FineWeb sample-10BT ──english_replay──► data/llm/english ├─build_cpt tokenize──► data/llm/cpt/{lang}_{split}.npy
                                                          │                         │ build_cpt mix (budget, urdu share)
                                                          │                         ▼
                                                          │                 data/llm/cpt/mix_<name>.npy ──cpt──► runs/cpt-<name>/{adapter,merged}
urdu-instruct, Aya-ur, XL-Sum-ur, Dolly ──build_sft──► data/llm/sft/{train,val}.jsonl ──sft──► runs/sft-<name>/{adapter,merged}
                                                                                                │
prompts.jsonl (60 curated) ──generate──► results/generations ──auto_metrics / judge──► results/*.json
val streams ──perplexity / english_bench──► results/*.json ──plots──► results/figures
```

| Module | Responsibility |
|---|---|
| `bilingual/config.py` | Model ids, paths, seed, the shared system prompt |
| `bilingual/data/clean_urdu.py` | HTML/URL/e-mail stripping, malformed-Unicode and symbol noise removal, Assignment 1 `normalize`, line and document quality filters, exact + MinHash-LSH near-duplicate removal across splits (val/test first, so no leakage into train) |
| `bilingual/data/english_replay.py` | Streams FineWeb `sample-10BT`, keeps high-confidence English documents, de-duplicates |
| `bilingual/data/build_cpt.py` | Tokenizes each language once into a flat EOS-separated stream; cuts packed 1,024-token mixes at a given token budget and Urdu share from stream prefixes |
| `bilingual/data/build_sft.py` | Curates and formats the bilingual SFT set (ChatML prompt/completion), decontaminated against the evaluation prompts |
| `bilingual/training/cpt.py` | LoRA CPT with `transformers.Trainer`; logs Urdu and English validation loss separately |
| `bilingual/training/sft.py` | LoRA SFT with `trl.SFTTrainer`, completion-only loss, `<|im_end|>` as EOS |
| `bilingual/evaluation/*` | Perplexity, English multiple-choice retention, generation, automatic metrics, LLM-as-a-judge, plots |
| `bilingual/demo/app.py` | Gradio streaming chat demo |
| `bilingual/hub/push.py` | Uploads adapter + merged checkpoint with a model card |

## Run naming

- `cpt-u50`, `cpt-u70`, `cpt-u90`, `cpt-u100`: CPT with 50/70/90/100% Urdu tokens at an identical token budget (Q1).
- `sft-direct`: SFT applied to the untouched base model (Q2 baseline).
- `sft-cpt70`: SFT applied to the merged `cpt-u70` checkpoint (the final model; Q2 treatment).
