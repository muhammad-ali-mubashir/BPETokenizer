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
| `bilingual/training/sft.py` | LoRA SFT with `trl.SFTTrainer`, completion-only loss, `<|im_end|>` as EOS, trainable ChatML token embeddings |
| `bilingual/evaluation/*` | Perplexity, English multiple-choice retention, generation, automatic metrics, LLM-as-a-judge, plots |
| `bilingual/demo/app.py` | Gradio streaming chat demo |
| `bilingual/hub/push.py` | Uploads adapter + merged checkpoint with a model card |

## Run naming

- `cpt-u50`, `cpt-u70`, `cpt-u90`, `cpt-u100`: CPT with 50/70/90/100% Urdu tokens at an identical token budget (Q1).
- `sft-direct`: SFT applied to the untouched base model (Q2 baseline).
- `sft-cpt70`: SFT applied to the merged `cpt-u70` checkpoint (the final model; Q2 treatment).

## Reproducing

Install the project dependencies (CUDA 12.8 wheels) and fetch the Assignment 1 corpus splits:

```bash
pip install -r bilingual/requirements.txt
gdown --folder https://drive.google.com/drive/folders/1yp_-1ByzBAsViIvB4an8etXKOQI0CGNU -O data/final
```

Then run each stage from the repository root:

```bash
python -m bilingual.data.clean_urdu          # data/final -> data/llm/urdu/{val,test,train}.jsonl + stats.json
python -m bilingual.data.english_replay      # FineWeb replay buffer -> data/llm/english/{val,train}.jsonl
python -m bilingual.data.build_cpt tokenize  # -> data/llm/cpt/{urdu,english}_{train,val}.npy
python -m bilingual.data.build_sft           # -> data/llm/sft/{train,val}.jsonl + stats.json
bash bilingual/pipeline.sh                   # CPT ablation, SFT, evaluation and figures (resumable)
python -m bilingual.evaluation.judge qwen-base qwen-instruct sft-direct sft-cpt70   # needs Anthropic credentials
python -m bilingual.demo.app                 # Gradio chat on runs/sft-cpt70/merged
python -m bilingual.hub.push runs/sft-cpt70 --repo <user>/qwen2.5-0.5b-urdu-english   # needs a Hugging Face token
python -m unittest discover tests
```

`bilingual/__init__.py` disables the Hub kernel integration (`USE_HUB_KERNELS=NO`; its Liger kernels need
Triton, which has no Windows build) and the Xet transfer backend, which stalled on this machine.

## Data

| Set | Source | Licence | Size used |
|---|---|---|---|
| Urdu CPT | Assignment 1 corpus (VOA Urdu, Urdu Wikipedia, Urdu Wikisource, MADLAD-400 ur), re-cleaned by `clean_urdu` | per Assignment 1 data card | 279,539 train docs (767 M chars) kept; first 12.0 M Qwen tokens tokenized |
| English replay | `HuggingFaceFW/fineweb` `sample-10BT` | ODC-By 1.0 | 12,000 train + 1,000 val docs (8.6 M + 0.4 M tokens) |
| Urdu SFT | `large-traversaal/urdu-instruct` | CC BY-SA 4.0 | 3,864 (balanced over 7 categories) |
| Urdu SFT | `CohereLabs/aya_dataset` (Urdu, human-written) | Apache 2.0 | 484 |
| Urdu SFT | `csebuetnlp/xlsum` Urdu, recast as summarisation instructions | CC BY-NC-SA 4.0 | 779 |
| English SFT | `databricks/databricks-dolly-15k` | CC BY-SA 3.0 | 3,475 (balanced over 8 categories) |

Because of XL-Sum, the SFT mixture (and so the fine-tuned checkpoints) is restricted to non-commercial use.

Cleaning (`data/llm/urdu/stats.json`): of 282,203 training documents, 1,117 failed the quality filter
(under 200 characters or under 50% Urdu letters after line filtering), 1,544 were near-duplicates
(MinHash-LSH, Jaccard ≥ 0.8, including 4 test documents near-identical to validation documents) and 3 exact
duplicates. Val and test are cleaned first and train is deduplicated against them, so no held-out document
leaks into CPT.

SFT curation (`data/llm/sft/stats.json`): every example must reply in the expected language (Urdu prompts get
Urdu replies unless the instruction asks for a translation), fall within length bounds and contain no Pashto-only
letters (Aya's Urdu split mixes in Pashto). Any example sharing word trigrams with an evaluation prompt is dropped
(77 removed).

Tokenizer fertility on 300 validation documents: Qwen2.5 spends 3.07 tokens per Urdu word against 1.29 per
English word; the Assignment 1 BPE needs 1.22 per Urdu word. A fixed token budget therefore covers about 2.4×
fewer Urdu words than English words.

## Compute

One RTX 3050 Laptop GPU (6 GB). Under sustained load it delivered about 2.4 TFLOPS in bf16 matrix multiplies
(the laptop throttles the GPU clock), so training runs at about 300 tokens/s. The experiment budget follows from
that: each CPT run sees 0.8 M tokens (98 optimizer steps of 8 × 1,024 tokens) and each SFT run 3,000 examples.

## Hyperparameters

| | CPT | SFT |
|---|---|---|
| Method | LoRA on all attention + MLP projections | LoRA on all attention + MLP projections |
| Rank / alpha / dropout | 64 / 128 / 0.05 (35.2 M trainable params) | 32 / 64 / 0.05 (17.6 M) |
| Trainable tokens | none | `<|im_start|>`, `<|im_end|>` embedding rows (tied with the LM head) |
| Sequence | packed 1,024-token blocks, EOS between documents | ChatML conversation, ≤ 1,024 tokens, loss on assistant tokens only |
| Batch | 1 × 8 accumulation = 8,192 tokens/step | 1 × 16 accumulation = 16 conversations/step |
| Optimiser | AdamW, lr 2e-4, cosine, 5% warm-up | AdamW, lr 2e-4, cosine, 5% warm-up, 1 epoch |
| Precision | bf16, gradient checkpointing | bf16, gradient checkpointing |
| Validation | 32 Urdu + 32 English held-out blocks every 15 steps | 100 held-out conversations every 40 steps |
