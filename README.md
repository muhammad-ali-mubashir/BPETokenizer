# Urdu BPE Tokenizer from Scratch

CS 417 Large Language Models, Assignment 1. NUST SEECS, Spring 2026.

This repository builds a byte-level Byte-Pair Encoding (BPE) tokenizer for Urdu without using any tokenizer library. It covers three parts:

1. **Corpus:** collect and clean at least 500 MB of Urdu text, then split it into train, validation and test sets.
2. **Tokenizer:** implement byte-level BPE in plain Python and train a 50,000-token vocabulary.
3. **Analysis:** study the learned vocabulary and compare it with GPT-2 and `o200k_base`.

The corpus and tokenizer are the inputs to Assignment 2, which trains a GPT-style model on them.

The semester project (`bilingual/`) reuses the corpus to adapt Qwen2.5-0.5B into a bilingual Urdu–English assistant through continual pre-training and instruction tuning. See [docs/PROJECT.md](docs/PROJECT.md) and [report/project_report.pdf](report/project_report.pdf).

## Documentation

| Document | Contents |
|---|---|
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | System design: components, data formats, data flow |
| [docs/PLAN.md](docs/PLAN.md) | Phased implementation plan |
| [docs/DECISION.md](docs/DECISION.md) | Every design decision, with reasons and rejected alternatives |
| [docs/DATA_CARD.md](docs/DATA_CARD.md) | Corpus sources, licences, statistics and known biases |
| [docs/PROJECT.md](docs/PROJECT.md) | Semester project: pipeline, data, hyperparameters, how to reproduce |

## Repository Structure

```
docs/         architecture, plan, decision log and data card
collection/   scrapers and dataset downloaders
cleaning/     normalization, cleaning and train/val/test split
tokenizer/    BPE implementation, training and corpus encoding
analysis/     Part C analysis scripts
bilingual/    semester project: data, CPT, SFT, evaluation, demo
tests/        unit tests
models/       trained tokenizer (urdu_bpe.merges)
report/       final report
data/         generated data (not tracked)
```

## Setup

You need Python 3.14.

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

Run every command from the repository root.

```bash
# 1. Collect raw text (VOA takes ~4 hours; downloads are cached in data/downloads/)
python -m collection.scrape_voa
python -m collection.download_wikimedia
python -m collection.download_madlad

# 2. Clean, split and report statistics
python -m cleaning.clean_corpus
python -m cleaning.split_corpus
python -m cleaning.corpus_stats

# 3. Train the tokenizer and encode the corpus
python -m tokenizer.train_tokenizer
python -m tokenizer.encode_corpus

# 4. Part C analysis (needs data/final/test.txt)
python -m analysis.merges_report        # Q1
python -m analysis.compare_tokenizers   # Q2
python -m analysis.failure_cases        # Q3

# Tests
python -m unittest discover tests
python -m tests.compare_trainers --merges 5000
```

### Rebuilding the tokenizer from `train.txt`

Place `train.txt` and `val.txt` in `data/final/`, then run:

```bash
python -m tokenizer.train_tokenizer   # data/final/train.txt -> models/urdu_bpe.merges (49,743 merges)
python -m tokenizer.encode_corpus     # data/final/{train,val}.txt -> data/final/{train,val}.bin
```

Training is deterministic, so the same `train.txt` always gives the same merges. Every script takes `--help`. For example, `--input` and `--merges` let you train on a smaller file.

To load the tokenizer in code:

```python
from tokenizer.bpe import BPETokenizer

tokenizer = BPETokenizer.load("models/urdu_bpe.merges")
ids = tokenizer.encode("اردو ایک خوبصورت زبان ہے۔")
text = tokenizer.decode(ids)
```

## Outputs

| File | Description | Location |
|---|---|---|
| `models/urdu_bpe.merges` | 49,743 merges in learned order | Repository |
| `train.txt`, `val.txt`, `test.txt` | Cleaned corpus splits | Shared drive |
| `train.bin`, `val.bin` | Token IDs as flat `uint16` NumPy arrays | Shared drive |

## Rules

- The tokenizer and normalizer are written from scratch.
- Allowed in the implementation: the Python standard library, `regex`, `numpy`, `tqdm`, `requests` and `beautifulsoup4`.
- `tiktoken` is used only for the Part C comparison.
