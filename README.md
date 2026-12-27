# Urdu BPE Tokenizer and Bilingual Urdu-English Language Model

CS 417 Large Language Models, NUST SEECS, Spring 2026.

**Team**

| Name | CMS ID |
|---|---|
| M. Ali Mubashir | 461155 |
| Rohail Najmi | 481893 |
| Hasaan Hameed | 454987 |

The repository has two parts that share one Urdu corpus:

1. **Assignment 1: Urdu BPE tokenizer.** It contains a 1.3 GB cleaned Urdu corpus and a byte-level BPE tokenizer
   with a 50,000-token vocabulary, written from scratch in Python and compared with GPT-2 and `o200k_base`.
2. **Semester project: bilingual compact language model.** It adapts `Qwen/Qwen2.5-0.5B` into an Urdu-English
   instruction-following assistant using LoRA continual pre-training (CPT) followed by LoRA supervised
   fine-tuning (SFT). Everything runs on a single 6 GB laptop GPU.

## Results

### Semester project

Each CPT run trains on 0.8 M tokens. The four runs differ only in the share of Urdu, with FineWeb English making
up the rest. Perplexity is measured on held-out Urdu and English text. English retention is zero-shot accuracy on
200 ARC-Easy and 200 HellaSwag questions.

| Model | Urdu PPL | English PPL | ARC-Easy | HellaSwag |
|---|---|---|---|---|
| Qwen2.5-0.5B (base) | 13.84 | 21.22 | 0.555 | 0.525 |
| Qwen2.5-0.5B-Instruct | 14.74 | 22.64 | 0.575 | 0.480 |
| `cpt-u50` (50% Urdu) | 9.94 | 21.15 | 0.560 | 0.495 |
| `cpt-u70` (70% Urdu) | 9.47 | 21.26 | 0.555 | 0.525 |
| `cpt-u90` (90% Urdu) | 9.01 | 21.56 | 0.560 | 0.495 |
| `cpt-u100` (100% Urdu) | 8.82 | 22.18 | 0.565 | 0.505 |
| `sft-direct` (SFT on the base model) | 12.36 | 22.07 | 0.635 | 0.505 |
| `sft-cpt70` (SFT on `cpt-u70`, final model) | **9.70** | 21.94 | **0.660** | 0.510 |

- Urdu perplexity keeps falling as the Urdu share rises, from 13.8 to 8.8.
- English perplexity rises by only 4.5%, even at 100% Urdu.
- The 70% mix keeps English at the base model's level and gets most of the Urdu gain.
- SFT on top of the 70% mix keeps that gain: Urdu perplexity is 9.70, against 12.36 when SFT starts from the base
  model.

Generation quality was measured on 60 curated prompts (Urdu and English QA, translation and summarisation) with
greedy decoding:

| Model | Language consistency | Code-switched | Repetitive | chrF++ (all) | chrF++ (Urdu replies) | chrF++ (English replies) |
|---|---|---|---|---|---|---|
| Qwen2.5-0.5B (base) | 71.7% | 18.3% | 36.7% | 12.96 | 4.71 | 19.06 |
| Qwen2.5-0.5B-Instruct | 75.0% | 5.0% | 1.7% | 16.40 | 1.27 | 32.27 |
| `sft-direct` | **100%** | 1.7% | **0.0%** | 27.74 | 19.88 | **34.10** |
| `sft-cpt70` | **100%** | 1.7% | 1.7% | **29.69** | **28.77** | 30.45 |

Both fine-tuned models always reply in the requested language. Running CPT before SFT raises chrF++ on Urdu replies
from 19.9 to 28.8, but most of that gain comes from summaries that copy the source. "Language consistency" checks only the script of a reply, not whether it makes sense.

LLM-as-a-judge (Claude Sonnet 5.6, model names hidden, one pass, overall score out of 10):

| Model | All 60 | Urdu replies | English replies |
|---|---|---|---|
| Qwen2.5-0.5B (base) | 2.90 | 1.13 | 4.67 |
| Qwen2.5-0.5B-Instruct | 3.65 | 1.73 | 5.57 |
| `sft-direct` | 3.38 | 1.40 | 5.37 |
| `sft-cpt70` | 3.25 | 1.53 | 4.97 |

The judge does not find CPT + SFT clearly better than SFT alone, and Urdu replies remain weak for every model.
Scores are in [results/judge_grades.json](results/judge_grades.json). The full write-up is the
[semester project report](report/semester_report.pdf).

The first SFT checkpoints never stopped generating, and 65-75% of their replies looped until the length cap. The
cause was the near-zero probability the base model gives the `<|im_end|>` stop token. Training the ChatML token
embeddings during SFT fixed it. The analysis and the before/after numbers are in
[results/repetition_fix.md](results/repetition_fix.md) and in [docs/DECISION.md](docs/DECISION.md) (D27).

The loss curves and the Urdu-share trade-off plot are in [results/figures](results/figures). The raw model replies
are in [results/generations](results/generations).

### Assignment 1

| | |
|---|---|
| Corpus | 1,298.9 MB of cleaned Urdu text (287,963 documents, 163.7 M words) from VOA Urdu (self-scraped), Urdu Wikipedia, Urdu Wikisource and MADLAD-400 |
| Split | 98 / 1 / 1 by document, seed 42 |
| Tokenizer | Byte-level BPE: 256 bytes, `<|endoftext|>` and 49,743 merges, for 50,000 tokens |
| Fertility | 1.22 tokens per Urdu word, against 3.07 for the Qwen2.5 tokenizer |

Sources, licences and cleaning statistics are in [docs/DATA_CARD.md](docs/DATA_CARD.md). The tokenizer analysis is
in [report/report.pdf](report/report.pdf).

<!--HF-->Model weights: [merged](https://huggingface.co/bowserrx/qwen2.5-0.5b-urdu-english) and [LoRA adapter](https://huggingface.co/bowserrx/qwen2.5-0.5b-urdu-english-lora).<!--/HF-->

## Method (semester project)

- **Data.**
  - Urdu CPT text: the Assignment 1 corpus, cleaned again, with MinHash near-duplicate removal across the splits.
  - English replay text: a FineWeb `sample-10BT` subset.
  - SFT set: 8,602 bilingual instructions drawn from urdu-instruct, Aya (Urdu), XL-Sum (Urdu) and Dolly. It is
    filtered for reply language and decontaminated against the evaluation prompts.
- **CPT.**
  - LoRA rank 64 on all attention and MLP projections.
  - Packed 1,024-token blocks.
  - The same token budget for each of the four Urdu shares.
- **SFT.**
  - LoRA rank 32 with the ChatML template, and loss on assistant tokens only.
  - The `<|im_start|>` and `<|im_end|>` embedding rows are also trainable.
  - 3,000 training examples, one epoch.
- **Evaluation.**
  - Perplexity on held-out text and English multiple-choice retention.
  - Generation on 60 curated prompts, scored with automatic metrics: language consistency, code-switching,
    repetition and chrF++.
  - LLM-as-a-judge scoring of every reply on correctness, instruction following, fluency and language consistency.

[docs/PROJECT.md](docs/PROJECT.md) covers the data sources, hyperparameters, compute and full pipeline.
[docs/DECISION.md](docs/DECISION.md) lists every design decision with its reasons and the alternatives that were
rejected.

## Repository structure

```
collection/   scrapers and dataset downloaders (Assignment 1)
cleaning/     normalization, cleaning and train/val/test split (Assignment 1)
tokenizer/    BPE implementation, training and corpus encoding (Assignment 1)
analysis/     tokenizer analysis scripts (Assignment 1)
bilingual/    semester project
  data/         Urdu cleaning, English replay, CPT mixes, SFT set
  training/     LoRA CPT and SFT
  evaluation/   perplexity, English benchmarks, generation, metrics, judge, plots
  demo/         Gradio chat demo
  hub/          Hugging Face upload script
  pipeline.sh   runs every experiment in order (resumable)
results/      evaluation outputs, figures and model generations
docs/         architecture, plan, decision log, data card, project overview
report/       Assignment 1 and semester project reports
models/       trained tokenizer (urdu_bpe.merges)
tests/        unit tests
data/, runs/  generated data and checkpoints (not tracked)
```

## Setup

You need Python 3.14.

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt             # Assignment 1
pip install -r bilingual/requirements.txt   # semester project (CUDA 12.8 wheels)
```

## Reproducing the semester project

```bash
gdown --folder https://drive.google.com/drive/folders/1yp_-1ByzBAsViIvB4an8etXKOQI0CGNU -O data/final
python -m bilingual.data.clean_urdu
python -m bilingual.data.english_replay
python -m bilingual.data.build_cpt tokenize
python -m bilingual.data.build_sft
bash bilingual/pipeline.sh                  # CPT ablation, SFT, evaluation and figures
python -m bilingual.demo.app                # chat with runs/sft-cpt70/merged
```

The LLM judge (`bilingual.evaluation.judge`) needs Anthropic API credentials, and the Hub upload
(`bilingual.hub.push`) needs a Hugging Face token.

## Reproducing Assignment 1

```bash
# Collect raw text (VOA takes about 4 hours; downloads are cached in data/downloads/)
python -m collection.scrape_voa
python -m collection.download_wikimedia
python -m collection.download_madlad

# Clean, split and report statistics
python -m cleaning.clean_corpus
python -m cleaning.split_corpus
python -m cleaning.corpus_stats

# Train the tokenizer and encode the corpus
python -m tokenizer.train_tokenizer         # data/final/train.txt -> models/urdu_bpe.merges
python -m tokenizer.encode_corpus           # -> data/final/{train,val}.bin (uint16)

# Analysis
python -m analysis.merges_report
python -m analysis.compare_tokenizers
python -m analysis.failure_cases

# Tests
python -m unittest discover tests
python -m tests.compare_trainers --merges 5000
```

Tokenizer training is deterministic, and every script accepts `--help`.

```python
from tokenizer.bpe import BPETokenizer

tokenizer = BPETokenizer.load("models/urdu_bpe.merges")
ids = tokenizer.encode("اردو ایک خوبصورت زبان ہے۔")
text = tokenizer.decode(ids)
```

The tokenizer and normalizer use only the Python standard library, `regex`, `numpy`, `tqdm`, `requests` and
`beautifulsoup4`. `tiktoken` is used only for the comparison.

## Licence notes

The SFT mixture includes XL-Sum (CC BY-NC-SA 4.0), so the fine-tuned checkpoints are for non-commercial use only.
[docs/DATA_CARD.md](docs/DATA_CARD.md) lists the licence of each corpus source.
