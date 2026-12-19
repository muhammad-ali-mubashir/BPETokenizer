"""Stage 1: tokenize the cleaned corpora with the Qwen tokenizer and build packed CPT mixes.

`tokenize` writes one flat token stream per language and split (documents joined by EOS).
`mix` cuts a fixed token budget at a given Urdu share from the *prefixes* of those streams,
so mixes with different shares differ only in the ratio, never in which documents come first.
"""

import argparse
import json

import numpy as np
from tqdm import tqdm
from transformers import AutoTokenizer

from bilingual.config import BASE_MODEL, CPT, ENGLISH, SEED, URDU

BLOCK = 1024
LANGUAGES = {"urdu": URDU, "english": ENGLISH}


def stream_path(language, split):
    return CPT / f"{language}_{split}.npy"


def mix_path(name):
    return CPT / f"mix_{name}.npy"


def tokenize_file(tokenizer, path, max_tokens):
    tokens, total = [], 0
    with path.open(encoding="utf-8") as lines:
        for line in tqdm(lines, desc=path.name, unit=" docs"):
            ids = tokenizer(json.loads(line)["text"], add_special_tokens=False)["input_ids"] + [tokenizer.eos_token_id]
            tokens.append(np.asarray(ids, np.uint32))
            total += len(ids)
            if total >= max_tokens:
                break
    return np.concatenate(tokens)


def tokenize(max_train_tokens, max_val_tokens):
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    CPT.mkdir(parents=True, exist_ok=True)
    stats = {}
    for language, folder in LANGUAGES.items():
        for split, budget in [("train", max_train_tokens), ("val", max_val_tokens)]:
            tokens = tokenize_file(tokenizer, folder / f"{split}.jsonl", budget)
            np.save(stream_path(language, split), tokens)
            stats[f"{language}_{split}"] = int(len(tokens))
    (CPT / "token_stats.json").write_text(json.dumps(stats, indent=2))
    print(stats)


def blocks(tokens, count):
    if count * BLOCK > len(tokens):
        raise ValueError(f"need {count * BLOCK} tokens, stream has {len(tokens)}")
    return tokens[: count * BLOCK].reshape(count, BLOCK)


def build_mix(urdu, english, total_tokens, urdu_share, seed=SEED):
    total_blocks = total_tokens // BLOCK
    urdu_blocks = round(total_blocks * urdu_share)
    parts = [blocks(urdu, urdu_blocks), blocks(english, total_blocks - urdu_blocks)]
    mix = np.concatenate([part for part in parts if len(part)])
    return mix[np.random.default_rng(seed).permutation(len(mix))]


def mix(name, total_tokens, urdu_share):
    urdu = np.load(stream_path("urdu", "train"), mmap_mode="r")
    english = np.load(stream_path("english", "train"), mmap_mode="r")
    result = build_mix(urdu, english, total_tokens, urdu_share)
    np.save(mix_path(name), result)
    print(f"{name}: {result.shape[0]} blocks of {BLOCK}, urdu share {urdu_share}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    tokenize_parser = commands.add_parser("tokenize")
    tokenize_parser.add_argument("--max-train-tokens", type=int, default=12_000_000)
    tokenize_parser.add_argument("--max-val-tokens", type=int, default=400_000)
    mix_parser = commands.add_parser("mix")
    mix_parser.add_argument("--name", required=True)
    mix_parser.add_argument("--tokens", type=int, required=True)
    mix_parser.add_argument("--urdu-share", type=float, required=True)
    args = parser.parse_args()
    if args.command == "tokenize":
        tokenize(args.max_train_tokens, args.max_val_tokens)
    else:
        mix(args.name, args.tokens, args.urdu_share)


if __name__ == "__main__":
    main()
