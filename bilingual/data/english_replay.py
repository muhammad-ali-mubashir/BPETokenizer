"""Stage 1: English replay buffer from FineWeb (sample-10BT), streamed so only the rows used are fetched."""

import argparse
import json

from datasets import load_dataset
from tqdm import tqdm

from bilingual.config import ENGLISH
from bilingual.data.clean_urdu import exact_key, letter_share, remove_noise, strip_markup

MIN_LANGUAGE_SCORE = 0.95
MIN_CHARS = 500
MAX_CHARS = 20_000


def clean_english(text):
    text = remove_noise(strip_markup(text))
    lines = (" ".join(line.split()) for line in text.split("\n"))
    return "\n".join(line for line in lines if line and letter_share(line) >= 0.5)


def usable(row, text):
    return row["language"] == "en" and row["language_score"] >= MIN_LANGUAGE_SCORE and MIN_CHARS <= len(text) <= MAX_CHARS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-docs", type=int, default=20_000)
    parser.add_argument("--val-docs", type=int, default=1_000)
    args = parser.parse_args()
    ENGLISH.mkdir(parents=True, exist_ok=True)
    stream = load_dataset("HuggingFaceFW/fineweb", name="sample-10BT", split="train", streaming=True)
    targets = [("val", args.val_docs), ("train", args.train_docs)]
    seen, rows = set(), iter(stream)
    for split, wanted in targets:
        with (ENGLISH / f"{split}.jsonl").open("w", encoding="utf-8") as out, tqdm(total=wanted, desc=split) as bar:
            written = 0
            while written < wanted:
                row = next(rows)
                text = clean_english(row["text"])
                key = exact_key(text)
                if not usable(row, text) or key in seen:
                    continue
                seen.add(key)
                out.write(json.dumps({"text": text, "url": row["url"]}, ensure_ascii=False) + "\n")
                written += 1
                bar.update()


if __name__ == "__main__":
    main()
