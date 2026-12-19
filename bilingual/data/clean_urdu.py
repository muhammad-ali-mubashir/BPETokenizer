"""Stage 1: re-clean the Assignment 1 Urdu splits for continual pre-training.

Adds what Assignment 1 did not do: HTML/URL stripping, malformed-Unicode and
noisy-symbol removal, a document quality filter and near-duplicate removal
(MinHash LSH) across all three splits, so no val/test document leaks into train.
"""

import argparse
import hashlib
import html
import json
import zlib
from collections import defaultdict
from multiprocessing import Pool

import numpy as np
import regex
from tqdm import tqdm

from bilingual.config import ASSIGNMENT1_SPLITS, END_OF_TEXT, SEED, URDU
from cleaning.normalize import normalize

SPLITS = ["val", "test", "train"]

HTML_TAG = regex.compile(r"<\s*/?\s*[a-zA-Z][^<>\n]{0,300}>")
URL = regex.compile(r"(?:https?://|www\.)\S+")
EMAIL = regex.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
MALFORMED = regex.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f�\p{Co}\p{Cs}\p{Cn}]")
SYMBOLS = regex.compile(r"\p{So}")
REPEATED_MARK = regex.compile(r"([\p{P}\p{S}])\1{3,}")
LETTER = regex.compile(r"\p{L}")
ARABIC_LETTER = regex.compile(r"(?=\p{L})\p{Arabic}")
WORD = regex.compile(r"\w+")

MIN_LINE_LETTER_SHARE = 0.5
MIN_DOC_URDU_SHARE = 0.5
MIN_DOC_CHARS = 200

SHINGLE = 5
PERMUTATIONS = 64
BANDS = 8
NEAR_DUPLICATE_JACCARD = 0.8
PRIME = (1 << 31) - 1
_rng = np.random.default_rng(SEED)
HASH_A = _rng.integers(1, PRIME, PERMUTATIONS, dtype=np.uint64)
HASH_B = _rng.integers(0, PRIME, PERMUTATIONS, dtype=np.uint64)


def strip_markup(text):
    if "&" in text:
        text = html.unescape(text)
    text = HTML_TAG.sub(" ", text)
    text = URL.sub(" ", text)
    return EMAIL.sub(" ", text)


def remove_noise(text):
    text = MALFORMED.sub("", text)
    text = SYMBOLS.sub("", text)
    return REPEATED_MARK.sub(r"\1\1\1", text)


def letter_share(line):
    visible = sum(1 for char in line if not char.isspace())
    return len(LETTER.findall(line)) / visible if visible else 0.0


def urdu_share(text):
    letters = LETTER.findall(text)
    return len(ARABIC_LETTER.findall(text)) / len(letters) if letters else 0.0


def clean_document(text):
    text = normalize(remove_noise(strip_markup(text)))
    return "\n".join(line for line in text.split("\n") if letter_share(line) >= MIN_LINE_LETTER_SHARE)


def passes_quality(text):
    return len(text) >= MIN_DOC_CHARS and urdu_share(text) >= MIN_DOC_URDU_SHARE


def exact_key(text):
    return hashlib.blake2b(" ".join(WORD.findall(text)).encode(), digest_size=16).digest()


def minhash(text):
    words = WORD.findall(text)
    word_hashes = np.fromiter((zlib.crc32(word.encode()) for word in words), np.uint64, len(words))
    if len(word_hashes) < SHINGLE:
        word_hashes = np.pad(word_hashes, (0, SHINGLE - len(word_hashes)))
    shingles = np.zeros(len(word_hashes) - SHINGLE + 1, np.uint64)
    for offset in range(SHINGLE):
        shingles = (shingles * np.uint64(1_000_003) + word_hashes[offset : len(shingles) + offset]) % np.uint64(PRIME)
    return ((shingles[:, None] * HASH_A + HASH_B) % np.uint64(PRIME)).min(axis=0)


class NearDuplicateIndex:
    def __init__(self):
        self.buckets = defaultdict(list)
        self.signatures = []

    def bands(self, signature):
        rows = PERMUTATIONS // BANDS
        return [(band, signature[band * rows : (band + 1) * rows].tobytes()) for band in range(BANDS)]

    def is_duplicate(self, signature):
        for key in self.bands(signature):
            for other in self.buckets.get(key, ()):
                if np.mean(self.signatures[other] == signature) >= NEAR_DUPLICATE_JACCARD:
                    return True
        return False

    def add(self, signature):
        index = len(self.signatures)
        self.signatures.append(signature)
        for key in self.bands(signature):
            self.buckets[key].append(index)


def read_documents(path):
    buffer = ""
    with path.open(encoding="utf-8") as file:
        while chunk := file.read(1 << 22):
            buffer += chunk
            *documents, buffer = buffer.split(END_OF_TEXT)
            yield from documents
    if buffer.strip():
        yield buffer


def process(text):
    cleaned = clean_document(text)
    if not passes_quality(cleaned):
        return len(text), cleaned, None, None
    return len(text), cleaned, exact_key(cleaned), minhash(cleaned)


def record(stats, step, chars):
    stats[step]["docs"] += 1
    stats[step]["chars"] += chars


def clean_split(split, pool, seen, index, limit):
    stats = defaultdict(lambda: {"docs": 0, "chars": 0})
    documents = read_documents(ASSIGNMENT1_SPLITS / f"{split}.txt")
    if limit:
        documents = (doc for _, doc in zip(range(limit), documents))
    with (URDU / f"{split}.jsonl").open("w", encoding="utf-8") as out:
        for raw_chars, text, key, signature in tqdm(pool.imap(process, documents, chunksize=64), desc=split, unit=" docs"):
            record(stats, "input", raw_chars)
            if key is None:
                record(stats, "removed_quality", raw_chars)
                continue
            if key in seen:
                record(stats, "removed_exact_duplicate", raw_chars)
                continue
            seen.add(key)
            if index.is_duplicate(signature):
                record(stats, "removed_near_duplicate", raw_chars)
                continue
            index.add(signature)
            record(stats, "kept", len(text))
            out.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")
    return dict(stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=0, help="documents per split, 0 for all")
    args = parser.parse_args()
    URDU.mkdir(parents=True, exist_ok=True)
    seen, index, stats = set(), NearDuplicateIndex(), {}
    with Pool() as pool:
        for split in SPLITS:
            stats[split] = clean_split(split, pool, seen, index, args.limit)
            print(split, json.dumps(stats[split]))
    (URDU / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
