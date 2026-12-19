"""Stage 4: reference-based and language metrics that need no judge.

- language consistency: the reply is written in the expected language (by Arabic-script letter share)
- code-switching: share of replies that mix languages heavily (15-85% of words in Arabic script)
- chrF++ against the reference for translation and summarization
- repetition: share of replies whose 4-grams repeat (degenerate loops)
"""

import argparse
import json
from collections import defaultdict

import regex
from sacrebleu.metrics import CHRF

from bilingual.config import RESULTS
from bilingual.evaluation.generate import generations_path

LETTER = regex.compile(r"\p{L}")
ARABIC_LETTER = regex.compile(r"(?=\p{L})\p{Arabic}")
WORD = regex.compile(r"\p{L}[\p{L}\p{M}]*")
CHRF_PLUS = CHRF(word_order=2)


def arabic_share(text):
    letters = LETTER.findall(text)
    return len(ARABIC_LETTER.findall(text)) / len(letters) if letters else 0.0


def reply_language(text):
    return "ur" if arabic_share(text) >= 0.5 else "en"


def is_code_switched(text):
    words = WORD.findall(text)
    if not words:
        return False
    urdu_words = sum(1 for word in words if ARABIC_LETTER.match(word))
    return 0.15 < urdu_words / len(words) < 0.85


def is_repetitive(text, threshold=0.3):
    words = text.split()
    grams = [tuple(words[i : i + 4]) for i in range(len(words) - 3)]
    return len(grams) >= 8 and 1 - len(set(grams)) / len(grams) >= threshold


def score(rows):
    buckets = defaultdict(list)
    for row in rows:
        buckets["all"].append(row)
        buckets[row["task"]].append(row)
        buckets[f"reply_{row['language']}"].append(row)
    summary = {}
    for bucket, items in buckets.items():
        entry = {
            "n": len(items),
            "language_consistency": round(sum(reply_language(r["response"]) == r["language"] for r in items) / len(items), 3),
            "code_switched": round(sum(is_code_switched(r["response"]) for r in items) / len(items), 3),
            "repetitive": round(sum(is_repetitive(r["response"]) for r in items) / len(items), 3),
            "empty": round(sum(not r["response"].strip() for r in items) / len(items), 3),
        }
        referenced = [r for r in items if r["task"] in ("translation", "summarization")]
        if referenced:
            entry["chrf"] = round(CHRF_PLUS.corpus_score([r["response"] for r in referenced], [[r["reference"] for r in referenced]]).score, 2)
        summary[bucket] = entry
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+")
    args = parser.parse_args()
    results = {}
    for name in args.models:
        rows = [json.loads(line) for line in generations_path(name).read_text(encoding="utf-8").splitlines()]
        results[name] = score(rows)
        print(name, json.dumps(results[name]["all"]))
    (RESULTS / "auto_metrics.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
