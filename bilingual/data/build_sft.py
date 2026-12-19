"""Stage 1: curate the bilingual SFT set (prompt/completion in ChatML message form).

Sources (all open):
- Urdu: large-traversaal/urdu-instruct (CC BY-SA 4.0), CohereLabs/aya_dataset Urdu (Apache 2.0, human-written),
  XL-Sum Urdu (CC BY-NC-SA 4.0) turned into Urdu summarization instructions.
- English: databricks/databricks-dolly-15k (CC BY-SA 3.0), human-written.

Quality filters: length bounds, script check (Urdu targets must be Urdu unless the prompt asks for English),
Pashto rejection, exact de-duplication, and decontamination against the evaluation prompts.
"""

import argparse
import json
import random
import tarfile
from collections import Counter

import regex
from datasets import load_dataset
from huggingface_hub import hf_hub_download

from bilingual.config import SEED, SFT, SYSTEM_PROMPT
from bilingual.data.clean_urdu import exact_key, remove_noise, strip_markup
from bilingual.evaluation.auto_metrics import reply_language
from bilingual.evaluation.generate import load_prompts
from cleaning.normalize import normalize

PASHTO_ONLY = regex.compile(r"[ښږځڅګېۍ]")
ASKS_FOR_ENGLISH = regex.compile(r"(?i)\b(?:to|into|in) english\b|انگریزی میں|انگریزی ترجمہ")
ASKS_FOR_URDU = regex.compile(r"(?i)\b(?:to|into|in) urdu\b|اردو میں|اردو ترجمہ")
WORD = regex.compile(r"\w+")

MIN_RESPONSE_CHARS = 2
MAX_PROMPT_CHARS = 3_000
MAX_RESPONSE_CHARS = 2_000
SUMMARY_PROMPTS = [
    "درج ذیل خبر کا ایک دو جملوں میں خلاصہ لکھیں:\n\n{text}",
    "اس متن کا مختصر خلاصہ کریں:\n\n{text}",
    "مندرجہ ذیل مضمون کا خلاصہ بیان کریں:\n\n{text}",
]
XLSUM_MAX_ARTICLE_CHARS = 1_800


def clean_text(text, urdu):
    text = remove_noise(strip_markup(text)).strip()
    return normalize(text) if urdu else text


def expected_language(prompt):
    if ASKS_FOR_ENGLISH.search(prompt):
        return "en"
    if ASKS_FOR_URDU.search(prompt):
        return "ur"
    return reply_language(prompt)


def example(prompt, response, source, category):
    return {"source": source, "category": category, "language": expected_language(prompt), "prompt_text": prompt, "response": response}


def urdu_instruct():
    for row in load_dataset("large-traversaal/urdu-instruct", split="train"):
        yield example(clean_text(row["instruction"], True), clean_text(row["output"], True), "urdu-instruct", row["category"])


def aya_urdu():
    for row in load_dataset("CohereLabs/aya_dataset", split="train").filter(lambda r: r["language"] == "Urdu"):
        yield example(clean_text(row["inputs"], True), clean_text(row["targets"], True), "aya", "human")


def xlsum_urdu(limit):
    archive = hf_hub_download("csebuetnlp/xlsum", "data/urdu_XLSum_v2.0.tar.bz2", repo_type="dataset")
    rng = random.Random(SEED)
    with tarfile.open(archive) as tar:
        member = next(m for m in tar.getmembers() if m.name.endswith("urdu_train.jsonl"))
        rows = [json.loads(line) for line in tar.extractfile(member)]
    rng.shuffle(rows)
    count = 0
    for row in rows:
        article = clean_text(row["text"], True)
        if len(article) > XLSUM_MAX_ARTICLE_CHARS or len(article) < 300:
            continue
        template = rng.choice(SUMMARY_PROMPTS)
        yield example(template.format(text=article), clean_text(row["summary"], True), "xlsum", "summarization")
        count += 1
        if count >= limit:
            return


def dolly():
    for row in load_dataset("databricks/databricks-dolly-15k", split="train"):
        prompt = row["instruction"].strip()
        if row["context"].strip():
            prompt = f"{prompt}\n\n{row['context'].strip()}"
        yield example(clean_text(prompt, False), clean_text(row["response"], False), "dolly", row["category"])


def passes_quality(item):
    prompt, response = item["prompt_text"], item["response"]
    if not prompt or len(response) < MIN_RESPONSE_CHARS:
        return False
    if len(prompt) > MAX_PROMPT_CHARS or len(response) > MAX_RESPONSE_CHARS:
        return False
    if PASHTO_ONLY.search(prompt + response):
        return False
    return len(response) < 20 or reply_language(response) == item["language"]


def trigrams(text):
    words = WORD.findall(text.lower())
    return {tuple(words[i : i + 3]) for i in range(len(words) - 2)}


def contamination_index():
    grams = set()
    for item in load_prompts():
        grams |= trigrams(item["prompt"]) | trigrams(item["reference"])
    return grams


def is_contaminated(item, eval_grams, threshold=0.5):
    grams = trigrams(item["prompt_text"] + " " + item["response"])
    overlap = len(grams & eval_grams)
    if len(grams) < 20:
        return bool(grams) and overlap / len(grams) >= threshold
    return overlap >= 10


def as_chat(item):
    return {
        "prompt": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": item["prompt_text"]}],
        "completion": [{"role": "assistant", "content": item["response"]}],
        "source": item["source"],
        "category": item["category"],
        "language": item["language"],
    }


def curate(stream, quota, seen, eval_grams, stats, rng):
    pool = []
    for item in stream:
        stats[item["source"]]["raw"] += 1
        if not passes_quality(item):
            stats[item["source"]]["quality"] += 1
            continue
        key = exact_key(item["prompt_text"] + "\n" + item["response"])
        if key in seen:
            stats[item["source"]]["duplicate"] += 1
            continue
        if is_contaminated(item, eval_grams):
            stats[item["source"]]["contaminated"] += 1
            continue
        seen.add(key)
        pool.append(item)
    rng.shuffle(pool)
    return pool[:quota]


def balanced_by_category(items, quota, rng):
    by_category = {}
    for item in items:
        by_category.setdefault(item["category"], []).append(item)
    share = quota // len(by_category)
    chosen = [item for group in by_category.values() for item in group[:share]]
    leftovers = [item for group in by_category.values() for item in group[share:]]
    rng.shuffle(leftovers)
    return chosen + leftovers[: quota - len(chosen)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--urdu-instruct", type=int, default=4_000)
    parser.add_argument("--aya", type=int, default=600)
    parser.add_argument("--xlsum", type=int, default=800)
    parser.add_argument("--dolly", type=int, default=3_600)
    parser.add_argument("--val", type=int, default=300)
    args = parser.parse_args()
    rng = random.Random(SEED)
    seen, eval_grams = set(), contamination_index()
    stats = {source: Counter() for source in ["urdu-instruct", "aya", "xlsum", "dolly"]}
    examples = []
    examples += balanced_by_category(curate(urdu_instruct(), 10**9, seen, eval_grams, stats, rng), args.urdu_instruct, rng)
    examples += curate(aya_urdu(), args.aya, seen, eval_grams, stats, rng)
    examples += curate(xlsum_urdu(args.xlsum * 2), args.xlsum, seen, eval_grams, stats, rng)
    examples += balanced_by_category(curate(dolly(), 10**9, seen, eval_grams, stats, rng), args.dolly, rng)
    rng.shuffle(examples)
    SFT.mkdir(parents=True, exist_ok=True)
    splits = {"val": examples[: args.val], "train": examples[args.val :]}
    for split, items in splits.items():
        with (SFT / f"{split}.jsonl").open("w", encoding="utf-8") as out:
            for item in items:
                out.write(json.dumps(as_chat(item), ensure_ascii=False) + "\n")
    summary = {
        "filters": {source: dict(counts) for source, counts in stats.items() if counts},
        "train": dict(Counter(f"{i['source']}/{i['language']}" for i in splits["train"])),
        "train_categories": dict(Counter(f"{i['source']}/{i['category']}" for i in splits["train"])),
        "val": len(splits["val"]),
    }
    (SFT / "stats.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
