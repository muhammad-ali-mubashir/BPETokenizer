"""Stage 4: loss on the assistant replies of the held-out SFT conversations, per reply language."""

import argparse
import json
import math
from collections import defaultdict

import torch

from bilingual.config import RESULTS, SFT
from bilingual.evaluation.models import resolve
from bilingual.training.common import load_model, load_tokenizer


def completion_tokens(tokenizer, row):
    prompt = tokenizer.apply_chat_template(row["prompt"], tokenize=True, add_generation_prompt=True, return_dict=True)["input_ids"]
    full = tokenizer.apply_chat_template(row["prompt"] + row["completion"], tokenize=True, return_dict=True)["input_ids"]
    return full, len(prompt)


@torch.no_grad()
def reply_loss(model, tokenizer, rows):
    totals = defaultdict(lambda: [0.0, 0])
    for row in rows:
        ids, start = completion_tokens(tokenizer, row)
        inputs = torch.tensor([ids], device="cuda")
        logits = model(input_ids=inputs).logits[0, start - 1 : -1].float()
        loss = torch.nn.functional.cross_entropy(logits, inputs[0, start:], reduction="sum")
        for key in ("all", row["language"]):
            totals[key][0] += loss.item()
            totals[key][1] += len(ids) - start
    return {key: {"loss": round(s / n, 4), "perplexity": round(math.exp(s / n), 3), "tokens": n} for key, (s, n) in totals.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+")
    parser.add_argument("--max-length", type=int, default=1024)
    args = parser.parse_args()
    rows = [json.loads(line) for line in (SFT / "val.jsonl").read_text(encoding="utf-8").splitlines()]
    out = RESULTS / "sft_loss.json"
    results = json.loads(out.read_text()) if out.exists() else {}
    for name in args.models:
        path = resolve(name)
        model, tokenizer = load_model(path).eval(), load_tokenizer(path)
        kept = [row for row in rows if len(completion_tokens(tokenizer, row)[0]) <= args.max_length]
        results[name] = reply_loss(model, tokenizer, kept)
        print(name, json.dumps(results[name]))
        out.write_text(json.dumps(results, indent=2))
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
