"""Stage 4 / Q1: English capability retention, measured as zero-shot multiple-choice accuracy.

Each choice is scored by the summed log-probability of its tokens given the question,
divided by its length in characters (the `acc_norm` convention of lm-evaluation-harness).
"""

import argparse
import json

import torch
from datasets import load_dataset

from bilingual.config import BASE_MODEL, RESULTS
from bilingual.evaluation.models import resolve
from bilingual.training.common import load_model, load_tokenizer


def arc_easy(limit):
    rows = load_dataset("allenai/ai2_arc", "ARC-Easy", split="test").select(range(limit))
    for row in rows:
        yield f"Question: {row['question']}\nAnswer:", [" " + c for c in row["choices"]["text"]], row["choices"]["label"].index(row["answerKey"])


def hellaswag(limit):
    rows = load_dataset("Rowan/hellaswag", split="validation").select(range(limit))
    for row in rows:
        context = f"{row['activity_label']}: {row['ctx_a']} {row['ctx_b'].capitalize()}".strip()
        yield context, [" " + ending for ending in row["endings"]], int(row["label"])


TASKS = {"arc_easy": arc_easy, "hellaswag": hellaswag}


@torch.no_grad()
def choice_scores(model, tokenizer, context, choices):
    context_ids = tokenizer(context, add_special_tokens=False)["input_ids"]
    choice_ids = [tokenizer(choice, add_special_tokens=False)["input_ids"] for choice in choices]
    longest = max(len(ids) for ids in choice_ids)
    rows = [context_ids + ids + [tokenizer.pad_token_id] * (longest - len(ids)) for ids in choice_ids]
    logits = model(input_ids=torch.tensor(rows, device="cuda")).logits.float()
    log_probs = torch.log_softmax(logits, dim=-1)
    scores = []
    for row, (ids, choice) in enumerate(zip(choice_ids, choices)):
        positions = torch.arange(len(context_ids) - 1, len(context_ids) - 1 + len(ids), device="cuda")
        targets = torch.tensor(ids, device="cuda")
        scores.append(log_probs[row, positions, targets].sum().item() / len(choice))
    return scores


def accuracy(model, tokenizer, task, limit):
    correct = total = 0
    for context, choices, answer in TASKS[task](limit):
        scores = choice_scores(model, tokenizer, context, choices)
        correct += int(max(range(len(scores)), key=scores.__getitem__) == answer)
        total += 1
    return round(correct / total, 4)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+")
    parser.add_argument("--limit", type=int, default=500)
    args = parser.parse_args()
    tokenizer = load_tokenizer(BASE_MODEL)
    path = RESULTS / "english_bench.json"
    results = json.loads(path.read_text()) if path.exists() else {}
    RESULTS.mkdir(exist_ok=True)
    for name in args.models:
        model = load_model(resolve(name)).eval()
        results[name] = {task: accuracy(model, tokenizer, task, args.limit) for task in TASKS}
        print(name, results[name])
        path.write_text(json.dumps(results, indent=2))
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
