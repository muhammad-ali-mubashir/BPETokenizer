"""Stage 4: generate replies to the curated bilingual prompts with the ChatML template."""

import argparse
import json
from pathlib import Path

import torch

from bilingual.config import RESULTS, SYSTEM_PROMPT
from bilingual.evaluation.models import resolve
from bilingual.training.common import load_model, load_tokenizer

PROMPTS = Path(__file__).with_name("prompts.jsonl")
STOP_TOKENS = ["<|im_end|>", "<|endoftext|>"]


def load_prompts():
    return [json.loads(line) for line in PROMPTS.read_text(encoding="utf-8").splitlines() if line.strip()]


def chat_messages(user_text, history=()):
    return [{"role": "system", "content": SYSTEM_PROMPT}, *history, {"role": "user", "content": user_text}]


@torch.no_grad()
def reply(model, tokenizer, messages, max_new_tokens=256):
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to("cuda")
    output = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        repetition_penalty=1.1,
        eos_token_id=tokenizer.convert_tokens_to_ids(STOP_TOKENS),
        pad_token_id=tokenizer.pad_token_id,
    )
    return tokenizer.decode(output[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True).strip()


def generations_path(name):
    return RESULTS / "generations" / f"{name}.jsonl"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    prompts = load_prompts()[: args.limit or None]
    for name in args.models:
        path = resolve(name)
        model, tokenizer = load_model(path).eval(), load_tokenizer(path)
        out = generations_path(name)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as file:
            for item in prompts:
                answer = reply(model, tokenizer, chat_messages(item["prompt"]))
                file.write(json.dumps({**item, "model": name, "response": answer}, ensure_ascii=False) + "\n")
        print(f"{name}: {len(prompts)} replies -> {out}")
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
