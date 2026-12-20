"""Stage 3: LoRA supervised fine-tuning with the ChatML template (loss on assistant tokens only)."""

import argparse
import time

from datasets import load_dataset
from peft import get_peft_model
from trl import SFTConfig, SFTTrainer

from bilingual.config import SEED, SFT
from bilingual.training.common import load_model, load_tokenizer, lora_config, save_run

CHATML_END = "<|im_end|>"
CHATML_TOKENS = ["<|im_start|>", CHATML_END]


def chat_length(tokenizer, row):
    return len(tokenizer.apply_chat_template(row["prompt"] + row["completion"], tokenize=True, return_dict=True)["input_ids"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="hub id or path of the model to fine-tune")
    parser.add_argument("--output", required=True)
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--epochs", type=float, default=1)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--eval-steps", type=int, default=25)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--eval-examples", type=int, default=100)
    parser.add_argument("--limit", type=int, default=0, help="train on a seeded random subset of this many examples")
    args = parser.parse_args()

    tokenizer = load_tokenizer(args.model)
    data = load_dataset("json", data_files={"train": str(SFT / "train.jsonl"), "val": str(SFT / "val.jsonl")})
    data = data.remove_columns([c for c in data["train"].column_names if c not in ("prompt", "completion")])
    data = data.filter(lambda row: chat_length(tokenizer, row) <= args.max_length)
    data["val"] = data["val"].select(range(min(args.eval_examples, len(data["val"]))))
    if args.limit:
        data["train"] = data["train"].shuffle(seed=SEED).select(range(min(args.limit, len(data["train"]))))
    chatml_ids = tokenizer.convert_tokens_to_ids(CHATML_TOKENS)
    model = get_peft_model(load_model(args.model), lora_config(args.rank, chatml_ids))
    # TRL's fused loss reads lm_head.bias, which PEFT's trainable-token wrapper does not expose; Qwen's tied head has none.
    model.get_output_embeddings().bias = None
    model.print_trainable_parameters()

    config = SFTConfig(
        output_dir=args.output,
        max_length=args.max_length,
        completion_only_loss=True,
        eos_token=CHATML_END,
        per_device_train_batch_size=args.batch,
        per_device_eval_batch_size=args.batch,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=0.05,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        bf16=True,
        gradient_checkpointing=True,
        logging_steps=5,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_strategy="no",
        report_to="none",
        seed=SEED,
    )
    trainer = SFTTrainer(model=model, args=config, train_dataset=data["train"], eval_dataset=data["val"], processing_class=tokenizer)
    trainer.log(trainer.evaluate())
    start = time.time()
    trainer.train()
    run_config = {**vars(args), "train_examples": len(data["train"]), "val_examples": len(data["val"]), "seconds": round(time.time() - start)}
    save_run(trainer, tokenizer, args.output, args.model, run_config)


if __name__ == "__main__":
    main()
