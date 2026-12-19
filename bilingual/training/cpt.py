"""Stage 2: LoRA continual pre-training (next-token prediction) on a packed Urdu–English mix."""

import argparse
import time

import numpy as np
import torch
from peft import get_peft_model
from torch.utils.data import Dataset
from transformers import Trainer, TrainingArguments

from bilingual.config import BASE_MODEL, SEED
from bilingual.data.build_cpt import BLOCK, mix_path, stream_path
from bilingual.training.common import load_model, load_tokenizer, lora_config, save_run


class Blocks(Dataset):
    def __init__(self, blocks):
        self.blocks = blocks

    def __len__(self):
        return len(self.blocks)

    def __getitem__(self, index):
        ids = torch.from_numpy(np.asarray(self.blocks[index], dtype=np.int64))
        return {"input_ids": ids, "labels": ids}


def validation_blocks(language, count):
    tokens = np.load(stream_path(language, "val"), mmap_mode="r")
    return Blocks(tokens[: count * BLOCK].reshape(count, BLOCK))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mix", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--rank", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--eval-blocks", type=int, default=32)
    parser.add_argument("--eval-steps", type=int, default=15)
    parser.add_argument("--max-steps", type=int, default=-1)
    args = parser.parse_args()

    tokenizer = load_tokenizer(BASE_MODEL)
    model = get_peft_model(load_model(BASE_MODEL), lora_config(args.rank))
    model.print_trainable_parameters()
    train = Blocks(np.load(mix_path(args.mix), mmap_mode="r"))
    evaluation = {language: validation_blocks(language, args.eval_blocks) for language in ["urdu", "english"]}

    training_args = TrainingArguments(
        output_dir=args.output,
        per_device_train_batch_size=args.batch,
        per_device_eval_batch_size=args.batch,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=0.05,
        weight_decay=0.0,
        num_train_epochs=1,
        max_steps=args.max_steps,
        bf16=True,
        gradient_checkpointing=True,
        logging_steps=5,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_strategy="no",
        report_to="none",
        seed=SEED,
        dataloader_num_workers=0,
    )
    trainer = Trainer(model=model, args=training_args, train_dataset=train, eval_dataset=evaluation)
    trainer.log(trainer.evaluate())
    start = time.time()
    trainer.train()
    config = {**vars(args), "train_blocks": len(train), "block": BLOCK, "seconds": round(time.time() - start)}
    save_run(trainer, tokenizer, args.output, BASE_MODEL, config)


if __name__ == "__main__":
    main()
