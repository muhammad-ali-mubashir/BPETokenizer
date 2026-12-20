import json
from pathlib import Path

import torch
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def lora_config(rank, trainable_token_ids=None):
    return LoraConfig(
        r=rank,
        lora_alpha=2 * rank,
        lora_dropout=0.05,
        target_modules=LORA_TARGETS,
        trainable_token_indices=trainable_token_ids,
        task_type="CAUSAL_LM",
    )


def load_model(name):
    return AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda")


def save_run(trainer, tokenizer, output, base_name, config):
    output = Path(output)
    trainer.model.save_pretrained(output / "adapter")
    tokenizer.save_pretrained(output / "adapter")
    (output / "log_history.json").write_text(json.dumps(trainer.state.log_history, indent=2))
    (output / "run_config.json").write_text(json.dumps(config, indent=2))
    merged = trainer.model.merge_and_unload()
    merged.save_pretrained(output / "merged")
    tokenizer.save_pretrained(output / "merged")
    (output / "merged" / "base_model.txt").write_text(base_name)


def load_tokenizer(name):
    return AutoTokenizer.from_pretrained(name)
