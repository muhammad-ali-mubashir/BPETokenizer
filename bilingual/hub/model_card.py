import json

from bilingual.config import BASE_MODEL, SYSTEM_PROMPT


def model_card(run, folder, repo):
    config = json.loads((run / "run_config.json").read_text())
    kind = "LoRA adapter" if folder == "adapter" else "merged checkpoint"
    usage = (
        f'model = AutoModelForCausalLM.from_pretrained("{repo}")\ntokenizer = AutoTokenizer.from_pretrained("{repo}")'
        if folder == "merged"
        else f'model = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained("{config["model"]}"), "{repo}-lora")'
    )
    return f"""---
base_model: {BASE_MODEL}
language: [ur, en]
library_name: {"peft" if folder == "adapter" else "transformers"}
license: apache-2.0
tags: [urdu, bilingual, continual-pretraining, sft, lora, qwen2.5]
---

# {repo.split("/")[-1]} ({kind})

Qwen2.5-0.5B adapted into a bilingual Urdu–English assistant: LoRA continual pre-training on a
cleaned Urdu corpus with a 30% English (FineWeb) replay buffer, followed by LoRA SFT on a bilingual
instruction set with the ChatML template. Course project (CS 417, NUST SEECS).

## Usage

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
{usage}
messages = [{{"role": "system", "content": "{SYSTEM_PROMPT}"}},
            {{"role": "user", "content": "پاکستان کا دارالحکومت کون سا شہر ہے؟"}}]
```

Stop generation on `<|im_end|>`.

## Training configuration

```json
{json.dumps(config, indent=2)}
```

## Limitations

A 0.5B model: it hallucinates facts, especially in Urdu, and can drift into English or repeat itself
in long answers. Do not use it for anything that needs reliable information.
"""
