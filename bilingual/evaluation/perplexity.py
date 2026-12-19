"""Stage 4: token-level perplexity on the held-out Urdu and English validation streams.

All models share the Qwen2.5 tokenizer, so token perplexities are directly comparable.
"""

import argparse
import json
import math

import numpy as np
import torch

from bilingual.config import RESULTS
from bilingual.data.build_cpt import BLOCK, stream_path
from bilingual.evaluation.models import resolve
from bilingual.training.common import load_model


@torch.no_grad()
def mean_loss(model, blocks, batch):
    total, count = 0.0, 0
    for start in range(0, len(blocks), batch):
        ids = torch.from_numpy(np.asarray(blocks[start : start + batch], dtype=np.int64)).to("cuda")
        logits = model(input_ids=ids).logits[:, :-1].float()
        losses = torch.nn.functional.cross_entropy(logits.transpose(1, 2), ids[:, 1:], reduction="sum")
        total += losses.item()
        count += ids[:, 1:].numel()
    return total / count


def evaluate(name, blocks_per_language, batch):
    model = load_model(resolve(name)).eval()
    result = {}
    for language in ["urdu", "english"]:
        tokens = np.load(stream_path(language, "val"), mmap_mode="r")
        blocks = tokens[: blocks_per_language * BLOCK].reshape(blocks_per_language, BLOCK)
        loss = mean_loss(model, blocks, batch)
        result[language] = {"loss": round(loss, 4), "perplexity": round(math.exp(loss), 3)}
    del model
    torch.cuda.empty_cache()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+")
    parser.add_argument("--blocks", type=int, default=200, help="blocks of 1024 tokens per language")
    parser.add_argument("--batch", type=int, default=2)
    args = parser.parse_args()
    path = RESULTS / "perplexity.json"
    results = json.loads(path.read_text()) if path.exists() else {}
    RESULTS.mkdir(exist_ok=True)
    for name in args.models:
        results[name] = evaluate(name, args.blocks, args.batch)
        print(name, results[name])
        path.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
