"""Deliverable: upload a run's LoRA adapter and merged checkpoint to the Hugging Face Hub.

Needs a Hugging Face token with write access (`hf auth login`, or HF_TOKEN).

    python -m bilingual.hub.push runs/sft-cpt70 --repo <user>/qwen2.5-0.5b-urdu-chat
"""

import argparse
from pathlib import Path

from huggingface_hub import HfApi

from bilingual.hub.model_card import model_card


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--repo", required=True, help="repo for the merged model; the adapter goes to <repo>-lora")
    parser.add_argument("--private", action="store_true")
    args = parser.parse_args()
    api = HfApi()
    for repo, folder in [(args.repo, "merged"), (f"{args.repo}-lora", "adapter")]:
        api.create_repo(repo, private=args.private, exist_ok=True)
        (args.run / folder / "README.md").write_text(model_card(args.run, folder, args.repo), encoding="utf-8")
        api.upload_folder(repo_id=repo, folder_path=args.run / folder, commit_message=f"upload {args.run.name} {folder}")
        print(f"https://huggingface.co/{repo}")


if __name__ == "__main__":
    main()
