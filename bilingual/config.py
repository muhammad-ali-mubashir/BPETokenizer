from pathlib import Path

BASE_MODEL = "Qwen/Qwen2.5-0.5B"
INSTRUCT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

ASSIGNMENT1_SPLITS = Path("data/final")
DATA = Path("data/llm")
URDU = DATA / "urdu"
ENGLISH = DATA / "english"
CPT = DATA / "cpt"
SFT = DATA / "sft"

RUNS = Path("runs")
RESULTS = Path("results")

END_OF_TEXT = "<|endoftext|>"
SEED = 42

SYSTEM_PROMPT = (
    "You are a helpful bilingual assistant for Urdu and English. "
    "Reply in the language the user writes in, unless they ask for a translation or another language."
)
