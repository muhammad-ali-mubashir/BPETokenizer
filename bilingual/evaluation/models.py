from bilingual.config import BASE_MODEL, INSTRUCT_MODEL, RUNS

MODELS = {
    "qwen-base": BASE_MODEL,
    "qwen-instruct": INSTRUCT_MODEL,
}


def resolve(name):
    """A short model name (qwen-base, qwen-instruct, or a run folder name under runs/) to a loadable path."""
    if name in MODELS:
        return MODELS[name]
    return str(RUNS / name / "merged")
