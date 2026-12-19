"""Stage 4: LLM-as-a-Judge scoring of the generated replies with Claude.

Needs Anthropic credentials (`ant auth login`, or ANTHROPIC_API_KEY). Each reply is graded
independently against the prompt and a reference answer; the judge never sees model names.
Scores are cached per (model, prompt id), so an interrupted run resumes where it stopped.
"""

import argparse
import json
from collections import defaultdict
from statistics import mean

import anthropic
from pydantic import BaseModel, Field

from bilingual.config import RESULTS
from bilingual.evaluation.generate import generations_path

JUDGE_MODEL = "claude-opus-5-5"
CRITERIA = ["correctness", "instruction_following", "fluency", "language_consistency"]

RUBRIC = """You are grading one reply from a small bilingual Urdu-English assistant.

Task type: {task}
Expected reply language: {language_name}

User prompt:
<prompt>
{prompt}
</prompt>

Reference answer (one acceptable answer, not the only one):
<reference>
{reference}
</reference>

Reply to grade:
<reply>
{response}
</reply>

Score each criterion from 1 (very poor) to 5 (excellent):
- correctness: factual accuracy / faithfulness to the source text; penalise hallucinated facts.
- instruction_following: does it do exactly what was asked (e.g. a two-sentence summary, a translation only)?
- fluency: grammatical, natural text in the reply's language; penalise repetition loops and garbled text.
- language_consistency: written in the expected language, without unwanted switching to another language or script.
Then give an overall score from 1 to 10. Keep the rationale to one or two sentences."""


class Grade(BaseModel):
    correctness: int = Field(ge=1, le=5)
    instruction_following: int = Field(ge=1, le=5)
    fluency: int = Field(ge=1, le=5)
    language_consistency: int = Field(ge=1, le=5)
    overall: int = Field(ge=1, le=10)
    rationale: str


def grade(client, row):
    prompt = RUBRIC.format(
        task=row["task"],
        language_name={"ur": "Urdu", "en": "English"}[row["language"]],
        prompt=row["prompt"],
        reference=row["reference"],
        response=row["response"] or "(empty reply)",
    )
    response = client.beta.messages.parse(
        model=JUDGE_MODEL,
        max_tokens=16000,
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        output_config={"effort": "low"},
        messages=[{"role": "user", "content": prompt}],
        output_format=Grade,
    )
    if response.stop_reason == "refusal":
        return None
    return response.parsed_output.model_dump()


def summarize(grades):
    buckets = defaultdict(list)
    for item in grades:
        buckets["all"].append(item)
        buckets[item["task"]].append(item)
        buckets[f"reply_{item['language']}"].append(item)
    return {
        bucket: {"n": len(items), **{key: round(mean(i["grade"][key] for i in items), 2) for key in CRITERIA + ["overall"]}}
        for bucket, items in buckets.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+")
    args = parser.parse_args()
    client = anthropic.Anthropic()
    cache_path = RESULTS / "judge_grades.json"
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    summary = {}
    for name in args.models:
        rows = [json.loads(line) for line in generations_path(name).read_text(encoding="utf-8").splitlines()]
        graded = cache.setdefault(name, {})
        for row in rows:
            if row["id"] not in graded:
                result = grade(client, row)
                if result is not None:
                    graded[row["id"]] = {"task": row["task"], "language": row["language"], "grade": result}
                    cache_path.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
        summary[name] = summarize(graded.values())
        print(name, json.dumps(summary[name]["all"]))
    (RESULTS / "judge_summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
