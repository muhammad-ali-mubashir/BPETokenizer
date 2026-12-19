#!/usr/bin/env bash
# Runs every experiment in order; finished stages are skipped, so the script can be restarted.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-venv/Scripts/python.exe}
export PYTHONIOENCODING=utf-8 HF_HUB_OFFLINE=1
TOKENS=${TOKENS:-800000}
SFT_LIMIT=${SFT_LIMIT:-3000}

for pair in u50:0.5 u70:0.7 u90:0.9 u100:1.0; do
    name=${pair%%:*}
    [ -f data/llm/cpt/mix_$name.npy ] || $PY -m bilingual.data.build_cpt mix --name "$name" --tokens "$TOKENS" --urdu-share "${pair##*:}"
done

cpt() { [ -d runs/cpt-$1/merged ] || $PY -m bilingual.training.cpt --mix "$1" --output runs/cpt-$1; }
sft() { [ -d runs/$2/merged ] || $PY -m bilingual.training.sft --model "$1" --output runs/$2 --limit "$SFT_LIMIT" --eval-steps 40; }

cpt u70
sft runs/cpt-u70/merged sft-cpt70
sft Qwen/Qwen2.5-0.5B sft-direct
for name in u50 u90 u100; do cpt $name; done

MODELS="qwen-base qwen-instruct cpt-u50 cpt-u70 cpt-u90 cpt-u100 sft-direct sft-cpt70"
$PY -m bilingual.evaluation.perplexity $MODELS --blocks 100
$PY -m bilingual.evaluation.english_bench $MODELS --limit 200
$PY -m bilingual.evaluation.generate qwen-base qwen-instruct sft-direct sft-cpt70
$PY -m bilingual.evaluation.auto_metrics qwen-base qwen-instruct sft-direct sft-cpt70
$PY -m bilingual.evaluation.plots --cpt cpt-u50 cpt-u70 cpt-u90 cpt-u100 --shares 0.5 0.7 0.9 1.0 --sft sft-direct sft-cpt70
