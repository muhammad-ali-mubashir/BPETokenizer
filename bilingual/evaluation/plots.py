"""Report figures: CPT/SFT loss curves and the Q1 trade-off plot."""

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from bilingual.config import RESULTS, RUNS

FIGURES = RESULTS / "figures"
COLORS = ["#2563eb", "#dc2626", "#16a34a", "#9333ea", "#ea580c", "#0891b2"]


def history(run):
    return json.loads((RUNS / run / "log_history.json").read_text())


def series(log, key):
    points = [(entry["step"], entry[key]) for entry in log if key in entry]
    return [p[0] for p in points], [p[1] for p in points]


def cpt_curves(runs):
    figure, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for color, run in zip(COLORS, runs):
        log = history(run)
        axes[0].plot(*series(log, "loss"), color=color, label=run, linewidth=1)
        axes[1].plot(*series(log, "eval_urdu_loss"), color=color, marker="o", markersize=3, label=run)
        axes[2].plot(*series(log, "eval_english_loss"), color=color, marker="o", markersize=3, label=run)
    for axis, title in zip(axes, ["Training loss (mixed batch)", "Validation loss: Urdu", "Validation loss: English"]):
        axis.set_title(title, fontsize=10)
        axis.set_xlabel("optimizer step")
        axis.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(FIGURES / "cpt_loss_curves.png", dpi=160)


def sft_curves(runs):
    figure, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for color, run in zip(COLORS, runs):
        log = history(run)
        axes[0].plot(*series(log, "loss"), color=color, label=run, linewidth=1)
        axes[1].plot(*series(log, "eval_loss"), color=color, marker="o", markersize=3, label=run)
    for axis, title in zip(axes, ["SFT training loss", "SFT validation loss"]):
        axis.set_title(title, fontsize=10)
        axis.set_xlabel("optimizer step")
        axis.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(FIGURES / "sft_loss_curves.png", dpi=160)


def q1_tradeoff(runs, shares):
    perplexity = json.loads((RESULTS / "perplexity.json").read_text())
    bench = json.loads((RESULTS / "english_bench.json").read_text())
    names = ["qwen-base", *runs]
    x = [0.0, *shares]
    figure, axes = plt.subplots(1, 2, figsize=(9.5, 3.4))
    axes[0].plot(x, [perplexity[n]["urdu"]["perplexity"] for n in names], "o-", color=COLORS[0], label="Urdu val")
    axes[0].plot(x, [perplexity[n]["english"]["perplexity"] for n in names], "s-", color=COLORS[1], label="English val")
    axes[0].set_ylabel("perplexity")
    axes[0].set_yscale("log")
    for task, marker, color in [("arc_easy", "o-", COLORS[2]), ("hellaswag", "s-", COLORS[3])]:
        axes[1].plot(x, [bench[n][task] for n in names], marker, color=color, label=task)
    axes[1].set_ylabel("accuracy (acc_norm)")
    for axis in axes:
        axis.set_xlabel("Urdu share of CPT tokens (0 = no CPT)")
        axis.grid(alpha=0.3)
        axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(FIGURES / "q1_tradeoff.png", dpi=160)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpt", nargs="+", required=True, help="CPT run names, in order of increasing Urdu share")
    parser.add_argument("--shares", nargs="+", type=float, required=True)
    parser.add_argument("--sft", nargs="+", required=True)
    args = parser.parse_args()
    FIGURES.mkdir(parents=True, exist_ok=True)
    cpt_curves(args.cpt)
    sft_curves(args.sft)
    q1_tradeoff(args.cpt, args.shares)
    print(f"figures in {FIGURES}")


if __name__ == "__main__":
    main()
