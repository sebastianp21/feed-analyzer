"""Plot the 5-epoch RoBERTa training curves for docs/results-phase3.md.

Usage (from the repo root, with the model environment):
    model/.venv/bin/python docs/data/plot_roberta_5ep.py

Reads docs/data/roberta_5ep_training_log.csv, writes docs/img/roberta_5ep_curves.png.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
LOG = HERE / "roberta_5ep_training_log.csv"
OUT = HERE.parent / "img" / "roberta_5ep_curves.png"

BASELINE_F1 = 0.869  # the current RoBERTa (3 epochs): model/output/roberta/val_metrics.json

# Reference palette (light): two categorical slots, text inks and chrome.
VAL = "#257de0"  # slot 1, blue
TRAIN = "#f47230"  # slot 2, orange
INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(AXIS)
    ax.tick_params(colors=INK_2, labelsize=10)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_xticks([1, 2, 3, 4, 5])
    ax.xaxis.label.set_color(INK_2)
    ax.yaxis.label.set_color(INK_2)


def main():
    log = pd.read_csv(LOG, comment="#")
    train = log[log.split == "train"]
    val = log[log.split == "val"]
    best = val.loc[val.macro_f1.idxmax()]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.67, 4.67), dpi=150)  # 1600x700 px

    # Left: loss. Two series, so a legend plus direct labels at the line ends.
    ax1.axvspan(best.epoch, 5, color="#f9f9f9", zorder=0)
    ax1.plot(train.epoch, train.loss, color=TRAIN, linewidth=2, label="Training loss")
    ax1.plot(val.epoch, val.loss, color=VAL, linewidth=2, marker="o", markersize=8,
             markeredgecolor="white", markeredgewidth=2, label="Validation loss")
    ax1.text(5.1, train.loss.iloc[-1], "training", color=INK, va="center", fontsize=10)
    ax1.text(5.1, val.loss.iloc[-1], "validation", color=INK, va="center", fontsize=10)
    ax1.text((best.epoch + 5) / 2, 1.3, "after epoch 3:\nvalidation loss rises",
             ha="center", va="top", color=INK_2, fontsize=10)
    ax1.set(xlim=(0, 6), ylim=(0, 1.45), xlabel="Epoch", ylabel="Loss")
    ax1.set_title("Loss", loc="left", color=INK, fontsize=12, fontweight="bold")
    ax1.legend(loc="upper right", bbox_to_anchor=(1.0, 0.72), frameon=False,
               labelcolor=INK_2, fontsize=9)
    style(ax1)

    # Right: validation macro-F1. One series, so no legend: the title names it.
    ax2.hlines(BASELINE_F1, 0.7, 5, color=INK_2, linestyle="--", linewidth=1)  # stops before its label
    ax2.text(5.1, BASELINE_F1, f"current 3-epoch\nmodel ({BASELINE_F1:.3f})",
             color=INK_2, va="center", fontsize=9)
    ax2.plot(val.epoch, val.macro_f1, color=VAL, linewidth=2, marker="o", markersize=8,
             markeredgecolor="white", markeredgewidth=2)
    ax2.plot(best.epoch, best.macro_f1, marker="o", markersize=15, markerfacecolor="none",
             markeredgecolor=INK, markeredgewidth=1.5)
    ax2.annotate(f"saved: epoch {best.epoch:.0f} ({best.macro_f1:.3f})",
                 (best.epoch, best.macro_f1), xytext=(best.epoch + 0.35, 0.8755),
                 color=INK, fontsize=10,
                 arrowprops=dict(arrowstyle="-", color=INK_2, linewidth=1))
    ax2.set(xlim=(0.7, 6), ylim=(0.845, 0.88), xlabel="Epoch", ylabel="Macro-F1")
    ax2.set_title("Validation macro-F1", loc="left", color=INK, fontsize=12, fontweight="bold")
    style(ax2)

    fig.suptitle("Twitter-RoBERTa, 5 epochs: best at epoch 3, then overfits",
                 x=0.01, ha="left", color=INK, fontsize=14, fontweight="bold")
    fig.text(0.01, 0.005, "One run, seed 42 · 11,200 training / 2,400 validation posts · "
             "training loss averaged over 50 steps", color=INK_2, fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, facecolor="white")
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
