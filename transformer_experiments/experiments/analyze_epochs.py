import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
# the repo root, for the figure style shared with the diffusion experiments
sys.path.insert(0, str(ROOT.parent))

import csv

import numpy as np
import matplotlib.pyplot as plt

from matplotlib.lines import Line2D

from common.plot_style import SURFACE, SECONDARY_INK, AXIS, SERIES_COLORS, SEQUENTIAL, saveFigure

# reads only the two result files, so restyling never reruns an experiment
RESULTS_DIR = ROOT / "results"
PROBE_PATH = RESULTS_DIR / "probe_by_epoch.csv"
LM_PATH = RESULTS_DIR / "lm_by_epoch.csv"
HEADLINE_PATH = RESULTS_DIR / "headline_epochs.csv"
PLOTS_DIR = RESULTS_DIR / "plots"

# the earliest epoch at this validation agreement is the headline checkpoint; the rule never looks at probes
CEILING = 0.999
# report widths: one column and full text width
ONE_COLUMN = 3.3
FULL_WIDTH = 6.8
EPOCH_GRAY = "#8a8984"
# the penalty of the second probe behind the logLossFixedL2 column (FIXED_L2 in probes/make_control.py); written
# here rather than imported so this script reads only the result files
FIXED_L2 = 1e-4

plt.rcParams.update({"pdf.fonttype": 42, "font.size": 8, "axes.titlesize": 8.5, "legend.fontsize": 7})


def loadCSV(path):
    with open(path, newline="") as file:
        return list(csv.DictReader(file))


class ProbeTable:
    # (seed, epoch, layer, condition) -> row of floats
    def __init__(self, rows):
        self.index = {(int(r["seed"]), int(r["epoch"]), int(r["layer"]), r["condition"]):
                      {k: float(v) for k, v in r.items() if k not in ("seed", "epoch", "layer", "condition")}
                      for r in rows}
        self.seeds = sorted({k[0] for k in self.index})
        self.epochs = sorted({k[1] for k in self.index})
        self.layers = sorted({k[2] for k in self.index})

    def values(self, condition, key, epoch):
        # (seeds, layers)
        return np.array([[self.index[(s, epoch, l, condition)][key] for l in self.layers] for s in self.seeds])

    def valuesAtEpochs(self, condition, key, epochBySeed):
        # (seeds, layers), each seed at its own epoch
        return np.array([[self.index[(s, epochBySeed[s], l, condition)][key] for l in self.layers]
                         for s in self.seeds])


def headlineEpochs(lmRows):
    rows = []
    for seed in sorted({int(r["seed"]) for r in lmRows}):
        byEpoch = sorted((int(r["epoch"]), float(r["agreementAcc"])) for r in lmRows if int(r["seed"]) == seed)
        reached = [e for e, acc in byEpoch if acc >= CEILING]
        rows.append({"seed": seed, "headlineEpoch": reached[0] if reached else "",
                     "agreementAcc": dict(byEpoch)[reached[0]] if reached else max(a for _, a in byEpoch)})
    with open(HEADLINE_PATH, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["seed", "headlineEpoch", "agreementAcc"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"headline epoch per seed (earliest with val agreement >= {CEILING}):")
    for r in rows:
        print(f"  seed {r['seed']}: {r['headlineEpoch'] if r['headlineEpoch'] != '' else 'never reached'}"
              f"  (agreement {r['agreementAcc']:.4f})")
    reached = [r["headlineEpoch"] for r in rows if r["headlineEpoch"] != ""]
    # the epoch figures mark the epoch most seeds pick; the headline figures take each seed at its own epoch,
    # and a seed that never reaches the ceiling at its last epoch
    lastEpoch = max(int(r["epoch"]) for r in lmRows)
    epochBySeed = {r["seed"]: r["headlineEpoch"] if r["headlineEpoch"] != "" else lastEpoch for r in rows}
    return (max(set(reached), key=reached.count) if reached else None), epochBySeed


def epochStyle(epoch, epochs, headline):
    # epochs are ordered, so one light-to-dark ramp; epoch 0 (random weights) is the dashed gray baseline
    if(epoch == 0):
        return {"color": EPOCH_GRAY, "linestyle": "--", "linewidth": 1.2}
    trained = [e for e in epochs if e > 0]
    position = trained.index(epoch) / max(len(trained) - 1, 1)
    return {"color": SEQUENTIAL(0.3 + 0.7 * position), "linestyle": "-", "linewidth": 2.4 if epoch == headline else 1.3}


def bandCaption(n):
    return f"mean ± std over {n} GPT seed{'s' if n != 1 else ''}"


# rangeBand=True draws the band from the lowest to the highest seed instead of mean ± std. A log axis needs it: one
# seed far above the others makes the std larger than the mean, and mean − std below zero cannot be drawn there;
# the range stays positive and never reaches past a value a seed actually had
def drawEpochLines(ax, table, epochs, headline, valuesFor, rangeBand=False):
    for epoch in epochs:
        values = valuesFor(epoch)
        mean, std = values.mean(axis=0), values.std(axis=0)
        center = mean
        low, high = (values.min(axis=0), values.max(axis=0)) if rangeBand else (mean - std, mean + std)
        style = epochStyle(epoch, table.epochs, headline)
        label = f"epoch {epoch}" + (" (random)" if epoch == 0 else " (headline)" if epoch == headline else "")
        ax.plot(table.layers, center, marker="o", markersize=3, label=label, **style)
        ax.fill_between(table.layers, low, high, color=style["color"], alpha=0.15, linewidth=0)
    ax.set_xticks(table.layers)
    ax.set_xlabel("Layer (0 = embeddings)")
    ax.grid(axis="y", linewidth=0.6)
    ax.set_axisbelow(True)


def save(fig, name):
    saveFigure(fig, PLOTS_DIR / name, dpi=200, bbox_inches="tight")


def figureA(table, epochs, headline):
    fig, (accAx, lossAx) = plt.subplots(1, 2, figsize=(FULL_WIDTH, 2.6))
    drawEpochLines(accAx, table, epochs, headline, lambda e: table.values("normal", "testAcc", e))
    # log loss from the probe at one fixed L2: with the val-chosen L2 it mostly shows which penalty won a tie at 100%
    drawEpochLines(lossAx, table, epochs, headline, lambda e: table.values("normal", "logLossFixedL2", e),
                   rangeBand=True)
    accAx.set_ylabel("Probe test accuracy")
    accAx.axhline(0.5, color=AXIS, linewidth=0.8, linestyle=":")
    lossAx.set_ylabel(f"Probe test log loss (L2 = {FIXED_L2:g})")
    lossAx.set_yscale("log")
    accAx.set_title("Subject number from the pre-verb state", loc="left")
    lossAx.set_title("Log loss keeps separating layers at 100% accuracy", loc="left")
    lossAx.legend(frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.text(0.0, -0.04, f"Accuracy: {bandCaption(len(table.seeds))}. Log loss: mean, band from the lowest to the "
             f"highest seed, so it stays positive on the log axis.", fontsize=7, color=SECONDARY_INK)
    fig.tight_layout()
    save(fig, "A_layer_curves")


def figureB(table, headline):
    values = np.array([table.values("normal", "testAcc", e).mean(axis=0) for e in table.epochs])
    fig, ax = plt.subplots(figsize=(ONE_COLUMN, 2.6))
    image = ax.imshow(values, cmap=SEQUENTIAL, vmin=0.5, vmax=1.0, aspect="auto", rasterized=True)
    for i, epoch in enumerate(table.epochs):
        for j in range(len(table.layers)):
            ax.text(j, i, f"{values[i, j]:.3f}", ha="center", va="center", fontsize=6.5,
                    color="white" if values[i, j] > 0.8 else "black")
    ax.set_xticks(range(len(table.layers)), table.layers)
    ax.set_yticks(range(len(table.epochs)),
                  [f"{e}{'*' if e == headline else ''}" for e in table.epochs])
    ax.set_xlabel("Layer (0 = embeddings)")
    ax.set_ylabel("GPT epoch (* = headline)")
    ax.set_xticks(np.arange(-0.5, len(table.layers)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(table.epochs)), minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=1.5)
    ax.tick_params(which="both", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    n = len(table.seeds)
    ax.set_title(f"Probe test accuracy (mean over {n} GPT seed{'s' if n != 1 else ''})", loc="left")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.03).outline.set_visible(False)
    fig.tight_layout()
    save(fig, "B_epoch_layer_heatmap")


def figureC(table, epochs, headline):
    fig, (mismatchAx, nonceAx) = plt.subplots(1, 2, figsize=(FULL_WIDTH, 2.6), sharey=True)
    drawEpochLines(mismatchAx, table, epochs, headline,
                   lambda e: table.values("rest", "testAcc", e) - table.values("mismatch", "testAcc", e))
    drawEpochLines(nonceAx, table, epochs, headline,
                   lambda e: table.values("normal", "testAcc", e) - table.values("nonce", "testAcc", e))
    for ax in (mismatchAx, nonceAx):
        ax.axhline(0, color=AXIS, linewidth=0.8)
    mismatchAx.set_ylabel("Test accuracy difference")
    mismatchAx.set_title("Attractors: rest − mismatch", loc="left")
    nonceAx.set_title("Lexical identity: normal − nonce", loc="left")
    nonceAx.legend(frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.text(0.0, -0.04, f"Band: {bandCaption(len(table.seeds))}.", fontsize=7, color=SECONDARY_INK)
    fig.tight_layout()
    save(fig, "C_attractor_nonce_gaps")


def figureD(lmRows, headline):
    seeds = sorted({int(r["seed"]) for r in lmRows})
    epochs = sorted({int(r["epoch"]) for r in lmRows})
    index = {(int(r["seed"]), int(r["epoch"])): r for r in lmRows}
    fig, ax = plt.subplots(figsize=(ONE_COLUMN, 2.4))
    # "all" and "mismatched" sit on top of each other once at ceiling, so each gets its own line style and marker
    series = [("agreementAcc", "all", "-", "o", 2.4), ("mismatchAgreementAcc", "last attractor mismatched", "--", "s", 1.3),
              ("nonceAgreementAcc", "nonce", "-", "^", 1.3)]
    for (key, label, linestyle, marker, linewidth), color in zip(series, SERIES_COLORS):
        values = np.array([[float(index[(s, e)][key]) for e in epochs] for s in seeds])
        mean, std = values.mean(axis=0), values.std(axis=0)
        ax.plot(epochs, mean, marker=marker, markersize=3, linewidth=linewidth, linestyle=linestyle, color=color,
                label=label)
        ax.fill_between(epochs, mean - std, mean + std, color=color, alpha=0.15, linewidth=0)
    if headline is not None:
        ax.axvline(headline, color=SECONDARY_INK, linewidth=0.8, linestyle="--")
        ax.text(headline, 0.52, " headline", fontsize=6.5, color=SECONDARY_INK)
    ax.axhline(0.5, color=AXIS, linewidth=0.8, linestyle=":")
    ax.set_xticks(epochs)
    ax.set_xlabel("GPT epoch (0 = untrained)")
    ax.set_ylabel("LM agreement accuracy (val)")
    ax.set_ylim(0.45, 1.02)
    ax.grid(axis="y", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="lower right")
    ax.set_title(f"LM behaviour ({bandCaption(len(seeds))})", loc="left")
    fig.tight_layout()
    save(fig, "D_lm_behaviour")


def figureControl(table, epochs, headline):
    fig, (accAx, gapAx) = plt.subplots(1, 2, figsize=(FULL_WIDTH, 2.6))
    drawEpochLines(accAx, table, epochs, headline, lambda e: table.values("control", "testAcc", e))
    drawEpochLines(gapAx, table, epochs, headline, lambda e: table.values("control", "gap", e))
    accAx.axhline(0.5, color=AXIS, linewidth=0.8, linestyle=":")
    gapAx.axhline(0, color=AXIS, linewidth=0.8)
    accAx.set_ylabel("Control probe test accuracy")
    gapAx.set_ylabel("Control probe train − test accuracy")
    accAx.set_title("Control task: random label per noun form", loc="left")
    gapAx.set_title("Memorization gap", loc="left")
    gapAx.legend(frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.text(0.0, -0.04, f"Band: {bandCaption(len(table.seeds))}.", fontsize=7, color=SECONDARY_INK)
    fig.tight_layout()
    save(fig, "appendix_control_task")


# E-G: two probe conditions at each seed's headline epoch, accuracy on the left axis and margin on the right.
# The margin comes from the probe at FIXED_L2: with the val-chosen L2, ties at 100% val accuracy go to the strongest
# penalty and shrink the margin at the top layers, which would look like those layers lose information
# wide=True fills the full text width, with the legend in one row below the plot
def figureHeadlinePair(table, epochBySeed, conditions, title, name, wide=False):
    fig, accAx = plt.subplots(figsize=(FULL_WIDTH, 2.6) if wide else (ONE_COLUMN, 2.9))
    marginAx = accAx.twinx()
    marginTop = 0.0
    for (condition, label), color in zip(conditions, SERIES_COLORS):
        for ax, key, linestyle, marker in ((accAx, "testAcc", "-", "o"), (marginAx, "marginFixedL2", "--", "s")):
            values = table.valuesAtEpochs(condition, key, epochBySeed)
            mean, std = values.mean(axis=0), values.std(axis=0)
            ax.plot(table.layers, mean, color=color, linestyle=linestyle, marker=marker, markersize=3,
                    linewidth=1.6 if key == "testAcc" else 1.2, markerfacecolor=color if key == "testAcc" else SURFACE)
            ax.fill_between(table.layers, mean - std, mean + std, color=color, alpha=0.12, linewidth=0)
            if key == "marginFixedL2":
                marginTop = max(marginTop, (mean + std).max())
    # the two axes share their zero, so a margin below zero lines up with accuracy below chance's floor
    accLimits = (-0.05, 1.05)
    marginMax = 1.05 * marginTop
    accAx.set_ylim(*accLimits)
    marginAx.set_ylim(marginMax * accLimits[0] / accLimits[1], marginMax)
    accAx.axhline(0.5, color=AXIS, linewidth=0.8, linestyle=":")
    accAx.set_xticks(table.layers)
    accAx.set_xlabel("Layer (0 = embeddings)")
    accAx.set_ylabel("Probe test accuracy (solid)")
    marginAx.set_ylabel(f"Probe test margin, L2 = {FIXED_L2:g} (dashed)")
    marginAx.spines["right"].set_visible(True)
    accAx.grid(axis="y", linewidth=0.6)
    accAx.set_axisbelow(True)
    accAx.set_title(title, loc="left")
    handles = [Line2D([], [], color=color, linewidth=1.6, label=label)
               for (_, label), color in zip(conditions, SERIES_COLORS)]
    handles += [Line2D([], [], color=SECONDARY_INK, linestyle="-", marker="o", markersize=3, label="accuracy"),
                Line2D([], [], color=SECONDARY_INK, linestyle="--", marker="s", markersize=3,
                       markerfacecolor=SURFACE, label="margin")]
    epochs = sorted(set(epochBySeed.values()))
    fig.legend(handles=handles, frameon=False, ncol=len(handles) if wide else 2, loc="upper center",
               bbox_to_anchor=(0.5, 0.02))
    fig.text(0.0, -0.13 if wide else -0.17, f"Each seed at its headline epoch ({', '.join(map(str, epochs))}); "
             f"band: {bandCaption(len(table.seeds))}.", fontsize=6.5, color=SECONDARY_INK)
    fig.tight_layout()
    save(fig, name)


def figureE(table, epochBySeed):
    figureHeadlinePair(table, epochBySeed, [("mismatch", "last attractor mismatched"), ("rest", "rest")],
                       "Attractors: mismatched vs rest", "E_attractor_mismatch_vs_rest")


def figureF(table, epochBySeed):
    figureHeadlinePair(table, epochBySeed, [("normal", "normal"), ("nonce", "nonce")],
                       "Lexical identity: normal vs nonce", "F_normal_vs_nonce")


def figureG(table, epochBySeed, wide=False):
    figureHeadlinePair(table, epochBySeed, [("normal", "subject number"), ("control", "control (random label per noun form)")],
                       "Selectivity: subject number vs control", "G_normal_vs_control" + ("_wide" if wide else ""), wide)


if __name__ == "__main__":
    table = ProbeTable(loadCSV(PROBE_PATH))
    lmRows = loadCSV(LM_PATH)
    headline, epochBySeed = headlineEpochs(lmRows)
    # every epoch in the heatmap; the line figures show all of them while that stays readable
    lineEpochs = table.epochs if len(table.epochs) <= 7 else [0, 1, 2, 4, 6]
    figureA(table, lineEpochs, headline)
    figureB(table, headline)
    figureC(table, lineEpochs, headline)
    figureD(lmRows, headline)
    figureControl(table, lineEpochs, headline)
    figureE(table, epochBySeed)
    figureF(table, epochBySeed)
    figureG(table, epochBySeed)
    figureG(table, epochBySeed, wide=True)
    print(f"saved figures to {PLOTS_DIR.relative_to(ROOT)}")
