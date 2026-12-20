"""Render the seed-6 comparisons from the checked-in E011 diagnostics."""

import csv
from pathlib import Path

import matplotlib as mpl
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from index.E010.plot import BLUE, GREEN, INK, ORANGE, PROBES, STEPS, STYLE, pair_key, paired_marks


HERE = Path(__file__).resolve().parent
ARMS = (
    ("single", "A / C   Control", BLUE, "o"),
    ("learned", "B   Learned", ORANGE, "s"),
    ("identity", "D   Identity", "#855290", "^"),
    ("prediction", "E   Prediction only", GREEN, "D"),
)


def history(scores):
    fig = Figure(figsize=(7.1, 4.45))
    axes = fig.subplots(2, 2, sharex=True, sharey="row")
    fig.subplots_adjust(left=.095, right=.98, top=.82, bottom=.14, hspace=.18, wspace=.09)
    for column, arms in enumerate((ARMS[:2], ARMS[2:])):
        for row, (metric, label) in enumerate(PROBES):
            ax = axes[row, column]
            ax.set_xticks(STEPS, [f"{s:,}" for s in STEPS])
            ax.set_xlim(-85, 2273)
            ax.grid(axis="y", color="#E4E9EC", lw=.55)
            ax.axhline(scores["single", 1, 0][metric], color=INK, ls="--", lw=.9)
            ax.axhline(scores["single", 1, 0]["constant_mse"], color=INK, ls=":", lw=1.1)
            for arm, name, color, marker in arms:
                values = [scores[arm, 1, step][metric] for step in STEPS]
                ax.plot(STEPS, values, lw=1.25, color=color, marker=marker, ms=3.7, label=name)
            if column == 0:
                ax.set_ylabel(f"L1 {label} MSE")
            if row == 0:
                ax.legend(loc="lower center", bbox_to_anchor=(.5, 1), ncol=2, handlelength=1.5)
    fig.legend(handles=[Line2D([], [], color=INK, ls=style, lw=1, label=name)
                        for style, name in (("--", "Untrained baseline"), (":", "Training mean predictor"))],
               loc="upper center", ncol=2)
    fig.supxlabel("Optimizer update  ·  Seed 6", size=8, y=.025)
    return fig


def targets(scores):
    fig = Figure(figsize=(7.1, 4.6))
    axes = fig.subplots(2, 3, sharey=True, sharex="row")
    fig.subplots_adjust(left=.22, right=.985, top=.85, bottom=.13, hspace=.48, wspace=.1)
    readouts = [(arm, name, color, 1) for arm, name, color, _ in ARMS]
    readouts.extend([("learned", "B   Learned", ORANGE, 2), ("stop", "C   Detached", BLUE, 2)])
    positions = (0, 1, 2, 3, 4.65, 5.65)
    for row, (metric, label) in enumerate(PROBES):
        for ax, (suffix, target) in zip(axes[row], (("", "Mean"), ("_alpha", "α"), ("_zeta", "ζ"))):
            ax.set_title(f"{label}  ·  {target}")
            ax.set_ylim(6.2, -.55)
            ax.set_xticks((.2, .4, .6, .8, 1) if row == 0 else (.8, 1.2, 1.6, 2))
            ax.axvline(scores["single", 1, 0]["constant_mse" + suffix], ls=":", color=INK, lw=1)
            for y, (arm, _, color, level) in zip(positions, readouts, strict=True):
                ax.axhline(y, color="#E4E9EC", lw=.55, zorder=0)
                start, end = [scores[arm, level, s][metric + suffix] for s in (0, STEPS[-1])]
                paired_marks(ax, y, start, end, color)
        axes[row, 0].set_yticks(positions, [f"{name}   L{level}" for _, name, _, level in readouts])
    pair_key(fig, constant=True)
    fig.supxlabel("Validation MSE  ·  Seed 6  ·  Lower is better", size=8, y=.02)
    return fig


if __name__ == "__main__":
    with (HERE / "diagnostics.tsv").open() as stream:
        scores = {(r["arm"], int(r["level"]), int(r["step"])):
                  {k: float(v) for k, v in r.items() if k.startswith(("linear_", "knn_", "constant_"))}
                  for r in csv.DictReader(stream, delimiter="\t") if r["seed"] == "6"}
    with mpl.rc_context(STYLE):
        for render in (history, targets):
            fig = render(scores)
            fig.savefig(HERE / f"{render.__name__}.pdf", metadata={"CreationDate": None})
            fig.savefig(HERE / f"{render.__name__}.png", dpi=600)
