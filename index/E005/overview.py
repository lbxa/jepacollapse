"""Compare every distinct E001, E004 and E005 endpoint with its own initialization."""

from pathlib import Path

import matplotlib as mpl
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from index.E001.plot import LABELS
from index.E004.baselines import read_tsv


HERE = Path(__file__).resolve().parent
STYLES = (("o", "#006BA6"), ("s", "#B04B00"))


def unique_runs():
    runs = {}
    for experiment in ("E001", "E004", "E005"):
        for row in read_tsv(HERE.parent / experiment / "untrained.tsv"):
            run = row["run_id"]
            if runs.setdefault(run, row) != row:
                raise ValueError(f"Conflicting scores for shared run {run}")
    if len(runs) != 18:
        raise ValueError("Expected 18 distinct architecture runs")
    for seed in (0, 1, 2):
        for model, label in LABELS.items():
            run = (f"hjepa-e004-e005-81550-seed{seed}-{model}" if seed
                   else f"hjepa-screen-{model}-78036")
            if run in runs:
                row = runs.pop(run)
                if int(row["seed"]) != seed or row["source"] != ("saved" if seed else "reconstructed"):
                    raise ValueError(f"Wrong seed or initial weights for {run}")
                yield seed, label, "_l2-" in model, row
    if runs:
        raise ValueError(f"Unrecognized runs {list(runs)}")


def plot():
    records = list(unique_runs())
    fig = Figure(figsize=(180 / 25.4, 139 / 25.4))
    axes = fig.subplots(1, 3, sharex=True, sharey=True)
    fig.subplots_adjust(left=.24, right=.986, top=.854, bottom=.143, wspace=.09)
    positions = [i + .95 * seed for i, (seed, *_) in enumerate(records)]
    axes[0].set_yticks(positions, [label for _, label, _, _ in records])
    for seed in (0, 1, 2):
        start = next(y for y, (s, *_) in zip(positions, records, strict=True) if seed == s)
        axes[0].text(-.92, start - .9, f"Seed {seed}" + ("*" if seed == 0 else ""), weight="bold",
                     transform=axes[0].get_yaxis_transform(), va="center")
    for ax, metric, title in zip(axes, ("linear", "knn", "mean"), ("Linear", "kNN", "Mean of both probes"),
                                 strict=True):
        ax.set_title(title, size=9, weight="bold", pad=8)
        ax.set(xlim=(-.55, .55), ylim=(positions[-1] + .6, -1.35), xticks=(-.4, -.2, 0, .2, .4))
        ax.spines[["left", "right", "top"]].set_visible(False)
        ax.spines["bottom"].set_color("#83919A")
        ax.tick_params(axis="y", length=0, pad=5)
        ax.tick_params(axis="x", length=2, labelsize=7)
        ax.axvline(0, color="#38434D", ls=":", lw=1.15)
        for y, (_, _, two, row) in zip(positions, records, strict=True):
            marker, color = STYLES[two]
            delta = float(row[f"delta_{metric}_mse"])
            ax.axhline(y, color="#E4E8EA", lw=.55, zorder=0)
            ax.plot([0, delta], [y, y], color=color, lw=1.15)
            ax.plot(delta, y, marker, color=color, ms=4, mfc=color if two else "white")
    handles = [Line2D([], [], marker=marker, color=color, ls="none", mfc=color if i else "white", ms=4.5)
               for i, (marker, color) in enumerate(STYLES)]
    handles.append(Line2D([], [], color="#38434D", ls=":", lw=1.15))
    fig.legend(handles, ["One level", "Two levels", "Untrained baseline"], loc="upper center",
               frameon=False, ncol=3)
    fig.supxlabel("Change in validation MSE from initialization to update 2,188 (lower is better)", y=.066, size=8)
    fig.text(.5, .022, "* Seed 0 uses reconstructed weights. Seeds 1 and 2 use saved initial weights.",
             ha="center", size=7.5, color="#444B50")
    return fig


if __name__ == "__main__":
    with mpl.rc_context({"font.size": 8, "pdf.fonttype": 42, "text.color": "#1A2229"}):
        figure = plot()
        figure.savefig(HERE / "overview.pdf", metadata={"CreationDate": None})
        figure.savefig(HERE / "overview.png", dpi=600)
