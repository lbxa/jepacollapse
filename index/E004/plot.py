"""Plot E004 checkpoint histories and compare the context interaction with E001."""

import csv
from dataclasses import dataclass
import math
from pathlib import Path

import matplotlib as mpl
from matplotlib.figure import Figure


HERE = Path(__file__).resolve().parent
STEPS = (0, 547, 1094, 1641, 2188)
INK = "#1A2229"
CASES = {f"l1-w2s2c{lower}_l2-w1s2c{upper}": (lower, upper)
         for lower in (3, 11) for upper in (3, 6)}
L2_STYLES = ((3, "#006BA6", "s", "--"), (6, "#B04B00", "^", "-"))


@dataclass(frozen=True)
class Checkpoint:
    retained_pct: float
    rank: float


def checkpoints(path):
    series = {case: {} for case in CASES.values()}
    probes = {}
    with path.open(newline="") as source:
        for row in csv.DictReader(source, delimiter="\t"):
            if row["level"] != "2":
                continue
            step = int(row["step"])
            case = CASES[row["experiment"]]
            points = series[case]
            if (row["seed"] != "1" or row["run_id"] != f"hjepa-e004-e005-81550-seed1-{row['experiment']}"
                    or row["status"] != "completed" or step not in STEPS or step in points):
                raise ValueError(f"Unexpected L2 record for {row['run_id']} at {step}")
            retention, rank = float(row["retention"]), float(row["covariance_rank"])
            if not all(math.isfinite(x) and x > 0 for x in (retention, rank)):
                raise ValueError(f"Cannot plot L2 spread or rank for {row['run_id']} at {step}")
            points[step] = Checkpoint(100 * retention, rank)
            if step == STEPS[-1]:
                scores = float(row["linear_mse"]), float(row["knn_mse"])
                if not all(math.isfinite(x) and x >= 0 for x in scores):
                    raise ValueError(f"Invalid scores for {case}")
                probes[case] = scores
    for case, points in series.items():
        if points.keys() != set(STEPS) or points[0].retained_pct != 100:
            raise ValueError(f"Expected five L2 measurements from initialization for {case}")
    return {case: [points[step] for step in STEPS] for case, points in series.items()}, probes


def e001_linear(path):
    """Use the four matching stride-2 runs from the original screen."""
    expected = {f"hjepa-screen-{name}-78036": case for name, case in CASES.items()}
    scores = {}
    with path.open(newline="") as source:
        for row in csv.DictReader(source, delimiter="\t"):
            if row["run_id"] not in expected:
                continue
            case = expected[row["run_id"]]
            score = float(row["linear_mse"])
            if (case in scores or row["seed"] != "0" or row["status"] != "completed"
                    or int(row["steps"]) != STEPS[-1] or not math.isfinite(score) or score < 0):
                raise ValueError(f"Invalid E001 result for {case}")
            scores[case] = score
    if scores.keys() != set(CASES.values()):
        raise ValueError("Expected all four E001 context pairs at stride 2")
    return scores


def contrasts(series, probes):
    """Longer minus shorter L2 history, holding L1 fixed."""
    print("L1\tstep\tretention_pp\trank_delta\tlinear_delta\tknn_delta\tmean_delta")
    for lower in (11, 3):
        for step, a, b in zip(STEPS, series[lower, 3], series[lower, 6], strict=True):
            scores = ("", "", "")
            if step == STEPS[-1]:
                linear = probes[lower, 6][0] - probes[lower, 3][0]
                knn = probes[lower, 6][1] - probes[lower, 3][1]
                scores = linear, knn, (linear + knn) / 2
            print(lower, step, b.retained_pct - a.retained_pct, b.rank - a.rank, *scores, sep="\t")


def style_axis(ax):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#96A1A9")
    ax.tick_params(axis="y", which="both", length=0)
    ax.tick_params(axis="x", length=3, color="#96A1A9")
    ax.grid(axis="y", color="#D5DCE0", linewidth=.55)
    ax.set_axisbelow(True)


def plot_context(current, prior):
    initial = {}
    for folder in (HERE, HERE.parent / "E001"):
        with (folder / "untrained.tsv").open() as source:
            for row in csv.DictReader(source, delimiter="\t"):
                initial[row["run_id"]] = float(row["linear_mse"])
    fig = Figure(figsize=(180 / 25.4, 98 / 25.4))
    axes = fig.subplots(1, 2, sharey=True)
    fig.subplots_adjust(left=.10, right=.98, top=.79, bottom=.16, wspace=.12)
    panels = (("E004 · Seed 1", current, "hjepa-e004-e005-81550-seed1-{}"),
              ("E001 · Seed 0 (reconstructed start)", prior, "hjepa-screen-{}-78036"))
    for ax, (title, scores, pattern) in zip(axes, panels, strict=True):
        ax.set_title(title, weight="bold", size=9, pad=8)
        base = {case: initial[pattern.format(name)] for name, case in CASES.items()}
        if any(base[lower, 3] != base[lower, 6] for lower in (3, 11)):
            raise ValueError("Only identical initial L2 scores can share a reference line")
        for upper, color, marker, style in L2_STYLES:
            left, right = scores[3, upper], scores[11, upper]
            ax.plot([3, 11], [left, right], label=f"L2 context {upper}", color=color,
                    marker=marker, ms=5, mfc="white" if upper == 3 else color, ls=style, lw=1.4)
            for x, y, offset, align in ((3, left, -6, "right"), (11, right, 6, "left")):
                ax.annotate(f"{y:.4f}", (x, y), xytext=(offset, 0), textcoords="offset points",
                            va="center", ha=align, color=color, bbox=dict(fc="white", ec="none", pad=.4))
        ax.plot([3, 11], [base[3, 3], base[11, 3]], ls=":", lw=1.3, color=INK, marker="o", ms=4,
                mfc="white", label="Untrained baseline (both L2 contexts)")
        for lower, offset, align in ((3, -6, "right"), (11, 6, "left")):
            value = base[lower, 3]
            ax.annotate(f"{value:.4f}", (lower, value), xytext=(offset, 0), textcoords="offset points",
                        va="center", ha=align, color=INK, bbox=dict(fc="white", ec="none", pad=.4))
        ax.set(xticks=(3, 11), xlim=(.8, 13.2))
        ax.margins(y=.075)
        style_axis(ax)
    axes[0].set_ylabel("Linear validation MSE", labelpad=6)
    fig.supxlabel("L1 context (states)", y=.025, size=9)
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, ncols=3,
               loc="upper center", bbox_to_anchor=(.54, .99))
    return fig


def plot(series):
    fig = Figure(figsize=(180 / 25.4, 115 / 25.4))
    axes = fig.subplots(2, 2, sharex=True, sharey="row")
    fig.subplots_adjust(left=.11, right=.975, top=.83, bottom=.135, wspace=.12, hspace=.22)
    for column, lower in enumerate((11, 3)):
        spread, rank = axes[:, column]
        spread.set_title(f"L1 context {lower}", weight="bold", size=9, pad=8)
        for upper, color, marker, style in L2_STYLES:
            points = series[lower, upper]
            options = dict(color=color, marker=marker, linestyle=style, linewidth=1.25,
                           markersize=4.4, markerfacecolor="white" if upper == 3 else color)
            spread.plot(STEPS, [p.retained_pct for p in points], label=f"L2 context {upper}", **options)
            rank.plot(STEPS, [p.rank for p in points], **options)
        spread.set_yscale("log")
        spread.set_yticks((.1, 1, 10, 100), ("0.1", "1", "10", "100"))
        rank.set_xticks(STEPS, [f"{step:,}" for step in STEPS])
    axes[1, 0].set_ylim(bottom=0)
    for label, ax in zip("ABCD", axes.flat, strict=True):
        ax.text(0, 1.055, label, transform=ax.transAxes, weight="bold", size=9)
        style_axis(ax)
    axes[0, 0].set_ylabel("L2 spread retained (%)", labelpad=6)
    axes[1, 0].set_ylabel("L2 effective rank", labelpad=6)
    fig.align_ylabels(axes[:, 0])
    fig.supxlabel("Optimizer update  (0 = Untrained baseline)", y=.025, size=9)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), frameon=False, ncols=2,
               loc="upper center", bbox_to_anchor=(.535, .997))
    return fig


if __name__ == "__main__":
    rows, scores = checkpoints(HERE / "diagnostics.tsv")
    current = {case: linear for case, (linear, _) in scores.items()}
    prior = e001_linear(HERE.parent / "E001" / "results.tsv")
    contrasts(rows, scores)
    with mpl.rc_context({"font.family": "DejaVu Sans", "font.size": 8, "text.color": INK,
                         "axes.labelcolor": INK, "axes.titlecolor": INK, "xtick.color": INK,
                         "ytick.color": INK, "pdf.fonttype": 42, "savefig.facecolor": "white"}):
        for name, figure in (("history", plot(rows)), ("context", plot_context(current, prior))):
            figure.savefig(HERE / f"{name}.pdf", metadata={"CreationDate": None})
            figure.savefig(HERE / f"{name}.png", dpi=600)
