"""Render the E001 overview and matched comparisons from the local TSV snapshots."""

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from string import ascii_uppercase

import matplotlib as mpl
from matplotlib.figure import Figure
from matplotlib.lines import Line2D


HERE = Path(__file__).resolve().parent
INK, GRAY, RULE = "#191E23", "#525B61", "#ABB3B9"
BLUE = "#006BA6"
SINGLE, BASE, STRIDE, WIDE = "Single 3", "3/3", "Stride 4", "Stride 4, window 6"
STRIDE_PAIR = (BASE, STRIDE)
DEPTH_PAIRS = {3: (SINGLE, BASE), 11: ("Single 11", "11/3")}

# Short labels are shared across panels. Order is independent of job completion.
LABELS = {
    "l1-w2s2c3": SINGLE,
    "l1-w2s2c11": "Single 11",
    "l1-w2s2c3_l2-w1s2c2": "3/2",
    "l1-w2s2c3_l2-w1s2c3": BASE,
    "l1-w2s2c3_l2-w1s2c5": "3/5",
    "l1-w2s2c3_l2-w1s2c6": "3/6",
    "l1-w2s2c11_l2-w1s2c3": "11/3",
    "l1-w2s2c11_l2-w1s2c6": "11/6",
    "l1-w2s2c3_l2-w1s4c3": STRIDE,
    "l1-w6s2c3_l2-w1s4c3": WIDE,
}


@dataclass(frozen=True)
class Run:
    linear: float
    knn: float
    rank: float
    spread: float

    @property
    def mean_mse(self):
        return (self.linear + self.knn) / 2


@dataclass(frozen=True)
class Level:
    rank: float
    spread: float
    forecast: float
    copy: float

    @property
    def error_ratio(self):
        return self.forecast / self.copy


def records(filename):
    with (HERE / filename).open(encoding="utf-8", newline="") as file:
        yield from csv.DictReader(file, delimiter="\t")


def load_screen():
    """Join by run and level, checking the population behind the figure captions."""
    ids = {f"hjepa-screen-{key}-78036": label for key, label in LABELS.items()}
    runs, levels = {}, {}
    for row in records("results.tsv"):
        label = ids[row["run_id"]]
        design = row["model"], row["regularizer"], row["seed"], row["steps"], row["status"]
        if label in runs or design != ("hjepa", "vicreg", "0", "2188", "completed"):
            raise ValueError(f"Duplicated or unexpected E001 result for {label}")
        runs[label] = Run(
            float(row["linear_mse"]), float(row["knn_mse"]),
            float(row["covariance_rank"]), float(row["rms_std"]),
        )

    for row in records("collapse.tsv"):
        key = ids[row["run_id"]], int(row["level"])
        if key in levels or row["step"] != "2188" or row["num_windows"] != "1200":
            raise ValueError(f"Duplicated or unexpected E001 diagnostic for {key}")
        level = Level(
            float(row["covariance_rank"]), float(row["rms_std"]),
            float(row["prediction_mse"]), float(row["persistence_mse"]),
        )
        if not all(math.isfinite(x) and x > 0 for x in (level.copy, level.forecast)):
            raise ValueError(f"Expected positive finite prediction errors for {key}")
        levels[key] = level

    expected = {(label, 1) for label in ids.values()}
    expected.update((label, 2) for name, label in LABELS.items() if "_l2-" in name)
    if runs.keys() != set(ids.values()) or levels.keys() != expected:
        raise ValueError("E001 requires all ten configurations and their 18 levels")
    for label, run in runs.items():
        final = levels[label, 2] if (label, 2) in levels else levels[label, 1]
        if (run.rank, run.spread) != (final.rank, final.spread):
            raise ValueError(f"Final embedding mismatch for {label}")
    return runs, levels


def load_initial():
    ids = {f"hjepa-screen-{key}-78036": label for key, label in LABELS.items()}
    runs, levels = {}, {}
    for row in records("untrained.tsv"):
        label = ids[row["run_id"]]
        if row["source"] != "reconstructed" or row["seed"] != "0" or label in runs:
            raise ValueError(f"Unexpected E001 reference for {label}")
        for level in (1, 2):
            if row[f"l{level}_covariance_rank"]:
                levels[label, level] = Level(*(float(row[f"l{level}_{key}"]) for key in
                    ("covariance_rank", "rms_std", "prediction_mse", "persistence_mse")))
        top = levels[label, 2] if (label, 2) in levels else levels[label, 1]
        runs[label] = Run(float(row["linear_mse"]), float(row["knn_mse"]), top.rank, top.spread)
    return runs, levels


def legend(fig):
    handles = [Line2D([], [], marker="o", mfc="white", mec=INK, ms=4.6, ls="none"),
               Line2D([], [], marker="s", color=BLUE, ms=4, ls="none")]
    fig.legend(handles, ["Untrained baseline", "Update 2,188"], ncol=2, frameon=False,
               loc="upper center", handlelength=1, handletextpad=.5, columnspacing=1.4)


def paired_axes(axes, labels, panels):
    for ax, (title, scale, values) in zip(axes, panels, strict=True):
        ax.set_title(title, pad=7, weight="bold", fontsize=8.5)
        ax.set(yscale="linear", xscale=scale, yticks=range(len(labels)), yticklabels=labels,
               ylim=(len(labels) - .5, -.5))
        ax.spines["left"].set_visible(False)
        ax.grid(axis="y", color="#DEE3E7", lw=.55)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0, pad=6)
        ax.tick_params(axis="x", labelsize=7)
        ax.margins(x=.09)
        for pos, pair in enumerate(values):
            if pair is None:
                continue
            start, end = pair
            ax.plot([start, end], [pos, pos], color=RULE, lw=1.1)
            ax.plot(start, pos, "o", ms=5.5, mec=INK, mfc="white", mew=.9)
            ax.plot(end, pos, "s", color=BLUE, ms=3.5, mew=0)


def probe_figure(runs, initial):
    fig = Figure(figsize=(180 / 25.4, 135 / 25.4))
    top, bottom = fig.subplots(2, 2, sharey="row")
    fig.subplots_adjust(left=.215, right=.978, top=.862, bottom=.069, hspace=.42, wspace=.14)
    labels = list(LABELS.values())
    panels = []
    for metric, title in (("linear", "Linear MSE"), ("knn", "kNN MSE")):
        pairs = [(getattr(initial[k], metric), getattr(runs[k], metric)) for k in labels]
        panels.append((title, "linear", pairs))
    paired_axes(top, labels, panels)
    contrasts = [(f"Add L2 to {ref}", ref, alt) for ref, alt in DEPTH_PAIRS.values()] + [
        ("L1 context  3 → 11", BASE, "11/3"),
        ("L2 context  3 → 2", BASE, "3/2"),
        ("L2 context  3 → 5", BASE, "3/5"),
        ("L2 context  3 → 6", BASE, "3/6"),
        ("L2 stride  2 → 4", *STRIDE_PAIR),
        ("L1 window  2 → 6", STRIDE, WIDE),
    ]
    panels = []
    for ax, metric, title in zip(bottom, ("linear", "knn"), ("Linear", "kNN"), strict=True):
        ax.axvline(0, lw=.8, color=GRAY, ls="--", zorder=1)
        pairs = [tuple(getattr(data[b], metric) - getattr(data[a], metric) for data in (initial, runs))
                 for _, a, b in contrasts]
        panels.append((f"{title} MSE difference", "linear", pairs))
    paired_axes(bottom, [name for name, _, _ in contrasts], panels)
    legend(fig)
    return fig


def collapse_figure(runs, levels, initial, initial_levels):
    fig = Figure(figsize=(180 / 25.4, 93 / 25.4))
    axes = fig.subplots(1, 4, sharey=True)
    fig.subplots_adjust(left=.182, right=.978, bottom=.12, top=.80, wspace=.19)
    labels = list(LABELS.values())
    panels = []
    for metric, title, scale in (("rank", "Effective rank", "linear"), ("spread", "RMS spread", "log")):
        pairs = [(getattr(initial[k], metric), getattr(runs[k], metric)) for k in labels]
        panels.append((title, scale, pairs))
    for level in (1, 2):
        pairs = [(initial_levels[k, level].error_ratio, levels[k, level].error_ratio)
                 if (k, level) in levels else None for k in labels]
        panels.append((f"L{level} forecast / copy", "log", pairs))
    paired_axes(axes, labels, panels)
    legend(fig)
    return fig


def matched_figure(runs, initial, comparisons):
    """Use the same physical scale for the stride and depth comparisons."""
    metrics = [
        ("Linear MSE", "linear"),
        ("kNN MSE", "knn"),
        ("Mean MSE", "mean_mse"),
        ("Effective rank", "rank"),
        ("RMS spread", "spread"),
    ]
    rows = [0, 1, 2, 3.5, 4.5]
    n = len(comparisons)
    width = 27 + n * 51  # mm, including the shared metric labels
    fig = Figure(figsize=(width / 25.4, 77 / 25.4))
    axes = fig.subplots(1, n, sharey=True, squeeze=False)[0]
    fig.subplots_adjust(left=26 / width, right=1 - 1 / width, bottom=.055, top=.72, wspace=0)
    fig.text(.5, .965, "Untrained baseline (gray) and update 2,188 (blue)", ha="center", va="top", size=8)
    for letter, ax, (title, setting, pair) in zip(ascii_uppercase, axes, comparisons):
        for data, offset, color in ((initial, -.20, GRAY), (runs, .20, BLUE)):
            before, after = (data[label] for label in pair)
            changes = [100 * (getattr(after, key) / getattr(before, key) - 1) for _, key in metrics]
            bars = ax.barh([y + offset for y in rows], changes, height=.31, color=color)
            ax.bar_label(bars, labels=[f"{v:+.1f}%".replace("-", "−") if abs(v) >= .05 else "0.0%"
                                       for v in changes], padding=2, fontsize=7.4)
        ax.axvline(0, color=INK, lw=.65, zorder=0)
        ax.set(xlim=(-78, 152), ylim=(5.1, -.6), xticks=[])
        ax.set_yticks(rows, [label for label, _ in metrics])
        ax.tick_params(axis="y", length=0, pad=5)
        ax.spines[:].set_visible(False)
        ax.text(.5, 1.18, title, transform=ax.transAxes, ha="center", va="center",
                weight="bold", fontsize=9)
        ax.text(.5, 1.07, setting, transform=ax.transAxes, ha="center", va="center", color=GRAY)
        if n > 1:
            ax.text(.045, 1.18, letter, transform=ax.transAxes, va="center",
                    fontsize=11, weight="bold")
    return fig


def main():
    runs, levels = load_screen()
    initial, initial_levels = load_initial()
    if initial.keys() != runs.keys() or initial_levels.keys() != levels.keys():
        raise ValueError("Missing initial model or level")
    with mpl.rc_context({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "mathtext.default": "regular",
        "font.size": 8, "text.color": INK, "axes.labelcolor": INK, "axes.labelsize": 9,
        "axes.labelpad": 5, "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": GRAY, "axes.linewidth": .65, "pdf.fonttype": 42,
        "savefig.bbox": None, "savefig.facecolor": "white", "figure.facecolor": "white",
        "xtick.color": INK, "ytick.color": INK, "xtick.major.width": .6, "ytick.major.width": .6,
        "xtick.major.size": 3, "ytick.major.size": 3, "axes.grid": False,
    }):
        stride = [("L2 stride 2 → 4", "L1/L2 context 3/3", STRIDE_PAIR)]
        depth = [
            ("1 level → 2 levels", f"L1 context {context}", pair)
            for context, pair in DEPTH_PAIRS.items()
        ]
        figures = {
            "probes": probe_figure(runs, initial),
            "collapse": collapse_figure(runs, levels, initial, initial_levels),
            "stride_depth": matched_figure(runs, initial, stride + depth),
            "stride": matched_figure(runs, initial, stride),
            "depth": matched_figure(runs, initial, depth),
        }
        for name, fig in figures.items():
            fig.savefig(HERE / f"{name}.pdf", metadata={"CreationDate": None})
            fig.savefig(HERE / f"{name}.png", dpi=600)


if __name__ == "__main__":
    main()
