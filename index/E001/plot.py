"""Render the E001 overview and matched comparisons from the local TSV snapshots."""

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from string import ascii_uppercase

import matplotlib as mpl
from matplotlib.figure import Figure
from matplotlib.ticker import LogLocator, NullFormatter, NullLocator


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


def layout(left_title, right_title):
    """Keep the two figures aligned at their final, double-column print size."""
    fig = Figure(figsize=(180 / 25.4, 76 / 25.4))
    left, right = fig.subplots(1, 2, width_ratios=(1.2, 1))
    fig.subplots_adjust(left=.090, right=.973, bottom=.18, top=.855, wspace=.48)
    for x, letter, title in [(.017, "A", left_title), (.511, "B", right_title)]:
        fig.text(x, .937, letter, fontsize=11, weight="bold", va="center")
        fig.text(x + .034, .937, title, fontsize=9, weight="bold", va="center")
    right.spines["left"].set_visible(False)
    right.tick_params(axis="y", length=0, pad=6)
    right.set_axisbelow(True)
    right.grid(axis="y", lw=.5, color="#DFE3E6", linestyle=(0, (1.5, 2)))
    return fig, left, right


def scatter(ax, points, offsets):
    """Offsets in print points keep labels clear without moving measurements."""
    for label, xy in points.items():
        focus = label in (SINGLE, BASE)
        color = BLUE if focus else GRAY
        ax.plot(*xy, marker="D" if label == BASE else "o", ms=5.1 if focus else 4,
                mfc="white" if label == SINGLE else color, mec=color,
                mew=1.2 if label == SINGLE else 0, linestyle="none")
        dx, dy = offsets[label]
        align = "center" if dx == 0 else "right" if dx < 0 else "left"
        ax.annotate(label, xy, xytext=(dx, dy), textcoords="offset points",
                    ha=align, va="center", color=color,
                    weight="bold" if focus else "normal", size=8 if focus else 7.5)


def paired_points(ax, rows, series):
    """Connect only observations from the same comparison. A missing L2 stays blank."""
    positions = range(len(rows))
    ax.set_yticks(positions, [label for label, _, _ in rows])
    ax.set_ylim(len(rows) - .4, -.6)
    # Separate close markers vertically. The quantitative x positions stay exact.
    pt = ax.figure.dpi / 72
    row_height = ax.bbox.height / len(rows)
    first_y, second_y = [], []
    for y, (_, first, second) in enumerate(rows):
        offset = 0
        if second is not None:
            x1, x2 = ax.transData.transform([(first, y), (second, y)])[:, 0]
            if abs(x2 - x1) < 5.5 * pt:
                offset = 2.7 * pt / row_height
            ax.plot([first, second], [y - offset, y + offset], color=RULE, lw=.8, zorder=1)
        first_y.append(y - offset)
        second_y.append(y + offset)
    ax.plot([a for _, a, _ in rows], first_y, "o", ms=4.1, mew=.9,
            mec=INK, mfc="white", label=series[0])
    ax.plot([b for _, _, b in rows], second_y, "s", ms=3.9, mew=0,
            color=BLUE, label=series[1])
    ax.legend(ncol=2, frameon=False, loc="center right",
              bbox_to_anchor=(.982, .937), bbox_transform=ax.figure.transFigure,
              borderpad=0, borderaxespad=0, columnspacing=1.2, handlelength=1,
              handletextpad=.4)


def probe_figure(runs):
    fig, ax, change = layout("Validation error by L1/L2 context", "Matched comparisons")
    ax.set(xlim=(.4, .93), ylim=(.98, 1.51), xticks=[.4, .5, .6, .7, .8, .9],
           yticks=[1, 1.1, 1.2, 1.3, 1.4, 1.5], xlabel="Linear MSE", ylabel="kNN MSE")
    scatter(ax, {k: (v.linear, v.knn) for k, v in runs.items()}, {
        SINGLE: (0, -9), BASE: (7, 0), "Single 11": (-5, 5), "11/3": (5, -3),
        "11/6": (5, 1), "3/2": (5, 0), "3/5": (-5, 0), "3/6": (5, -2),
        STRIDE: (5, 4), WIDE: (5, 0),
    })

    # Only the stride-4 model has a matched wide-window variant.
    contrasts = [(f"Add L2 to {ref}", ref, alt) for ref, alt in DEPTH_PAIRS.values()] + [
        ("L1 context  3 → 11", BASE, "11/3"),
        ("L2 context  3 → 2", BASE, "3/2"),
        ("L2 context  3 → 5", BASE, "3/5"),
        ("L2 context  3 → 6", BASE, "3/6"),
        ("L2 stride  2 → 4", *STRIDE_PAIR),
        ("L1 window  2 → 6", STRIDE, WIDE),
    ]
    rows = []
    for name, ref, alt in contrasts:
        before, after = runs[ref], runs[alt]
        rows.append((name, after.linear - before.linear, after.knn - before.knn))
    change.set(xlim=(-.29, .46), xlabel="Change in MSE")
    change.set_xticks([-.2, 0, .2, .4], ["−0.2", "0", "+0.2", "+0.4"])
    change.axvline(0, color=GRAY, lw=.7, ls=(0, (3, 2)), zorder=0)
    paired_points(change, rows, ("Linear", "kNN"))
    return fig


def collapse_figure(runs, levels):
    fig, ax, errors = layout("Final embedding by L1/L2 context", "Next-state prediction")
    ax.set(yscale="log", xlim=(40, 177), ylim=(95, 1200), xticks=[50, 75, 100, 125, 150, 175],
           xlabel="Effective covariance rank", ylabel=r"RMS spread ($\times 10^{-6}$, log scale)")
    ax.set_yticks([100, 200, 400, 800], ["100", "200", "400", "800"])
    ax.yaxis.set_minor_locator(NullLocator())
    scatter(ax, {k: (v.rank, 1e6 * v.spread) for k, v in runs.items()}, {
        SINGLE: (-7, 3), BASE: (6, 0), "Single 11": (5, 0), "11/3": (5, 0),
        "11/6": (5, -3), "3/2": (-5, -4), "3/5": (5, 0), "3/6": (-5, -1),
        STRIDE: (-5, -1), WIDE: (0, 10),
    })

    rows = []
    for label in LABELS.values():
        lower, upper = levels[label, 1], levels.get((label, 2))
        rows.append((label, lower.error_ratio, upper.error_ratio if upper else None))
    errors.set(xscale="log", xlim=(1000, 170000), xlabel="Predictor MSE / copy MSE (log scale)")
    errors.set_xticks([1e3, 1e4, 1e5], ["1,000", "10,000", "100,000"])
    errors.xaxis.set_minor_locator(LogLocator(subs=(2, 5)))
    errors.xaxis.set_minor_formatter(NullFormatter())
    paired_points(errors, rows, ("L1", "L2"))
    return fig


def matched_figure(runs, comparisons):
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
    fig = Figure(figsize=(width / 25.4, 55 / 25.4))
    axes = fig.subplots(1, n, sharey=True, squeeze=False)[0]
    fig.subplots_adjust(left=26 / width, right=1 - 1 / width, bottom=.055, top=.745, wspace=0)
    for letter, ax, (title, setting, pair) in zip(ascii_uppercase, axes, comparisons):
        before, after = (runs[label] for label in pair)
        # Compute each run's mean MSE before taking the percentage change.
        changes = [100 * (getattr(after, key) / getattr(before, key) - 1) for _, key in metrics]
        bars = ax.barh(rows, changes, height=.48, color=[BLUE] * 3 + [GRAY] * 2)
        ax.bar_label(bars, labels=[f"{v:+.1f}%".replace("-", "−") for v in changes],
                     padding=3, fontsize=8)
        ax.axvline(0, color=INK, lw=.65, zorder=0)
        ax.set(xlim=(-64, 76), ylim=(5.1, -.6), xticks=[])
        ax.set_yticks(rows, [label for label, _ in metrics])
        ax.tick_params(axis="y", length=0, pad=5)
        ax.spines[:].set_visible(False)
        ax.text(0, 1.22, title, transform=ax.get_xaxis_transform(), ha="center", va="center",
                weight="bold", fontsize=9)
        ax.text(0, 1.07, setting, transform=ax.get_xaxis_transform(), ha="center", va="center", color=GRAY)
        if n > 1:
            ax.text(.045, 1.22, letter, transform=ax.transAxes, va="center",
                    fontsize=11, weight="bold")
    return fig


def main():
    runs, levels = load_screen()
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
            "probes": probe_figure(runs),
            "collapse": collapse_figure(runs, levels),
            "stride_depth": matched_figure(runs, stride + depth),
            "stride": matched_figure(runs, stride),
            "depth": matched_figure(runs, depth),
        }
        for name, fig in figures.items():
            fig.savefig(HERE / f"{name}.pdf", metadata={"CreationDate": None})
            fig.savefig(HERE / f"{name}.png", dpi=600)


if __name__ == "__main__":
    main()
