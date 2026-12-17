"""Render the five untrained baseline figures and the E005 architecture comparison."""

import math
from dataclasses import dataclass
from pathlib import Path

import matplotlib as mpl
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from index.E001.plot import LABELS
from index.E004.baselines import LARGE_CHUNK, PROBES, STANDARD, read_tsv


HERE = Path(__file__).resolve().parent
STYLES = (("o", "#006BA6"), ("s", "#B04B00"))
TITLES = ("Linear", "kNN", "Mean of both probes")
SEEDS = "* Seed 0 uses reconstructed weights. Seeds 1 and 2 use saved initial weights."


@dataclass(frozen=True)
class Change:
    group: str
    label: str
    two_levels: bool
    deltas: tuple[float, ...]


def changes(row, group, label, two_levels, seed, reference):
    source = "saved" if seed else "reconstructed"
    if (int(row["seed"]), row["source"], row["reference"]) != (seed, source, reference):
        raise ValueError(f"Wrong initialization for {row['run_id']}")
    deltas = tuple(float(row[f"trained_{key}"]) - float(row[key]) for key in PROBES)
    for key, delta in zip(PROBES, deltas, strict=True):
        if not math.isfinite(delta) or not math.isclose(delta, float(row[f"delta_{key}"])):
            raise ValueError(f"Inconsistent {key} change for {row['run_id']}")
    return Change(group, label, two_levels, deltas)


def endpoints(experiment, count):
    rows = read_tsv(HERE.parent / experiment / "untrained.tsv")
    runs = {row["run_id"]: row for row in rows}
    if len(rows) != count or len(runs) != count:
        raise ValueError(f"Expected {count} distinct runs in {experiment}")
    return runs


def architecture_changes(runs):
    """Keep the same model order in each panel, regardless of job completion order."""
    records = []
    for seed in (0, 1, 2):
        for model, label in LABELS.items():
            run = (f"hjepa-e004-e005-81550-seed{seed}-{model}" if seed
                   else f"hjepa-screen-{model}-78036")
            if run in runs:
                group = f"Seed {seed}" if seed else "Seed 0*"
                records.append(changes(runs[run], group, label, "_l2-" in model, seed, run))
    if len(records) != len(runs):
        raise ValueError("Unrecognized architecture run")
    return records


def systems_changes():
    runs = endpoints("E003", 6)
    cases = (
        ("Dec 15", "Serial", "hjepa-e003-79547-baseline"),
        ("Dec 15", "Four workers", "hjepa-e003-79547-workers4"),
        ("Dec 16", "Serial", "hjepa-e003-LQpiOzIC-baseline"),
        ("Dec 16", "Four workers", "hjepa-e003-LQpiOzIC-workers4"),
        ("Dec 16", "Chunk 32", LARGE_CHUNK),
        ("Dec 16", "Checkpointing off", "hjepa-e003-LQpiOzIC-workers4-no-checkpoint"),
    )
    return [changes(runs[run], date, label, True, 0, LARGE_CHUNK if run == LARGE_CHUNK else STANDARD)
            for date, label, run in cases]


def style_axis(ax, title):
    ax.set_title(title, size=9, weight="bold", pad=8)
    ax.spines[["left", "right", "top"]].set_visible(False)
    ax.spines["bottom"].set_color("#83919A")
    ax.tick_params(axis="y", length=0, pad=5)
    ax.tick_params(axis="x", length=2, labelsize=7)


def plot(records, note, *, overview=False):
    starts, positions = {}, []
    for i, row in enumerate(records):
        starts.setdefault(row.group, i + .95 * len(starts))
        positions.append(i + .95 * (len(starts) - 1))
    height = 139 if overview else 40 + 6 * (len(records) + len(starts))
    fig = Figure(figsize=(180 / 25.4, height / 25.4))
    axes = fig.subplots(1, 3, sharex=True, sharey=True)
    if overview:
        fig.subplots_adjust(left=.24, right=.986, top=.854, bottom=.143, wspace=.09)
    else:
        # Leave a column for exact changes, including those too small to resolve at zero.
        fig.subplots_adjust(left=.24, right=.916, top=1 - 19 / height, bottom=20 / height, wspace=.55)
    axes[0].set_yticks(positions, [row.label for row in records])
    for group, start in starts.items():
        axes[0].text(-.92 if overview else -1.3, start - .9, group, weight="bold",
                     transform=axes[0].get_yaxis_transform(), va="center")
    for column, (ax, title) in enumerate(zip(axes, TITLES, strict=True)):
        style_axis(ax, title)
        ticks = (-.4, -.2, 0, .2, .4) if overview else (-.4, 0, .4)
        ax.set(xlim=(-.55, .55), ylim=(positions[-1] + .6, -1.35), xticks=ticks)
        ax.axvline(0, color="#38434D", ls=":", lw=1.15)
        for y, row in zip(positions, records, strict=True):
            marker, color = STYLES[row.two_levels]
            delta = row.deltas[column]
            ax.axhline(y, color="#E4E8EA", lw=.55, zorder=0)
            ax.plot([0, delta], [y, y], color=color, lw=1.15)
            ax.plot(delta, y, marker, color=color, ms=4, mfc=color if row.two_levels else "white")
            if not overview:
                ax.text(1.04, y, f"{delta:+.4f}".replace("-", "−"), va="center",
                        transform=ax.get_yaxis_transform(), size=7.5)
    handles = [Line2D([], [], marker=marker, color=color, ls="none", mfc=color if i else "white", ms=4.5)
               for i, (marker, color) in enumerate(STYLES)]
    labels = ["One level", "Two levels", "Untrained baseline"]
    if all(row.two_levels for row in records):
        handles = handles[1:]
        labels = ["Two levels (11/6)", "Untrained baseline"]
    handles.append(Line2D([], [], color="#38434D", ls=":", lw=1.15))
    fig.legend(handles, labels, loc="upper center", frameon=False, ncol=len(labels))
    fig.supxlabel("Change in validation MSE from initialization to update 2,188 (lower is better)",
                  y=.066 if overview else 8.5 / height, size=8)
    fig.text(.5, .022 if overview else 3 / height, note, ha="center", size=7.5, color="#444B50")
    return fig


def timing_controls():
    """E002 has only step-zero measurements, so use absolute scores on positive axes."""
    rows = sorted(read_tsv(HERE.parent / "E002/untrained.tsv"), key=lambda row: int(row["chunk"]))
    keys = [(r["chunk"], r["reference"], r["seed"], r["source"]) for r in rows]
    if keys != [("8", STANDARD, "0", "reconstructed"), ("32", LARGE_CHUNK, "0", "reconstructed")]:
        raise ValueError("Expected the two reconstructed seed-0 E002 controls")
    fig = Figure(figsize=(180 / 25.4, 51 / 25.4))
    axes = fig.subplots(1, 3, sharex=True, sharey=True)
    fig.subplots_adjust(left=.15, right=.91, top=.62, bottom=.35, wspace=.5)
    axes[0].set_yticks([0, 1], [f"Chunk {r['chunk']}" for r in rows])
    for ax, key, title in zip(axes, PROBES, TITLES, strict=True):
        style_axis(ax, title)
        ax.set(xlim=(0, 1.65), ylim=(1.6, -.6), xticks=(0, .5, 1, 1.5))
        for y, row in enumerate(rows):
            value = float(row[key])
            ax.axhline(y, color="#E4E8EA", lw=.55, zorder=0)
            ax.plot(value, y, "s", color=STYLES[1][1], ms=4)
            ax.text(1.04, y, f"{value:.6f}", va="center", transform=ax.get_yaxis_transform(), size=7.5)
    fig.suptitle("Untrained baseline   ·   FP32, two levels (11/6)   ·   Reconstructed seed 0", size=9, y=.955)
    fig.supxlabel("Validation MSE before the first optimizer update (lower is better)", y=.135, size=8)
    fig.text(.5, .049, "The 40-update timing trials did not measure trained probe scores.",
             ha="center", size=7.5, color="#444B50")
    return fig


def save(figure, path):
    figure.savefig(path.with_suffix(".pdf"), metadata={"CreationDate": None})
    figure.savefig(path.with_suffix(".png"), dpi=600)


def main():
    combined = {}
    for experiment, count, note in (
        ("E001", 10, "* Seed 0 uses reconstructed weights."),
        ("E004", 6, "Seed 1 uses saved initial weights."),
        ("E005", 6, SEEDS),
    ):
        runs = endpoints(experiment, count)
        for run, row in runs.items():
            if combined.setdefault(run, row) != row:
                raise ValueError(f"Conflicting scores for shared run {run}")
        save(plot(architecture_changes(runs), note), HERE.parent / experiment / "untrained")
    if len(combined) != 18:
        raise ValueError("Expected 18 distinct architecture runs")
    save(plot(architecture_changes(combined), SEEDS, overview=True), HERE / "overview")
    save(timing_controls(), HERE.parent / "E002/untrained")
    note = "Seed 0 uses reconstructed weights. Chunk 32 and Checkpointing off both use four workers."
    save(plot(systems_changes(), note), HERE.parent / "E003/untrained")


if __name__ == "__main__":
    with mpl.rc_context({"font.size": 8, "pdf.fonttype": 42, "text.color": "#1A2229"}):
        main()
