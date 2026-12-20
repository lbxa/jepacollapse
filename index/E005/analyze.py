"""Compute E005 paired effects and plot the five-checkpoint diagnostics."""

import csv
from dataclasses import dataclass
import json
import math
from pathlib import Path
from statistics import mean

import matplotlib as mpl
from matplotlib.figure import Figure
from matplotlib.lines import Line2D


HERE = Path(__file__).resolve().parent
STEPS = (0, 547, 1094, 1641, 2188)
SINGLE, DOUBLE = "l1-w2s2c3", "l1-w2s2c3_l2-w1s2c3"
SERIES = {
    (SINGLE, 1): ("L1 alone", "#525B61", "o", "--"),
    (DOUBLE, 1): ("L1 in the two-level model", "#006BA6", "s", "-"),
    (DOUBLE, 2): ("L2 in the two-level model", "#B04B00", "^", ":"),
}


@dataclass(frozen=True)
class Probe:
    linear: float
    knn: float

    @property
    def scores(self):
        return self.linear, self.knn, (self.linear + self.knn) / 2


@dataclass(frozen=True)
class Diagnostic:
    spread: float
    rank: float
    temporal_rank: float
    forecast_ratio: float


def rows(filename):
    with (HERE / filename).open(newline="") as stream:
        yield from csv.DictReader(stream, delimiter="\t")


def read_pairs():
    expected = {}
    for seed in (0, 1, 2):
        for model in (SINGLE, DOUBLE):
            run = (f"hjepa-screen-{model}-78036" if seed == 0 else
                   f"hjepa-e004-e005-81550-seed{seed}-{model}")
            expected[run] = seed, model

    probes = {}
    for row in rows("results.tsv"):
        key = expected[row["run_id"]]
        if (key in probes or int(row["seed"]) != key[0] or row["status"] != "completed"
                or row["steps"] != "2188"):
            raise ValueError(f"Unexpected or duplicate result for {key}")
        scores = Probe(float(row["linear_mse"]), float(row["knn_mse"]))
        if not all(math.isfinite(x) and x >= 0 for x in scores.scores):
            raise ValueError(f"Invalid probe scores for {key}")
        probes[key] = scores
    if probes.keys() != set(expected.values()):
        raise ValueError("Expected three complete E005 pairs")

    diagnostics = {}
    for row in rows("diagnostics.tsv"):
        seed, model = expected[row["run_id"]]
        level, step = int(row["level"]), int(row["step"])
        key = seed, model, level, step
        if (key in diagnostics or seed != int(row["seed"]) or model != row["experiment"]
                or row["status"] != "completed" or row["collapsed"] != "False"):
            raise ValueError(f"Unexpected or duplicate diagnostic for {key}")
        if step == STEPS[-1] and level == (1 if model == SINGLE else 2):
            if probes[seed, model] != Probe(float(row["linear_mse"]), float(row["knn_mse"])):
                raise ValueError(f"Probe mismatch for {key}")
        values = [float(row[k]) for k in ("rms_std", "covariance_rank", "temporal_effective_rank",
                                          "prediction_mse", "persistence_mse")]
        if not all(math.isfinite(x) and x > 0 for x in values):
            raise ValueError(f"Expected positive measurements for {key}")
        diagnostics[key] = Diagnostic(*values[:3], values[3] / values[4])
    if diagnostics.keys() != {(s, m, l, t) for s in (1, 2) for m, l in SERIES for t in STEPS}:
        raise ValueError("Expected five checkpoints for each model, level and fresh seed")
    return probes, diagnostics


def paired_summary(probes):
    deltas = []
    print("seed\tlinear_delta\tknn_delta\tmean_delta")
    for seed in (0, 1, 2):
        one, two = (probes[seed, model].scores for model in (SINGLE, DOUBLE))
        delta = tuple(b - a for a, b in zip(one, two, strict=True))
        deltas.append(delta)
        print(seed, *delta, sep="\t")
    for name, group in (("Fresh", deltas[1:]), ("All", deltas)):
        for score, values in zip(("linear", "kNN", "mean"), zip(*group), strict=True):
            print(f"{name} {score}  {mean(values):+.4f}  [{min(values):+.4f}, {max(values):+.4f}]")


def checkpoint_scores(probes):
    """Join the retrospective A100 measurements with the original final scores."""
    history = {}
    for (seed, model), score in probes.items():
        if seed in (1, 2):
            history[f"hjepa-e004-e005-81550-seed{seed}-{model}"] = {STEPS[-1]: score}
    with (HERE / "reprobe.jsonl").open() as stream:
        for row in map(json.loads, stream):
            series = history[row["run_id"]]
            step = row["step"]
            point = Probe(row["linear_mse"], row["knn_mse"])
            if (step not in STEPS[:-1] or step in series or "A100" not in row["gpu"]
                    or not all(math.isfinite(x) and x >= 0 for x in point.scores)):
                raise ValueError(f"Invalid or repeated measurement for {row['run_id']} at {step}")
            series[step] = point
    if any(series.keys() != set(STEPS) for series in history.values()):
        raise ValueError("Expected five measurements per E005 run")
    # E001 retained final weights only. Never connect the reconstructed start to
    # the endpoint through missing updates.
    references = {r["run_id"]: r for r in rows("untrained.tsv")}
    for model in (SINGLE, DOUBLE):
        run = f"hjepa-screen-{model}-78036"
        row = references[run]
        if row["source"] != "reconstructed":
            raise ValueError("Expected a reconstructed seed-0 baseline")
        history[run] = {0: Probe(float(row["linear_mse"]), float(row["knn_mse"])),
                        STEPS[-1]: probes[0, model]}
    with (HERE / "probe_history.tsv").open("w", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(["run_id", "step", "source", "linear_mse", "knn_mse", "mean_mse"])
        for run, series in sorted(history.items()):
            for step in sorted(series):
                source = "training" if step == STEPS[-1] else "retrospective"
                if step == 0 and references[run]["source"] == "reconstructed":
                    source = "reconstructed"
                writer.writerow([run, step, source, *series[step].scores])
    return history


def plot_history(history):
    fig = Figure(figsize=(180 / 25.4, 139 / 25.4))
    axes = fig.subplots(3, 3, sharex=True, sharey="col")
    fig.subplots_adjust(left=.10, right=.975, top=.86, bottom=.14, wspace=.30, hspace=.22)
    for ax, title in zip(axes[0], ("Linear", "kNN", "Mean of both probes"), strict=True):
        ax.set_title(title, weight="bold", size=9, pad=8)
    for seed, panels in enumerate(axes):
        panels[0].set_ylabel("Seed 0*" if not seed else f"Seed {seed}", weight="bold", labelpad=6)
        for column, ax in enumerate(panels):
            for model, label, color, marker, style in (
                (SINGLE, "Single 3", "#006BA6", "o", "--"),
                (DOUBLE, "Two levels (3/3)", "#B04B00", "s", "-"),
            ):
                run = f"hjepa-e004-e005-81550-seed{seed}-{model}" if seed else f"hjepa-screen-{model}-78036"
                points = history[run]
                steps = sorted(points)
                values = [points[s].scores[column] for s in steps]
                ax.axhline(values[0], color=color, ls=":", lw=1.15, zorder=1)
                ax.plot(steps, values, ls=style if seed else "none", color=color, marker=marker, lw=1.25, ms=4,
                        mfc="white" if model == SINGLE else color, label=label)
            ax.set_xticks(STEPS, [f"{s:,}" for s in STEPS])
            ax.tick_params(length=2, pad=3)
            ax.margins(x=.065, y=.12)
            ax.set_axisbelow(True)
            ax.grid(axis="y", lw=.55, color="#DFE3E6")
    handles, labels = axes[1, 0].get_legend_handles_labels()
    handles.append(Line2D([], [], color="#444B50", ls=":", lw=1.25))
    fig.legend(handles, [*labels, "Untrained baseline"], loc="upper center", ncol=3, frameon=False)
    fig.supxlabel("Optimizer update", fontsize=8, y=.068)
    fig.text(.5, .022, "* Seed 0 has a reconstructed baseline and one saved checkpoint at update 2,188.",
             ha="center", size=7.5, color="#444B50")
    fig.supylabel("Validation MSE", fontsize=8, x=.008)
    fig.savefig(HERE / "probe_history.pdf", metadata={"CreationDate": None})
    fig.savefig(HERE / "probe_history.png", dpi=600)


def plot_probes(probes):
    """Pair each final readout with its own step-zero score at exactly the same k."""
    initial = {r["run_id"]: r for r in rows("untrained.tsv")}
    settings = {}
    baselines = set()
    for row in rows("sensitivity.tsv"):
        key = int(row["seed"]), int(row["k"])
        if key in settings:
            raise ValueError(f"Repeated comparison {key}")
        baselines.add(float(row["train_mean_mse"]))
        settings[key] = float(row["single_mse"]), float(row["double_mse"])
    ks = (5, 10, 20, 50)
    if settings.keys() != {(s, k) for s in (1, 2) for k in ks} or len(baselines) != 1:
        raise ValueError("Expected a common baseline and four matched k values for both seeds")
    baseline, = baselines
    fig = Figure(figsize=(180 / 25.4, 90 / 25.4))
    axes = fig.subplots(1, 2, sharex=True, sharey=True)
    fig.subplots_adjust(left=.135, right=.975, top=.78, bottom=.18, wspace=.10)
    for seed, ax in enumerate(axes, start=1):
        linear = (probes[seed, SINGLE].linear, probes[seed, DOUBLE].linear)
        reference = ax.axvline(baseline, ls="--", lw=1, color="#525B61")
        trained = [linear] + [settings[seed, k] for k in ks]
        fields = ["linear_mse"] + [f"knn_mse_k{k}" for k in ks]
        for i, (model, color, marker) in enumerate(((SINGLE, "#006BA6", "o"), (DOUBLE, "#B04B00", "s"))):
            row = initial[f"hjepa-e004-e005-81550-seed{seed}-{model}"]
            for pos, field in enumerate(fields):
                y = pos + (i - .5) * .34
                a, b = float(row[field]), trained[pos][i]
                ax.plot([a, b], [y, y], color=color, lw=1)
                ax.plot(a, y, "D", ms=4.6, mec=color, mfc="white")
                ax.plot(b, y, marker, ms=4, color=color)
        ax.set_title(f"Seed {seed}", weight="bold", size=9)
        ax.set(yticks=range(5), yticklabels=["Linear"] + [f"kNN   k = {k}" for k in ks],
               ylim=(4.5, -.5))
        ax.margins(x=.065)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", color="#DFE3E6", linewidth=.5)
        ax.set_axisbelow(True)
    handles = [Line2D([], [], ls="none", marker=marker, color=color, mfc=fill, ms=4.6)
               for marker, color, fill in (("D", "#525B61", "white"), ("o", "#006BA6", "#006BA6"),
                                           ("s", "#B04B00", "#B04B00"))]
    fig.legend([*handles, reference], ["Untrained baseline", "Single 3", "Two levels (3/3)", "Training mean"],
               loc="upper center", ncol=4, frameon=False, columnspacing=1.4, handletextpad=.5)
    fig.supxlabel("Validation MSE (lower is better)", fontsize=8, y=.035)
    fig.savefig(HERE / "probes.pdf", metadata={"CreationDate": None})
    fig.savefig(HERE / "probes.png", dpi=600)


def plot(diagnostics):
    fig = Figure(figsize=(180 / 25.4, 90 / 25.4))
    axes = fig.subplots(2, 4, sharex=True, sharey="col")
    fig.subplots_adjust(left=.095, right=.984, bottom=.16, top=.79, wspace=.37, hspace=.28)
    titles = ("RMS spread", "Covariance rank", "Temporal rank", "Forecast / copy MSE")
    for ax, title in zip(axes[0], titles, strict=True):
        ax.set_title(title, fontsize=8.5, weight="bold", pad=8)
    for seed, panels in enumerate(axes, start=1):
        panels[0].set_ylabel(f"Seed {seed}", weight="bold", labelpad=5)
        for i, (ax, metric) in enumerate(zip(panels, ("spread", "rank", "temporal_rank", "forecast_ratio"),
                                             strict=True)):
            if i in (0, 3):
                ax.set_yscale("log")
            if i == 3:
                ax.axhline(1, lw=.7, color="#91989D")
            for (model, level), (label, color, marker, line) in SERIES.items():
                values = [getattr(diagnostics[seed, model, level, step], metric) for step in STEPS]
                ax.plot(STEPS, values, ls=line, color=color, lw=1.1, marker=marker, ms=4,
                        mec=color, mfc="white" if model == SINGLE else color, mew=.8, label=label)
            ax.set_xticks(STEPS[::2], ["0", "1,094", "2,188"])
            ax.tick_params(length=2, width=.5, pad=2)
            ax.grid(axis="y", lw=.4, color="#DFE3E6")
            ax.set_axisbelow(True)
    for ax in axes[0, 1:3]:
        ax.set_ylim(bottom=0)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False)
    fig.supxlabel("Optimizer update  (0 = Untrained baseline)", fontsize=8, y=.025)
    fig.savefig(HERE / "diagnostics.pdf", metadata={"CreationDate": None})
    fig.savefig(HERE / "diagnostics.png", dpi=600)


if __name__ == "__main__":
    probes, diagnostics = read_pairs()
    paired_summary(probes)
    with mpl.rc_context({"font.size": 8, "pdf.fonttype": 42, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.linewidth": .6, "axes.edgecolor": "#7C878E",
                         "xtick.labelsize": 7, "ytick.labelsize": 7}):
        plot_history(checkpoint_scores(probes))
        plot_probes(probes)
        plot(diagnostics)
