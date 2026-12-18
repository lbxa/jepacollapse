"""Plot the E010 validation spectrum and training-fitted PCA coordinates."""

import csv

import matplotlib as mpl
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from index.E010.compare import HERE, PRIMARY, SEEDS, STEPS, load
from index.E010.plot import INK, READOUTS, STYLE


def read_data():
    expected = set(load())
    stats, clouds = {}, {}
    with np.load(HERE / "pca_scores.npz", allow_pickle=False) as data, (HERE / "geometry.tsv").open() as src:
        trajectories = [s.rsplit(":", 1)[0] for s in data["ids_val"]]
        groups = np.unique(trajectories, return_inverse=True)[1]
        for row in csv.DictReader(src, delimiter="\t"):
            seed, model, level, step = int(row["seed"]), row["contexts"], int(row["level"]), int(row["step"])
            key = seed, model, level, step
            expected.remove(key)
            values = {k: float(v) for k, v in row.items() if k not in ("contexts", "run_id", "hf_verified")}
            points = data[f"{row['run_id']}/{step}/{level}"]
            points = points - points.mean(axis=0)
            np.testing.assert_allclose(points.var(axis=0).sum(), values["projected_fraction"] *
                                       1024 * values["rms_std"]**2)
            stats[key] = values
            clouds[key] = points
    if expected:
        raise ValueError(f"Missing E010 projections: {expected}")
    return stats, clouds, groups


def labels(readouts):
    return [f"Single {model}" if "/" not in model else f"{model} at L{level}" for model, level in readouts]


def histories(stats, readouts, spectrum):
    # Keep the same axis limits for every context comparison in each PDF.
    metrics = (
        ("pc1_fraction", "PC1 variance (%)", (0, 21)),
        ("pc3_cumulative", "PCs 1–3 variance (%)", (0, 45)),
        ("components_90", "PCs for 90% variance", (0, 280)),
    ) if spectrum else (
        ("covariance_rank", "Effective rank", (0, 220)),
        ("rms_std", "Spread / initial spread", (.0007, 16)),
        ("mean_pairwise_cosine", "1 − mean cosine", (2e-9, 1.2)),
    )
    fig = Figure(figsize=(7.3, 5.9))
    axes = fig.subplots(3, 3, sharex=True, sharey="row")
    fig.subplots_adjust(left=.115, right=.98, top=.865, bottom=.105, wspace=.11, hspace=.17)
    for col, seed in enumerate(SEEDS):
        axes[0, col].set_title(f"Seed {seed}", pad=8)
        for row, (metric, label, limits) in enumerate(metrics):
            ax = axes[row, col]
            ax.set_xticks(STEPS, ("0", "547", "1,094", "1,641", "2,188"), fontsize=7)
            ax.grid(axis="y", color="#DDE4E9", lw=.55)
            if col == 0:
                ax.set_ylabel(label)
            if not spectrum and row:
                ax.set_yscale("log")
                ax.tick_params(axis="y", which="minor", length=0)
            if metric == "rms_std":
                ax.axhline(1, ls="--", color=INK, lw=.7, zorder=1)
            ax.set_ylim(*limits)
            for (model, level), (_, color, marker) in zip(readouts, READOUTS, strict=True):
                y = np.array([stats[seed, model, level, t][metric] for t in STEPS])
                if metric == "rms_std":
                    y /= y[0]
                elif metric == "mean_pairwise_cosine":
                    y = 1 - y
                elif metric.endswith(("_fraction", "_cumulative")):
                    y *= 100
                if not np.all((limits[0] <= y) & (y <= limits[1])):
                    raise ValueError(f"Values outside the plotted range for {metric}")
                ax.plot(STEPS, y, color=color, marker=marker, lw=1.2, ms=4, mew=.45, mec="white")
                ax.plot(0, y[0], color=color, marker=marker, mfc="white", ms=4, mew=.9)
    handles = [Line2D([], [], marker=mark, color=color, label=name, lw=1.2, ms=4)
               for name, (_, color, mark) in zip(labels(readouts), READOUTS, strict=True)]
    handles.append(Line2D([], [], marker="o", mfc="white", color=INK, ls="", label="Untrained baseline", ms=4))
    fig.legend(handles=handles, loc="upper center", ncols=4, columnspacing=1.5)
    fig.supxlabel("Optimizer updates", size=8, y=.022)
    return fig


def projections(stats, clouds, groups, readouts, seed, normalized):
    fig = Figure(figsize=(8.4, 5.8))
    axes = fig.subplots(3, 5, subplot_kw=dict(projection="3d", proj_type="ortho", computed_zorder=False))
    fig.subplots_adjust(left=.098, right=.99, top=.865, bottom=.115, wspace=.02, hspace=.23)
    radius = max(np.abs(clouds[seed, model, level, step]).max() for model, level in readouts for step in STEPS)
    limit = 1.85 if normalized else float(f"{radius * 1.05:.2g}")
    for i, ((model, level), label, (_, color, _)) in enumerate(zip(readouts, labels(readouts), READOUTS, strict=True)):
        for j, step in enumerate(STEPS):
            key = seed, model, level, step
            scores = clouds[key]
            if normalized:
                scores = scores / (np.sqrt(1024) * stats[key]["rms_std"])
            if np.abs(scores).max() > limit:
                raise ValueError(f"Projection exceeds the plotted range for {key}")
            centers = np.stack([scores[groups == t].mean(axis=0) for t in range(24)])
            ax = axes[i, j]
            ax.view_init(elev=32, azim=-48)
            ax.set_box_aspect((1, 1, 1), zoom=1.48)
            ax.set_axis_off()
            for k, direction in enumerate(np.eye(3), 1):
                ax.plot(*np.outer(direction, [-limit, limit]), color="#A3B0B8", lw=.52, zorder=0)
                if i == j == 0:
                    ax.text(*(direction * limit * 1.09), f"PC{k}", fontsize=6.5, ha="center", va="center")
            ax.scatter(*scores.T, color=color, alpha=.32, s=1.45, depthshade=False, edgecolors="none",
                       rasterized=True, zorder=1)
            ax.scatter(*centers.T, facecolors="none", edgecolors=INK, s=5, linewidths=.45,
                       depthshade=False, zorder=2)
            ax.set(xlim=(-limit, limit), ylim=(-limit, limit), zlim=(-limit, limit))
            if not i:
                ax.set_title(f"{step:,}" if step else "Untrained baseline", fontsize=8, pad=5)
            if not j:
                ax.text2D(-.18, .5, label, rotation=90, va="center", ha="center", transform=ax.transAxes,
                          fontsize=9, weight="bold", color=color)
            ax.text2D(.5, -.065, f"{stats[key]['projected_fraction']:.1%}", ha="center",
                      transform=ax.transAxes, fontsize=8)
    scale = "RMS radii" if normalized else "embedding units"
    fig.text(.035, .957, f"Seed {seed}   /   Optimizer updates", weight="bold", fontsize=10)
    fig.text(.975, .957, f"Axis endpoints ±{limit:g} {scale}", ha="right")
    handles = [Line2D([], [], ls="", marker="o", ms=3, color=INK, mfc=face, label=label)
               for face, label in ((INK, "1,200 windows"), ("none", "24 trajectory means"))]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(.02, .012), ncols=2, handletextpad=.2)
    fig.text(.975, .038, "Percent of validation variance on three training axes", ha="right")
    return fig


def main():
    stats, clouds, groups = read_data()
    comparisons = [((low, 1), (f"{low}/{high}", 1), (f"{low}/{high}", 2))
                   for low in ("3", "11") for high in ("3", "6")]
    for name in ("collapse", "spectrum", "projections"):
        with PdfPages(HERE / f"{name}.pdf", metadata={"CreationDate": None}) as pdf:
            for readouts in comparisons:
                if name == "projections":
                    for seed in SEEDS:
                        for normalized in (True, False):
                            fig = projections(stats, clouds, groups, readouts, seed, normalized)
                            if readouts == PRIMARY and seed == SEEDS[0] and normalized:
                                fig.savefig(HERE / f"{name}.png", dpi=400)
                            pdf.savefig(fig, dpi=300)
                            fig.clear()
                else:
                    fig = histories(stats, readouts, name == "spectrum")
                    if readouts == PRIMARY:
                        fig.savefig(HERE / f"{name}.png", dpi=450)
                    pdf.savefig(fig)
                    fig.clear()


if __name__ == "__main__":
    with mpl.rc_context(STYLE):
        main()
