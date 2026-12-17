"""Reproduce the E001 and E004 PCA comparisons from saved validation coordinates."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D


HERE = Path(__file__).resolve().parent
INK, BLUE = "#1A2229", "#006BA6"


def run_id(lower, upper, seed):
    suffix = f"_l2-w1s2c{upper}" if upper else ""
    if seed == 1:
        return f"hjepa-e004-e005-81550-seed1-l1-w2s2c{lower}{suffix}"
    return f"hjepa-screen-l1-w2s2c{lower}{suffix}-78036"


def diagnostics(seed):
    selected = {run_id(c, u, seed) for c in (3, 11) for u in (None, 3, 6)}
    path = HERE / "diagnostics.tsv" if seed else HERE.parent / "E001/collapse.tsv"
    with path.open() as source:
        rows = [r for r in csv.DictReader(source, delimiter="\t")
                if r["run_id"] in selected and r["step"] == "2188"]
    records = {(r["run_id"], int(r["level"])): r for r in rows}
    if not seed and any((r["embedding_dim"], r["num_windows"]) != ("1024", "1200") for r in rows):
        raise ValueError("Expected 1,024-dimensional E001 embeddings for all 1,200 windows")
    expected = {(run, 1) for run in selected} | {(run, 2) for run in selected if "_l2-" in run}
    if records.keys() != expected or len(rows) != len(expected):
        raise ValueError("Expected six context controls and all ten level readouts")
    return records


def extract(directory, records, output_path):
    """Keep scores and ID alignment locally. The original archives also contain large grids."""
    coordinates = {}
    ids = None
    for run in sorted({name for name, _ in records}):
        folder = directory
        if "experiment" in records[run, 1]:
            folder = folder / records[run, 1]["experiment"] / "probes"
        with np.load(folder / run / "collapse_2188.npz", allow_pickle=False) as data:
            if int(data["train/step"]) != 2188:
                raise ValueError(f"Unexpected checkpoint for {run}")
            if ids is None:
                ids, targets = data["ids_val"], data["y_val"]
            np.testing.assert_array_equal(data["ids_val"], ids)
            np.testing.assert_array_equal(data["y_val"], targets)
            for level in (1, 2) if (run, 2) in records else (1,):
                prefix = f"level_{level}/"
                row = records[run, level]
                axes, scores = data[prefix + "axes"], data[prefix + "scores"]
                np.testing.assert_allclose(axes @ axes.T, np.eye(3), atol=1e-10)
                total = np.sum(data[prefix + "std_per_dimension"] ** 2)
                np.testing.assert_equal(axes.shape, (3, 1024))
                np.testing.assert_allclose(total, axes.shape[1] * float(row["rms_std"])**2)
                np.testing.assert_allclose(scores.var(axis=0), np.diag(
                    axes @ data[prefix + "covariance_matrix"] @ axes.T), rtol=1e-7)
                coordinates[run, level] = scores
    with output_path.open("w", newline="") as output:
        writer = csv.writer(output, delimiter="\t", lineterminator="\n")
        writer.writerow(["run_id", "level", "window_id", "alpha", "zeta", "pc1", "pc2", "pc3"])
        for key, scores in coordinates.items():
            for window, target, score in zip(ids, targets, scores, strict=True):
                writer.writerow([*key, window, *target, *score])


def analyze(records, scores_path, summary_path):
    samples = defaultdict(list)
    with scores_path.open() as source:
        for row in csv.DictReader(source, delimiter="\t"):
            samples[row["run_id"], int(row["level"])].append(row)
    if samples.keys() != records.keys():
        raise ValueError("PCA scores and E001 readouts differ")

    clouds, summary = {}, []
    windows = None
    for key, rows in samples.items():
        record = records[key]
        ids = [r["window_id"] for r in rows]
        if windows is None:
            windows = ids
        if ids != windows or len(set(ids)) != 1200 or len(ids) != 1200:
            raise ValueError(f"Unmatched validation windows for {key}")
        scores = np.array([[r["pc1"], r["pc2"], r["pc3"]] for r in rows], dtype=float)
        if not np.isfinite(scores).all():
            raise ValueError(f"Invalid coordinates for {key}")
        trajectory = np.array([window.rsplit(":", 1)[0] for window in ids])
        groups, group_index = np.unique(trajectory, return_inverse=True)
        if len(groups) != 24:
            raise ValueError(f"Unexpected trajectory count for {key}")
        centers = np.stack([scores[trajectory == name].mean(axis=0) for name in groups])
        # Use all D features for total variance, not just the three plotted coordinates.
        spread = float(record["rms_std"])
        total = 1024 * spread**2
        pc = scores.var(axis=0)
        within = np.mean(np.sum((scores - centers[group_index])**2, axis=1))
        share = 100 * pc.sum() / total
        if "relative_spread" in record:
            relative = float(record["relative_spread"])
            np.testing.assert_allclose(share, 100 * float(record["projected_fraction"]))
            np.testing.assert_allclose(within / pc.sum(), float(record["within_projected_fraction"]))
        else:
            norm_sq = float(record["embedding_norm_mean"])**2 + float(record["embedding_norm_std"])**2
            relative = np.sqrt(total / norm_sq)
        summary.append(dict(
            run_id=key[0], level=key[1], step=2188, windows=len(ids), trajectories=len(groups),
            rms_std=spread, relative_spread_pct=100 * relative,
            covariance_rank=record["covariance_rank"], pc1_pct=100 * pc[0] / total,
            pc2_pct=100 * pc[1] / total, pc3_pct=100 * pc[2] / total,
            projected_pct=share, within_trajectory_pct_of_projected=100 * within / pc.sum(),
        ))
        clouds[key] = scores, centers, share
    with summary_path.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=summary[0], delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary)
    return clouds


def projection_figure(clouds, seed, *, first_level=False, figure=Figure):
    folder = HERE if seed else HERE.parent / "E001"
    with (folder / "untrained.tsv").open() as stream:
        references = {r["run_id"]: r for r in csv.DictReader(stream, delimiter="\t")}
    endpoint = .020 if seed else .010
    scale = 10 / endpoint
    fig = figure(figsize=(180 / 25.4, 127 / 25.4))
    axes = fig.subplots(2, 3, subplot_kw={"projection": "3d", "proj_type": "ortho",
                                          "computed_zorder": False})
    fig.subplots_adjust(left=.06, right=.985, bottom=.13, top=.92, wspace=.01, hspace=.23)
    titles = ("One level", "Two levels, L2 context 3", "Two levels, L2 context 6")
    for i, lower in enumerate((3, 11)):
        for j, upper in enumerate((None, 3, 6)):
            ax = axes[i, j]
            level = 1 if first_level or upper is None else 2
            run = run_id(lower, upper, seed)
            scores, centers, share = clouds[run, level]
            initial = 100 * float(references[run][f"l{level}_projected_fraction"])
            if i or j:
                ax.shareview(axes[0, 0])
            else:
                ax.view_init(elev=32, azim=-48)
            ax.set_box_aspect((1, 1, 1), zoom=1.75)
            ax.set_axis_off()
            ax.set(xlim=(-14, 14), ylim=(-14, 14), zlim=(-14, 14))
            for k, direction in enumerate(np.eye(3), 1):
                ax.plot(*np.outer(direction, [-10, 10]), color="#B2BBC1", lw=.6, zorder=0)
                if i == 0:
                    ax.text(*(12.4 * direction), f"PC{k}", fontsize=7, ha="center", va="center",
                            color="#43505B", zorder=4)
            ax.scatter(*(scale * scores.T), s=1.6, color=BLUE, alpha=.34, edgecolors="none",
                       depthshade=False, zorder=1)
            ax.scatter(*(scale * centers.T), s=5, facecolors="none", edgecolors=INK,
                       linewidths=.5, depthshade=False, zorder=2)
            if i == 0:
                ax.set_title(titles[j], fontsize=9, weight="bold", pad=9)
            if j == 0:
                ax.text2D(-.14, .5, f"L1 context {lower}", rotation=90, va="center",
                          ha="center", transform=ax.transAxes, weight="bold", fontsize=9)
            ax.text2D(.5, -.045, f"Untrained baseline {initial:.1f}%  →  {share:.1f}%", ha="center",
                      transform=ax.transAxes, fontsize=7.5)
    label = "L1 embeddings" if first_level else "Final embeddings"
    fig.text(.045, .032, label, weight="bold", va="center")
    handles = [
        Line2D([], [], ls="none", marker="o", ms=3, color=BLUE, label="1,200 windows"),
        Line2D([], [], ls="none", marker="o", ms=3.2, mfc="none", mec=INK, mew=.7,
               label="24 trajectory means"),
    ]
    fig.legend(handles=handles, ncols=2, frameon=False, loc="center",
               bbox_to_anchor=(.46, .032), handletextpad=.3, handlelength=1)
    fig.text(.965, .032, f"Axis endpoints at ±{endpoint:.3f}", ha="right", va="center")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", choices=(0, 1), type=int, default=0, help="0 for E001, 1 for E004")
    parser.add_argument("--archives", type=Path, help="Root of E001 run archives or the Burst seed1 directory")
    parser.add_argument("--output-dir", type=Path, default=HERE, help="Destination for the figures and summary TSV")
    parser.add_argument("--explore", choices=["final", "l1"], help="Rotate all six panels together")
    args = parser.parse_args()
    records = diagnostics(args.seed)
    prefix = "e004" if args.seed else "e001"
    scores = HERE / f"{prefix}_scores.tsv"
    if args.archives:
        extract(args.archives, records, scores)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    clouds = analyze(records, scores, args.output_dir / f"{prefix}_pca.tsv")
    with mpl.rc_context({"font.family": "DejaVu Sans", "font.size": 8, "text.color": INK,
                         "axes.labelcolor": INK, "pdf.fonttype": 42, "savefig.facecolor": "white"}):
        if args.explore:
            import matplotlib.pyplot as plt

            projection_figure(clouds, args.seed, first_level=args.explore == "l1", figure=plt.figure)
            plt.show()
            return
        for suffix, first in (("pca", False), ("l1", True)):
            name = f"{prefix}_{suffix}"
            fig = projection_figure(clouds, args.seed, first_level=first)
            fig.savefig(args.output_dir / f"{name}.pdf", metadata={"CreationDate": None})
            fig.savefig(args.output_dir / f"{name}.png", dpi=600)


if __name__ == "__main__":
    main()
