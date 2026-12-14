"""Render the matched, frozen-encoder PCA movies for the Active Matter notebook."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import h5py
import numpy as np
from omegaconf import OmegaConf
from scipy.stats import entropy
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

from .course_evaluation import DEFAULT_DATA
from .pca_physics import measure_trajectory


ROOT = Path(__file__).resolve().parents[1]
MEDIA = ROOT / "video"
HISTORY = ROOT / ".cache/hjepa_history_window"
TEMPORAL = ROOT / ".cache/hjepa_temporal_blocks"
REPORT = ROOT / "dataset_cache/hjepa_report"
SHARD = "active_matter_L_10.0_zeta_1.0_alpha_-1.0.hdf5"
TEST_FILE = DEFAULT_DATA / "data/test" / SHARD
OBJECT = 0
WINDOW = 32
ENDS = np.arange(31, 64)
STEP = 1965
PRIMARY = ("ordered-2", "spectral-2", "ordered-3", "spectral-3")
LABELS = {
    "regular": ("Regular JEPA", "#795795"),
    "ordered-2": ("Ordered · 2 levels", "#aa5526"),
    "spectral-2": ("Spectral · 2 levels", "#167d76"),
    "ordered-3": ("Ordered · 3 levels", "#8b4c86"),
    "spectral-3": ("Spectral · 3 levels", "#315e9b"),
    "history1": ("1-frame H-JEPA", "#297668"),
    "history8": ("8-frame H-JEPA", "#a75521"),
    "pool8": ("Fixed pooling", "#297668"),
    "flat": ("Flat multi-horizon", "#365f91"),
}


def bundles(*, include_original=False):
    paths = {}
    if include_original:
        for seed, rid in enumerate(("80eebbfd6f6c", "abb6dcd3d1b7")):
            paths["hjepa8", seed] = REPORT / rid
    for family, parent, ids in (
        ("regular", HISTORY, ("2b1edf0a6848", "2fe6df5426f8")),
        ("history1", HISTORY, ("c7dd1476edd6", "c1521500441e")),
        ("history8", HISTORY, ("d7da4f18a002", "75749e4e22f7")),
        ("pool8", REPORT, ("2ff926e8c144", "1cb685f30fd8")),
        ("flat", REPORT, ("149903210ed7", "3138918bfabd")),
    ):
        for seed, rid in enumerate(ids):
            paths[family, seed] = parent / rid
    for row in json.loads((TEMPORAL / "index.json").read_text())["included"]:
        paths[row["arm"], row["seed"]] = TEMPORAL / row["run_id"]
    return paths


def frame_vectors(archive, split):
    """Join the two consecutive banks of independently encoded L1 frames."""
    indices = archive[f"{split}/pca/frame_indices"]
    np.testing.assert_array_equal(indices, np.tile(np.arange(2 * WINDOW), (len(indices), 1)))
    states = np.concatenate([archive[f"{split}/fine_states"], archive[f"{split}/pca/future_fine_states"]], axis=1)
    if states.shape != (len(indices), 2 * WINDOW, 128) or not np.isfinite(states).all():
        raise ValueError(f"Invalid frame embeddings in {split}.")
    np.testing.assert_array_equal(states[:, :WINDOW].mean(1), archive[f"{split}/level_1_mean_features"])
    return states


def regular_path(folder, seed):
    """The 3D baseline requires two consecutive 16-frame clips at each start."""
    import torch
    from .course_evaluation import CourseEncoder
    from .pca_checkpoints import load_checkpoint

    torch.set_num_threads(1)
    checkpoint = ROOT / ".cache/hjepa_spatial_video/weights" / folder.name / "checkpoint.pt"
    with checkpoint.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    cache = ROOT / ".cache/hjepa_pca" / f"{digest}.npz"
    if cache.is_file():
        with np.load(cache, allow_pickle=False) as saved:
            if (saved["shard"].item() == SHARD and saved["trajectory"].item() == OBJECT
                    and saved["mtime"].item() == TEST_FILE.stat().st_mtime_ns
                    and np.array_equal(saved["ends"], ENDS)):
                return saved["vectors"]
    state = load_checkpoint(checkpoint, expected_run_id=folder.name)
    if state["updates"] != STEP or state["config"]["train"]["seed"] != seed:
        raise ValueError("Unexpected baseline checkpoint.")
    encoder = CourseEncoder.from_weights(state["config"], state["models"][0], "cpu")
    if encoder.frames != WINDOW or encoder.unit != 16 or encoder.hierarchical:
        raise ValueError("Expected the matched two-clip regular JEPA.")
    print(f"Encoding regular JEPA seed {seed} on CPU", flush=True)
    with h5py.File(TEST_FILE, "r", rdcc_nbytes=2**20) as shard:
        vectors = encoder.trajectory(shard, OBJECT, ENDS + 1 - WINDOW, batch_size=1)
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_suffix(".tmp.npz")
    np.savez(tmp, vectors=vectors, ends=ENDS, trajectory=OBJECT, shard=SHARD, mtime=TEST_FILE.stat().st_mtime_ns)
    tmp.replace(cache)
    return vectors


def training_bases():
    """Keep all 128 singular values of the exact matrix defining each movie panel."""
    folders = bundles()
    reference = folders["regular", 0] / f"evaluations/step-{STEP:08d}.npz"
    with np.load(reference, allow_pickle=False) as baseline:
        ids = baseline["train/sample_ids"]
        labels = baseline["train/labels"]
    assert len(np.unique(ids)) == 175 and all(sample.endswith("/0") for sample in ids)
    bases = {}
    for (model, seed), folder in folders.items():
        cfg = OmegaConf.load(folder / "config.yaml")
        assert cfg.train.seed == seed and cfg.tracking.evaluation.probe_frames == WINDOW
        if model != "regular":
            fine = cfg.model.levels[0]
            assert (fine.encoder, fine.window, fine.stride, cfg.dataset.target_gap) == ("frame_cnn", 1, 1, 0)
        with np.load(folder / f"evaluations/step-{STEP:08d}.npz", allow_pickle=False) as archive:
            np.testing.assert_array_equal(archive["train/sample_ids"], ids)
            np.testing.assert_array_equal(archive["train/labels"], labels)
            training = archive["train/level_1_mean_features"].astype(np.float64)
            assert training.shape == (175, 128)
            bases[model, seed] = PCA(svd_solver="full").fit(training)
    return bases


def effective_ranks(basis):
    """Entropy ranks weighted by singular value and by explained variance."""
    sigma = basis.singular_values_
    if sigma[0] == 0:
        return 0., 0.
    return np.exp(entropy(sigma)), np.exp(entropy(sigma**2))


def trajectories():
    bases = training_bases()
    key = f"{SHARD}/{OBJECT}/0"
    results = {}
    for (model, seed), folder in bundles().items():
        with np.load(folder / f"evaluations/step-{STEP:08d}.npz", allow_pickle=False) as archive:
            case = archive["test/sample_ids"].tolist().index(key)
            np.testing.assert_array_equal(archive["test/labels"][case], [-1, 1])
            initial = archive["test/level_1_mean_features"][case]
            if model == "regular":
                heldout = regular_path(folder, seed)
                delta = np.linalg.norm(heldout[0] - initial) / np.linalg.norm(initial)
                print(f"Regular JEPA seed {seed} · initial CPU vs archived relative L2 difference {delta:.3%}",
                      flush=True)
            else:
                frames = frame_vectors(archive, "test")[case]
                heldout = np.array([frames[end + 1 - WINDOW:end + 1].mean(0) for end in ENDS])
                np.testing.assert_array_equal(heldout[0], initial)
            assert heldout.shape == (len(ENDS), 128) and np.isfinite(heldout).all()
            basis = bases[model, seed]
            results[model, seed] = (basis.transform(heldout)[:, :3], basis)
    return results


def _spectrum_panel(figure, basis, reference, color, left, bottom):
    """Compare the full training spectra on fixed log scales beside each 3D path."""
    ax = figure.add_axes([left, bottom + .143, .103, .155])
    ranks = np.arange(1, len(basis.singular_values_) + 1)
    if basis is not reference:
        ax.plot(ranks, reference.singular_values_, ls="--", color="#737980", lw=1.2)
    ax.plot(ranks, basis.singular_values_, color=color, lw=1.7)
    ax.set_xscale("log", base=2)
    ax.set(yscale="log", xlim=(.9, 140), ylim=(1e-4, 120))
    ax.set_xticks([1, 8, 32, 128], labels=["1", "8", "32", "128"])
    ax.set_yticks([1e-4, 1e-2, 1, 100], labels=["10⁻⁴", "10⁻²", "1", "10²"])
    ax.minorticks_off()
    ax.tick_params(labelsize=8, length=0, pad=4)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color="#e4e8ec", linewidth=.65)
    ax.set_axisbelow(True)
    ax.set_title("Singular values", fontsize=9.5, pad=6)
    singular, covariance = effective_ranks(basis)
    center = left + .0515
    figure.text(center, bottom + .085, "Effective rank", ha="center", fontsize=9.5)
    figure.text(center, bottom + .056, f"σ  {singular:.3f}    σ²  {covariance:.3f}",
                ha="center", color=color, fontsize=9.5)


def compose(paths, physical, variant):
    """The overview compares seed 0. Each individual movie pairs the two seeds by row."""
    from matplotlib import pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    from matplotlib.patheffects import withStroke
    from mpl_toolkits.mplot3d.art3d import Line3DCollection
    from .pca_plots import NEMATIC_CMAP, PlotRun, _latent_path, _physical_path, _vorticity_image

    figure = plt.figure(figsize=(16, 9), facecolor="white")
    norm = Normalize(0, 1)
    palette = plt.get_cmap(NEMATIC_CMAP)
    keys = (0, len(ENDS) // 2, len(ENDS) - 1)
    overview = variant == "overview"
    title = "Frozen encoders · seed 0" if overview else f"Regular JEPA and {LABELS[variant][0]}"
    figure.suptitle(f"Active Matter   /   {title}", y=.987, fontsize=16)
    stamp = figure.text(.5, .926, "", ha="center", fontsize=11, color="#394957")

    field = figure.add_axes([.052, .575, .202, .303])
    image = _vorticity_image(field, physical.vorticity[0], np.abs(physical.vorticity).max())
    field.set_title("Simulation · vorticity", fontsize=11, pad=6)
    scale = figure.add_axes([.252, .588, .009, .277])
    figure.colorbar(image, cax=scale)
    scale.tick_params(labelsize=9)
    current = None
    if overview:
        panels = [("regular", 0, 1, 0)]
        panels.extend((model, 0, j // 2, 1 + j % 2) for j, model in enumerate(PRIMARY))
    else:
        state = figure.add_axes([.071, .184, .212, .255])
        _physical_path(state, physical, keys, norm)
        state.set_title("Physical state", fontsize=11)
        state.set_xlabel("Mean local nematic order", fontsize=10)
        state.set_ylabel("Enstrophy", fontsize=10)
        state.tick_params(labelsize=9)
        current, = state.plot([], [], marker="o", ls="none", mec="white", ms=9, zorder=8)
        panels = [(model, seed, seed, col) for seed in (0, 1)
                  for col, model in enumerate(("regular", variant), start=1)]

    tracks = []
    for model, seed, row, col in panels:
        coords, basis = paths[model, seed]
        fraction = basis.explained_variance_ratio_
        label, color = LABELS[model]
        if not overview:
            label = f"{label}   /   seed {seed}"
        left, bottom = .008 + col * .33, .506 - row * .418
        figure.text(left + .16, bottom + .388, label, ha="center", color=color, fontsize=12)
        ax = figure.add_axes([left, bottom + .005, .187, .354], projection="3d")
        _spectrum_panel(figure, basis, paths["regular", seed][1], color, left + .207, bottom)
        run = PlotRun(model, label, color, coords, fraction, None, None, None)
        _latent_path(ax, run, physical, keys, norm)
        # Keep equal component scales in the overview. The paired views reveal
        # details in the two low-variance directions with fixed, separate limits.
        if not overview:
            for values, limits in zip(coords.T, (ax.set_xlim, ax.set_ylim, ax.set_zlim), strict=True):
                margin = .11 * np.ptp(values) or 1.
                limits(values.min() - margin, values.max() + margin)
        ax.set_title("")
        ax.set_box_aspect((1, 1, 1), zoom=.98)
        ax.set_xlabel(f"PC1 ({fraction[0]:.3%})", fontsize=9, labelpad=-6)
        ax.set_ylabel(f"PC2 ({fraction[1]:.3%})", fontsize=9, labelpad=-6)
        ax.set_zlabel("")
        ax.text2D(.966, .52, f"PC3 ({fraction[2]:.3%})", rotation=90, transform=ax.transAxes,
                  ha="center", va="center", fontsize=9)
        ax.collections[0].set_alpha(.54)
        ax.collections[0].set_path_effects([withStroke(linewidth=3.4, foreground="#73828d", alpha=.52)])
        trail = Line3DCollection([coords[[0, 0]]], linewidth=3.0)
        trail.set_path_effects([withStroke(linewidth=4.0, foreground="#354850", alpha=.75)])
        ax.add_collection3d(trail)
        marker, = ax.plot([], [], [], marker="o", ms=10, mec="#19283c", mew=1.2, ls="none", zorder=10)
        marker.set_path_effects([withStroke(linewidth=3.7, foreground="white")])
        tracks.append((coords, trail, marker))
    scale = figure.add_axes([.35, .043, .30, .012])
    figure.colorbar(ScalarMappable(norm=norm, cmap=palette), cax=scale, orientation="horizontal")
    scale.tick_params(labelsize=9)
    figure.text(.025, .050, "Training spectrum   /   175 trajectories", fontsize=9.5)
    figure.text(.025, .021, "Dashed line   /   regular JEPA, same seed", fontsize=9.5, color="#394957")
    figure.text(.5, .070, "Mean local nematic order", ha="center", fontsize=10)
    figure.text(.68, .050, "●  Frame 31       ■  Frame 47       ▲  Frame 63", fontsize=9.5)
    note = "Equal PC scales within each panel" if overview else "Each PC is magnified to its own range"
    figure.text(.68, .021, note, fontsize=9.5, color="#394957")

    def update(i):
        stamp.set_text(f"α = −1   ·   ζ = 1   /   1,965 updates   /   frames {ENDS[i]-31}–{ENDS[i]}"
                       f"   /   t = {physical.time[i]:.2f}")
        image.set_data(physical.vorticity[i].T)
        color = palette(norm(physical.nematic_order[i]))
        if current is not None:
            current.set_data(physical.nematic_order[i:i+1], physical.enstrophy[i:i+1])
            current.set_color(color)
        ends = np.arange(max(0, i-6), i+1)
        starts = np.maximum(0, ends-1)
        colors = palette(norm(physical.nematic_order[ends]))
        colors[:, 3] = np.linspace(.18, 1., len(ends))
        for coords, trail, marker in tracks:
            marker.set_data_3d(*coords[i, :, None])
            marker.set_color(color)
            trail.set_segments(np.stack((coords[starts], coords[ends]), axis=1))
            trail.set_color(colors)

    return figure, update


def render(paths, physical, variant):
    from matplotlib import pyplot as plt
    from matplotlib.animation import FFMpegWriter

    figure, update = compose(paths, physical, variant)
    destination = MEDIA / f"hjepa-pca-{variant}-4k.mp4"
    MEDIA.mkdir(exist_ok=True)
    try:
        with TemporaryDirectory(dir=MEDIA) as temp:
            path = Path(temp) / destination.name
            writer = FFMpegWriter(fps=4, codec="libx264", extra_args=[
                "-filter_threads", "1", "-vf", "fps=24", "-threads", "2", "-preset", "veryfast",
                "-x264-params", "rc-lookahead=4:ref=2:bframes=0", "-crf", "16",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            ])
            with writer.saving(figure, str(path), dpi=240):
                for i in range(len(ENDS)):
                    update(i)
                    writer.grab_frame()
            if variant == "overview":
                preview = Path(temp) / "hjepa-pca-preview.mp4"
                subprocess.run([
                    "ffmpeg", "-v", "error", "-nostdin", "-threads", "1", "-i", str(path),
                    "-filter_threads", "1", "-vf", "scale=1280:720:flags=lanczos", "-an",
                    "-c:v", "libx264", "-threads", "2", "-crf", "19", "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart", str(preview),
                ], check=True)
                preview.replace(MEDIA / preview.name)
            path.replace(destination)
    finally:
        plt.close(figure)
    print(destination.name, flush=True)


if __name__ == "__main__":
    variants = ["overview", *[name for name in LABELS if name != "regular"]]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=variants)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        paths = trajectories()
        physical = measure_trajectory(TEST_FILE, OBJECT, ENDS, include_vorticity=True)
        for variant in ([args.only] if args.only else variants):
            render(paths, physical, variant)
