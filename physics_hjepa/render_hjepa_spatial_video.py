"""Render measured vorticity, per-seed errors and signed forecasts on a shared grid."""

import csv
from subprocess import PIPE, Popen, run

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import AsinhNorm
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
import numpy as np

from .hjepa_spatial_video import CACHE, FRAMES, MODELS, MOVIE, ROOT, SHARD, STEP, TRAJECTORY, cohort


GRID = 224
WIDTH, HEIGHT = 3840, 2160
SAMPLES_PER_SECOND = 4
ORDER = ("persistence", *MODELS)
LABELS = {"persistence": "Persistence", **MODELS}
INK, MUTED, RULE = "#172a38", "#485e6b", "#d6dde1"


def collect():
    with np.load(CACHE / "simulation.npz", allow_pickle=False) as a:
        sim = dict(a)
    np.testing.assert_array_equal(sim["frame"], FRAMES)
    assert sim["shard"].item() == SHARD and sim["trajectory"].item() == TRAJECTORY
    assert sim["truth"].shape == sim["persistence"].shape == (len(FRAMES), GRID, GRID)
    np.testing.assert_allclose(np.diff(sim["time"]), .25)
    np.testing.assert_array_equal(sim["persistence"][1:], sim["truth"][:-1])
    truth = sim["truth"]
    fields = {"persistence": sim["persistence"]}
    errors = {"persistence": np.abs(sim["persistence"] - truth)}
    mse = {"persistence": np.square(errors["persistence"]).mean(axis=(1, 2), dtype=np.float64)}
    rows, sources = [], []

    def add_rows(key, seed, rid, absolute, squared):
        rows.extend((int(f), float(t), LABELS[key], seed, rid, float(a), float(s))
                    for f, t, a, s in zip(FRAMES, sim["time"], absolute.mean(axis=(1, 2), dtype=np.float64),
                                          squared, strict=True))

    add_rows("persistence", "", "", errors["persistence"], mse["persistence"])
    for key, seed, rid in cohort():
        with np.load(CACHE / f"{rid}-fields.npz", allow_pickle=False) as a:
            assert (a["model"].item(), int(a["seed"]), a["run_id"].item(), int(a["updates"])) == (key, seed, rid, STEP)
            assert a["readout_fit"].item() == "float64" and (a["shard"].item(), a["trajectory"].item()) == (SHARD, TRAJECTORY)
            np.testing.assert_array_equal(a["frame"], FRAMES)
            np.testing.assert_array_equal(a["train_ids"], sim["train_ids"])
            estimate = a["forecast"]
            sources.append((LABELS[key], seed, rid, f"noga-nyu/JEPA-anti-collapse/active-matter-{rid}:v4",
                            a["checkpoint_sha256"].item(), STEP, float(a["ridge"]),
                            16 if key == "regular" else 3, 16 if key == "regular" else 1,
                            SHARD, TRAJECTORY, int(FRAMES[0]), int(FRAMES[-1]),
                            a["readout_fit"].item(), float(a["sensitivity"]), bool(a["single_precision_warning"]),
                            *(float(a[k]) if k in a else "" for k in ("archive_frame32_relative_rms",
                              "archive_frame32_relative_mse_change", "archive_frame32_max_abs", "archive_frame32_fp64_rms"))))
        assert estimate.shape == truth.shape and np.isfinite(estimate).all()
        residual = estimate - truth
        absolute = np.abs(residual)
        squared = np.square(residual).mean(axis=(1, 2), dtype=np.float64)
        add_rows(key, seed, rid, absolute, squared)
        if seed == 0:
            fields[key], errors[key], mse[key] = estimate * .5, absolute * .5, squared * .5
        else:
            fields[key] += estimate * .5
            errors[key] += absolute * .5
            mse[key] += squared * .5
            # Opposite-signed seed errors must never cancel in the displayed error maps.
            rounding = 4*np.finfo(np.float32).eps*(1 + np.abs(fields[key]) + np.abs(truth))
            assert np.all(errors[key] + rounding >= np.abs(fields[key] - truth))
    assert len(rows) == (len(MODELS)*2 + 1)*len(FRAMES) and len(sources) == len(MODELS)*2
    result = ROOT / "video/results"
    result.mkdir(parents=True, exist_ok=True)
    for name, header, values in (
        ("hjepa_spatial_clip_errors", ("frame", "simulation_time", "model", "seed", "run_id", "mae", "mse"), rows),
        ("hjepa_spatial_video_sources", ("model", "seed", "run_id", "wandb_artifact", "checkpoint_sha256", "updates",
                                         "ridge_alpha", "observed_frames_used_by_forecast_head", "native_target_clip_frames",
                                         "test_shard", "trajectory", "first_target_frame", "last_target_frame",
                                         "ridge_fit_dtype", "higher_precision_relative_rms_change", "fp32_solver_warning",
                                         "flat_fp32_archive_frame32_relative_rms", "flat_fp32_archive_frame32_relative_mse_change",
                                         "flat_fp32_archive_frame32_max_abs", "flat_fp64_archive_frame32_relative_rms"), sources),
    ):
        with (result / f"{name}.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(header)
            writer.writerows(values)
    return sim, fields, errors, mse


def upper_bound(value):
    if value <= 0 or not np.isfinite(value):
        raise ValueError(f"Invalid color limit {value}")
    magnitude = 10. ** np.floor(np.log10(value) - 1)
    return float(np.ceil(value / magnitude) * magnitude)


def compose(sim, fields, errors, mse, *, error_view):
    figure = Figure(figsize=(16, 9), dpi=WIDTH/16, facecolor="white")
    canvas = FigureCanvasAgg(figure)
    truth = sim["truth"]
    times = sim["time"]
    length = float(sim["length"])
    extent = (0, length, 0, length)
    limit = max(float(np.abs(truth).max()), *(float(np.abs(v).max()) for v in fields.values()))
    signed_max = upper_bound(limit)
    signed_norm = AsinhNorm(linear_width=.2, vmin=-signed_max, vmax=signed_max)
    signed_ticks = [-signed_max, -.5, 0, .5, signed_max] if signed_max > 1 else [-signed_max, 0, signed_max]
    signed_labels = [f"{v:+g}" if v else "0" for v in signed_ticks]
    error_max = upper_bound(max(float(v.max()) for v in errors.values()))
    error_norm = AsinhNorm(linear_width=.015, vmin=0., vmax=error_max)
    show = errors if error_view else fields

    def text(x, y, label, **style):
        return figure.text(x, y, label, **{"color": INK, "fontsize": 10, **style})

    def heatmap(rect, row, is_error):
        ax = figure.add_axes(rect)
        im = ax.imshow(row.T, origin="lower", extent=extent, interpolation="nearest",
                       cmap="magma" if is_error else "RdBu_r", norm=error_norm if is_error else signed_norm)
        ax.set(xticks=[], yticks=[])
        for spine in ax.spines.values():
            spine.set(color=RULE, linewidth=.45)
        return ax, im

    title = "Pointwise vorticity error" if error_view else "Predicted vorticity"
    text(.041, .932, title, fontsize=24, weight="bold")
    text(.042, .884, f"Active Matter   /   Held-out trajectory {TRAJECTORY}   /   α = {float(sim['alpha']):g}     "
         f"ζ = {float(sim['zeta']):g}   /   1,965 updates", fontsize=11, color=MUTED)
    counter = text(.961, .936, "", fontsize=15, weight="bold", ha="right")
    text(.961, .885, "One simulator frame ahead", fontsize=11, color=MUTED, ha="right")
    figure.add_artist(Line2D([.042, .962], [.861, .861], transform=figure.transFigure, color=RULE, lw=1))
    text(.046, .805, "Measured simulation", fontsize=15, weight="bold")
    truth_ax, measured = heatmap([.047, .418, .200, .200*16/9], truth[0], False)
    truth_ax.set(xticks=[0, length/2, length], yticks=[0, length/2, length])
    truth_ax.tick_params(labelsize=8, length=2, pad=2, colors=MUTED)
    truth_ax.set_xlabel("x", fontsize=8, color=MUTED, labelpad=0)
    truth_ax.set_ylabel("y", fontsize=8, color=MUTED, labelpad=0)
    cb = figure.colorbar(measured, cax=figure.add_axes([.058, .340, .178, .013]), orientation="horizontal")
    cb.set_ticks(signed_ticks, labels=signed_labels)
    cb.ax.tick_params(labelsize=8, length=2, pad=2)
    cb.outline.set_visible(False)
    text(.147, .297, "Signed vorticity  ω", fontsize=9, color=MUTED, ha="center")

    ens = .5 * np.square(truth).mean(axis=(1, 2), dtype=np.float64)
    timeline = figure.add_axes([.053, .107, .184, .108])
    timeline.plot(times, ens, color="#afbdc4", lw=1.6)
    progress, = timeline.plot([], [], color="#196369", lw=1.8)
    marker, = timeline.plot([], [], "o", color="#196369", ms=4)
    timeline.spines[["right", "top"]].set_visible(False)
    for s in ("left", "bottom"):
        timeline.spines[s].set_color(RULE)
    timeline.tick_params(labelsize=7.5, colors=MUTED, length=2)
    timeline.set(xlim=(times[0], times[-1]), ylim=(0, ens.max()*1.08),
                 xticks=np.linspace(times[0], times[-1], 4))
    timeline.set_xlabel("Simulation time", fontsize=8, color=MUTED, labelpad=1)
    timeline.set_title("Enstrophy on this grid", fontsize=10, color=INK, loc="left", pad=4)

    images, readouts = {}, {}
    for j, key in enumerate(ORDER):
        col, row = j % 4, j // 4
        left, bottom = .302 + col*.174, (.530, .161)[row]
        side = .139
        ax, images[key] = heatmap([left, bottom, side, side*16/9], show[key][0], error_view)
        ax.set_title(LABELS[key], loc="left", fontsize=10.6, color=INK, pad=4, weight="bold")
        readouts[key] = text(left, bottom-.026, "", fontsize=8.5, color=MUTED)
    text(.302, .820, "Prior models and persistence", fontsize=10.5, color="#17686c", weight="bold")
    text(.302, .451, "Temporal-block experiments", fontsize=10.5, color="#17686c", weight="bold")
    bar = figure.colorbar(images["persistence"], cax=figure.add_axes([.304, .072, .328, .016]), orientation="horizontal")
    if error_view:
        ticks = [v for v in (0, .01, .03, .1, .3, 1, 3, 10, 30, 100, 300, 1000) if v < error_max]
        if len(ticks) > 1 and error_norm(error_max) - error_norm(ticks[-1]) < .08:
            ticks.pop()
        ticks.append(error_max)
        bar.set_ticks(ticks, labels=[f"{v:g}" for v in ticks])
        note = "Absolute error at each grid point, averaged over seeds 0 and 1."
    else:
        bar.set_ticks(signed_ticks, labels=signed_labels)
        note = "Predicted signed vorticity, averaged over seeds 0 and 1."
    bar.ax.tick_params(labelsize=8, length=2, pad=2)
    bar.outline.set_visible(False)
    text(.653, .081, note, fontsize=8.5)
    text(.653, .052, "MSE averages squared errors over grid points and seeds.", fontsize=8.5, color=MUTED)
    text(.042, .020, "224 × 224 field readout   ·   rolling forecasts from observed frames", fontsize=8, color=MUTED)

    def update(i):
        measured.set_data(truth[i].T)
        counter.set_text(f"Frame {int(FRAMES[i])}   ·   t = {times[i]:.2f}")
        progress.set_data(times[:i+1], ens[:i+1])
        marker.set_data([times[i]], [ens[i]])
        for key in ORDER:
            images[key].set_data(show[key][i].T)
            readouts[key].set_text(f"MSE  {mse[key][i]:.3g}")
        canvas.draw()
    return figure, canvas, update


def encode(path, figure, canvas, update, *, poster=None):
    tmp = path.with_suffix(".tmp.mp4")
    command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-filter_threads", "1",
               "-f", "rawvideo", "-pixel_format", "rgba", "-video_size", f"{WIDTH}x{HEIGHT}",
               "-framerate", str(SAMPLES_PER_SECOND), "-i", "pipe:0", "-an",
               "-vf", "scale=out_color_matrix=bt709,fps=24", "-c:v", "libx264", "-preset", "veryfast",
               "-crf", "16", "-threads", "2", "-x264-params", "rc-lookahead=4:ref=2:bframes=0",
               "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc",
               "bt709", "-movflags", "+faststart", str(tmp)]
    try:
        with Popen(command, stdin=PIPE) as encoder:
            with encoder.stdin as pipe:
                for i in range(len(FRAMES)):
                    update(i)
                    pipe.write(canvas.buffer_rgba().cast("B"))
            if encoder.wait() != 0:
                raise RuntimeError(f"FFmpeg failed to encode {path.name}")
        tmp.replace(path)
        if poster is not None:
            update(int(np.flatnonzero(FRAMES == 64)[0]))
            figure.savefig(poster, dpi=120, pil_kwargs={"quality": 93})
    finally:
        tmp.unlink(missing_ok=True)
        figure.clear()


def render():
    data = collect()
    MOVIE.parent.mkdir(parents=True, exist_ok=True)
    for error_view, path in ((True, MOVIE), (False, MOVIE.with_name("hjepa-spatial-forecasts-4k.mp4"))):
        figure, canvas, update = compose(*data, error_view=error_view)
        encode(path, figure, canvas, update, poster=MOVIE.with_name("hjepa-spatial-error-preview.jpg") if error_view else None)
        print(f"Rendered {path}", flush=True)
    # Embed a small copy in the notebook. The full-resolution originals remain separate, playable files.
    preview = MOVIE.with_name("hjepa-spatial-error-preview.mp4")
    temporary = preview.with_suffix(".tmp.mp4")
    try:
        run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-threads", "1", "-i", str(MOVIE),
             "-filter_threads", "1", "-vf", "scale=1280:720:flags=lanczos", "-an", "-c:v", "libx264",
             "-threads", "2", "-crf", "20", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
             str(temporary)], check=True)
        temporary.replace(preview)
    finally:
        temporary.unlink(missing_ok=True)
