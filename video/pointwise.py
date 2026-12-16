"""Render an Active Matter comparison from signed errors, with optional Fourier interpolation.

Run from the repository root with the pca dependency group. Video export also uses FFmpeg.

    uv run --group pca video/pointwise.py errors-256.h5 frame.pdf --frame 32 --width 7680
    uv run --group pca video/pointwise.py errors-256.h5 clip.mp4 --width 3840
"""

import argparse
from pathlib import Path
from subprocess import PIPE, Popen
from tempfile import TemporaryDirectory

import h5py
import numpy as np


def interpolate_periodic(values, side):
    """Evaluate the periodic interpolant at new pixel centers, retaining the physical extent."""
    n = values.shape[-1]
    if values.shape[-2] != n or side < n:
        raise ValueError("Expected a square field and an output at least as large as the field")
    if side == n:
        return values
    # Sample j is at (j + 1/2) / side. The first source point is at 1 / (2n).
    k = np.arange(n // 2 + 1)
    phase = np.exp(1j * np.pi * k * (1 / side - 1 / n)) * (side / n)
    if n % 2 == 0:
        # The original Nyquist mode splits into two conjugate modes on a finer grid.
        phase[-1] /= 2
    result = values
    for axis in (-1, -2):
        coeff = np.fft.rfft(result, axis=axis)
        coeff *= phase if axis == -1 else phase[:, None]
        result = np.fft.irfft(coeff, n=side, axis=axis)
    return result


def read_fields(path, radius):
    """Measure all fractions before display interpolation, clipping or time selection."""
    with h5py.File(path) as h:
        meta = dict(h.attrs)
        if meta["axes"] != "time, x, y" or meta["length"] <= 0:
            raise ValueError("Expected periodic fields with axes (time, x, y)")
        frames, time, points = h["frame"][:], h["time"][:], h["defects"][:]
        truth = h["truth"][:]
        model = h["residual/hjepa8"][:]
        persistence = h["residual/persistence"][:]
        distance = h["distance_to_defect"][:]
    if (truth.ndim != 3 or truth.shape[1] != truth.shape[2] or
            any(x.shape != truth.shape for x in (model, persistence, distance)) or
            frames.shape != time.shape or time.shape != (len(truth),) or len(time) < 2):
        raise ValueError("Misaligned fields, frames or timestamps")
    if (not np.all(np.diff(frames) == 1) or time[1] <= time[0] or
            not np.allclose(np.diff(time), time[1] - time[0])):
        raise ValueError("Expected consecutive, equally spaced simulator frames")
    if not all(np.isfinite(x).all() for x in (truth, model, persistence)) or not (distance >= 0).all():
        raise ValueError("Invalid fields or defect distances")
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("Expected a positive finite defect radius")
    wins = abs(model) < abs(persistence)
    near = distance < radius

    def fraction(region):
        count = region.sum(axis=(1, 2))
        return np.divide((wins & region).sum(axis=(1, 2)), count, where=count > 0,
                         out=np.full(len(count), np.nan))

    shares = (fraction(near), fraction(~near), wins.mean(axis=(1, 2)))
    return meta, frames, time, points, (truth, model, persistence), shares


def display_fields(fields, i, side):
    # Preserve sign through interpolation. Taking absolute values first blurs zero crossings.
    truth, model, persistence = (interpolate_periodic(x[i], side) for x in fields)
    return truth, np.maximum(abs(model), .01), abs(persistence) - abs(model)


INK, GRAY, RULE = "#122635", "#445e70", "#c5d5db"
TEAL, PURPLE = "#006861", "#704589"


def composition(data, radius, native):
    """Share the same axes, annotations and color limits across print and video."""
    from matplotlib import patheffects
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.colors import AsinhNorm, LogNorm, Normalize
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator, PercentFormatter

    meta, frames, times, points, fields, shares = data
    length = float(meta["length"])
    n = fields[0].shape[-1]
    fig = Figure(figsize=(16, 9), dpi=120, facecolor="white")
    FigureCanvasAgg(fig)

    def box(x, y, width, height):
        return fig.add_axes([x/1920, 1-(y+height)/1080, width/1920, height/1080])

    def text(x, y, value, size=20, color=INK, bold=False, align="left"):
        return fig.text(x/1920, 1-y/1080, value, fontsize=size*.6, color=color, ha=align,
                        va="center", weight="bold" if bold else "normal")

    def line(start, end, y, color=RULE, style="-", width=.8):
        fig.add_artist(Line2D([start/1920, end/1920], [1-y/1080]*2, transform=fig.transFigure,
                              lw=width, color=color, ls=style))

    text(72, 51, "Where does H-JEPA improve on persistence?", 42, bold=True)
    grid = f"{n} × {n} samples" + ("   ·   Native cells" if native else "   ·   Fourier interpolation for display")
    text(74, 99, f"Active Matter   ·   α = {meta['alpha']:g}, ζ = {meta['zeta']:g}   ·   "
         f"{meta['split'].capitalize()} trajectory {meta['trajectory']}   ·   Seed {meta['seed']}   ·   {grid}",
         20, GRAY)
    stamp = text(1846, 52, "", 29, bold=True, align="right")
    context = text(1846, 99, "", 20, GRAY, align="right")
    line(74, 1846, 131)

    bound = max(.1, float(np.ceil(abs(fields[0]).max()*10)/10))
    limit = max(5., float(np.ceil(max(abs(x).max() for x in fields[1:]))))
    specs = [
        ("Simulator vorticity", "RdBu_r", Normalize(-bound, bound), [-bound, 0, bound]),
        ("H-JEPA absolute error", "inferno", LogNorm(.01, limit, clip=True), [.01, .1, 1, limit]),
        ("Reduction in absolute error", "BrBG", AsinhNorm(.1, vmin=-limit, vmax=limit),
         [-limit, -1, -.1, 0, .1, 1, limit]),
    ]
    images, markers = [], []
    for j, (title, palette, scale, ticks) in enumerate(specs):
        x = 76 + 628*j
        text(x, 167, "abc"[j], 23, TEAL, bold=True)
        text(x+33, 167, title + " (s⁻¹)", 24, bold=True)
        ax = box(x, 193, 512, 512)
        image = ax.imshow(np.ones((2, 2)), extent=(0, length, 0, length), origin="lower",
                          interpolation="nearest" if native else "hanning", interpolation_stage="rgba",
                          cmap=palette, norm=scale)
        images.append(image)
        positions = [0, length/2, length]
        ax.set(xticks=positions, yticks=positions if j == 0 else [])
        ax.tick_params(labelsize=10, colors=GRAY, length=3, width=.6, pad=3)
        if j == 0:
            ax.set_ylabel("y", color=GRAY, fontsize=11, labelpad=2)
            ax.set_xlabel("x", color=GRAY, fontsize=10.5, labelpad=0)
        for border in ax.spines.values():
            border.set(color=INK, lw=.55)
        for marker, sign in (("o", 1), ("^", -1)):
            dots, = ax.plot([], [], ls="none", marker=marker, mfc="none", mec=INK, ms=5.8, mew=1.)
            dots.set_path_effects([patheffects.Stroke(linewidth=2.4, foreground="white"), patheffects.Normal()])
            markers.append((dots, sign))
        cb = fig.colorbar(image, cax=box(x+15, 759, 482, 15), orientation="horizontal",
                          extend="min" if j == 1 else "neither", extendfrac=.03)
        cb.set_ticks(ticks, labels=[f"{v:g}".replace("-", "−") for v in ticks])
        cb.ax.minorticks_off()
        cb.outline.set_visible(False)
        cb.ax.tick_params(labelsize=10, colors=GRAY, length=3, width=.6, pad=3)

    text(77, 824, "○   +½ defect        △   −½ defect", 19)
    text(704, 824, "Log scale with a floor of 0.01 s⁻¹", 19, GRAY)
    text(1332, 824, "Persistence closer", 19, "#854a08", bold=True)
    text(1844, 824, "H-JEPA closer", 19, TEAL, True, "right")
    line(74, 1846, 853)
    text(76, 890, "Share of grid points where H-JEPA has lower absolute error", 23, bold=True)
    graph = box(139, 925, 1036, 92)
    graph.set(xlim=(times[0], times[-1]), ylim=(0, max(.5, np.ceil(np.nanmax(shares)*10)/10)))
    graph.set_xlabel("Simulation time (s)", color=GRAY, fontsize=10.5)
    graph.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    graph.yaxis.set_major_locator(MaxNLocator(5))
    graph.xaxis.set_major_locator(MaxNLocator(6))
    graph.tick_params(colors=GRAY, labelsize=10, length=3)
    graph.spines[["top", "right"]].set_visible(False)
    graph.spines[["bottom", "left"]].set_color(RULE)
    graph.grid(axis="y", lw=.6, color=RULE)
    cursor = graph.axvline(times[0], lw=1.1, color=INK, alpha=.65, clip_on=False)
    text(1272, 890, "Current frame", 23, bold=True)
    numbers, dots = [], []
    groups = [(f"Distance to defect < {radius:g}", TEAL, "-"),
              (f"Distance to defect ≥ {radius:g}", PURPLE, "--"), ("Entire grid", INK, None)]
    for j, (name, color, style) in enumerate(groups):
        y = 936 + 42*j
        if style:
            graph.plot(times, shares[j], color=color, ls=style, lw=1.7)
            dot, = graph.plot([], [], "o", color=color, ms=6, mec="white", clip_on=False, zorder=4)
            dots.append(dot)
            line(1275, 1326, y, color, style, 2.)
        text(1346, y, name, 21, color)
        numbers.append(text(1846, y, "", 23, color, True, "right"))

    def update(i, width):
        frame = int(frames[i])
        stamp.set_text(f"Frame {frame:02d}     ·     t = {times[i]:.2f} s")
        context.set_text(f"Inputs {frame-int(meta['context'])}–{frame-1}    ·    Lead time {times[1]-times[0]:g} s")
        # Sample thin error contours twice per display pixel up to a 2048² panel.
        side = n if native else max(n, min(2048, round(2*512*width/1920)))
        for image, field in zip(images, display_fields(fields, i, side), strict=True):
            image.set_data(field.T)
        subset = points[points[:, 0] == frame]
        for marker, sign in markers:
            xy = subset[sign * subset[:, 3] > 0]
            marker.set_data(xy[:, 1], xy[:, 2])
        cursor.set_xdata([times[i], times[i]])
        for j, number in enumerate(numbers):
            value = shares[j][i]
            number.set_text(f"{value:.1%}" if np.isfinite(value) else "—")
            if j < len(dots):
                dots[j].set_data([times[i]], [value])

    return fig, update


def movie(fig, update, times, width, path):
    """Hold each observation for its recorded interval without synthesizing times."""
    height = width * 9 // 16
    rate = 1 / (times[1] - times[0])
    if rate > 24:
        raise ValueError("The 24 fps output would skip simulator observations")
    with TemporaryDirectory(dir=path.parent) as folder:
        tmp = Path(folder) / "clip.mp4"
        command = [
            "ffmpeg", "-nostdin", "-loglevel", "error", "-filter_threads", "1",
            "-f", "rawvideo", "-pixel_format", "rgba", "-video_size", f"{width}x{height}",
            "-framerate", str(rate), "-i", "pipe:0", "-an", "-vf", "scale=out_color_matrix=bt709,fps=24",
            "-c:v", "libx264", "-crf", "13", "-threads", "4", "-preset", "veryfast", "-pix_fmt", "yuv420p",
            "-x264-params", "rc-lookahead=4:ref=2:bframes=0", "-colorspace", "bt709", "-color_primaries",
            "bt709", "-color_trc", "bt709", "-movflags", "+faststart", str(tmp),
        ]
        with Popen(command, stdin=PIPE) as proc:
            with proc.stdin as pipe:
                for i in range(len(times)):
                    update(i, width)
                    fig.canvas.draw()
                    pipe.write(fig.canvas.buffer_rgba().cast("B"))
            if proc.wait():
                raise RuntimeError("FFmpeg failed to encode the video")
        tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Signed pointwise errors in HDF5 format")
    parser.add_argument("output", type=Path, help="Output .png, .pdf or .mp4 file")
    parser.add_argument("--frame", type=int, help="Simulator frame for a still (default 32 if available)")
    parser.add_argument("--width", type=int, choices=(1920, 3840, 7680), default=3840)
    parser.add_argument("--radius", type=float, default=.25, help="Distance to nearest defect in domain units")
    parser.add_argument("--native", action="store_true", help="Show individual grid cells without interpolation")
    args = parser.parse_args()
    suffix = args.output.suffix.lower()
    if suffix not in (".png", ".pdf", ".mp4"):
        parser.error("Choose a PNG, PDF or MP4 output")
    if suffix == ".mp4" and args.frame is not None:
        parser.error("--frame selects a still image only")
    data = read_fields(args.archive, args.radius)
    frames, times = data[1:3]
    fig, update = composition(data, args.radius, args.native)
    fig.set_dpi(args.width / 16)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if suffix == ".mp4":
        movie(fig, update, times, args.width, args.output)
    else:
        frame = args.frame if args.frame is not None else (32 if 32 in frames else frames[0])
        if frame not in frames:
            parser.error(f"Frame {frame} is outside {frames[0]}–{frames[-1]}")
        update(int(np.flatnonzero(frames == frame)[0]), args.width)
        from matplotlib import rc_context
        with rc_context({"pdf.fonttype": 42}):
            fig.savefig(args.output, dpi=fig.dpi)


if __name__ == "__main__":
    main()
