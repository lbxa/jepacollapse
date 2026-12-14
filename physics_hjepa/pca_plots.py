"""Render synchronized Active Matter trajectories and variance diagnostics."""

from dataclasses import dataclass

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from mpl_toolkits.mplot3d.art3d import Line3DCollection
import numpy as np


KEYFRAME_MARKERS = ("o", "s", "^")
KEYFRAME_SYMBOLS = ("●", "■", "▲")
NEMATIC_CMAP = "viridis"
ACCENT = "#19283c"


@dataclass(frozen=True)
class PlotRun:
    method: str
    label: str
    color: str
    coordinates: np.ndarray
    pooled_spectrum: np.ndarray
    raw_spectrum: np.ndarray | None
    projected_stds: np.ndarray | None
    trained_floor: float | None


def _physical_path(axis, physical, keyframes, norm):
    order, enstrophy = physical.nematic_order, physical.enstrophy
    axis.plot(order, enstrophy, color="#758495", linewidth=1.3)
    for index, marker in zip(keyframes, KEYFRAME_MARKERS, strict=True):
        axis.scatter(order[index], enstrophy[index], marker=marker, s=49, zorder=3,
                     color=plt.get_cmap(NEMATIC_CMAP)(norm(order[index])), edgecolor=ACCENT)
    axis.set(xlabel="Mean local nematic order", ylabel="Enstrophy", title="Physical state path")
    axis.grid(alpha=0.22)


def _vorticity_image(axis, vorticity, limit):
    image = axis.imshow(vorticity.T, origin="lower", cmap="RdBu_r", vmin=-limit, vmax=limit)
    axis.set(xticks=[], yticks=[])
    return image


def _latent_path(axis, run, physical, keyframes, norm):
    path = run.coordinates
    segments = np.stack((path[:-1], path[1:]), axis=1)
    collection = Line3DCollection(segments, cmap=NEMATIC_CMAP, norm=norm, linewidth=2.5)
    collection.set_array((physical.nematic_order[:-1] + physical.nematic_order[1:]) / 2)
    axis.add_collection3d(collection)
    for index, marker in zip(keyframes, KEYFRAME_MARKERS, strict=True):
        axis.plot(*path[index, :, None], linestyle="none", marker=marker, markersize=6,
                  markerfacecolor=plt.get_cmap(NEMATIC_CMAP)(norm(physical.nematic_order[index])),
                  markeredgecolor=ACCENT)
    center = (path.min(axis=0) + path.max(axis=0)) / 2
    radius = np.ptp(path, axis=0).max() * 0.58 or 1.0
    labels = [f"PC{i + 1} ({value:.1%})" for i, value in enumerate(run.pooled_spectrum[:3])]
    axis.set(xlim=(center[0] - radius, center[0] + radius),
             ylim=(center[1] - radius, center[1] + radius),
             zlim=(center[2] - radius, center[2] + radius),
             xlabel=labels[0], ylabel=labels[1], zlabel=labels[2], title=run.label)
    axis.view_init(elev=23, azim=-53)
    axis.set_box_aspect((1, 1, 1), zoom=0.85)
    for coordinate_axis in (axis.xaxis, axis.yaxis, axis.zaxis):
        coordinate_axis.set_ticks([])
