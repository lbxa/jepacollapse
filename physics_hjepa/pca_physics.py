"""Measure the physical state of a two-dimensional Active Matter trajectory."""

from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np


@dataclass(frozen=True)
class PhysicalTrajectory:
    nematic_order: np.ndarray
    enstrophy: np.ndarray
    time: np.ndarray
    vorticity: np.ndarray | None


def measure_trajectory(
    shard: Path, trajectory: int, frame_indices: np.ndarray, *, include_vorticity: bool = False,
) -> PhysicalTrajectory:
    """Return measurements in frame order, with optional vorticity maps in (x, y) order.

    The nematic scalar is the spatial mean eigenvalue gap of D / concentration,
    equivalent to 2 * mean(largest eigenvalue) - 1 for the trace-one tensor.
    Enstrophy is one half of the spatial mean of squared signed vorticity.
    """
    frames = np.asarray(frame_indices)
    if frames.ndim != 1 or len(frames) == 0 or not np.issubdtype(frames.dtype, np.integer):
        raise ValueError("Frame indices must be a nonempty one-dimensional integer array.")

    with h5py.File(shard, "r") as source:
        concentration = source["t0_fields/concentration"]
        orientation = source["t2_fields/D"]
        velocity = source["t1_fields/velocity"]
        trajectories, steps, nx, ny = concentration.shape
        if orientation.shape != (*concentration.shape, 2, 2) or velocity.shape != (*concentration.shape, 2):
            raise ValueError(f"Active Matter field shapes do not agree in {shard}.")
        if not 0 <= trajectory < trajectories or np.any((frames < 0) | (frames >= steps)):
            raise ValueError(f"Trajectory or frame index out of range in {shard}.")

        length = float(source["scalars/L"][()])
        if not np.isfinite(length) or length <= 0:
            raise ValueError(f"Expected a positive periodic domain length in {shard}.")
        # The simulator uses N distinct points on [0, L) even though the Well
        # coordinate labels include L. Use the simulator spacing from L and N.
        kx = 2j * np.pi * np.fft.fftfreq(nx, d=length / nx)
        ky = 2j * np.pi * np.fft.rfftfreq(ny, d=length / ny)
        if nx % 2 == 0:
            kx[nx // 2] = 0
        if ny % 2 == 0:
            ky[-1] = 0

        # The repo's downsampled shards preserve frames and omit their metadata.
        if "dimensions/time" in source:
            times = np.asarray(source["dimensions/time"][()], dtype=np.float64)
        else:
            times = 0.25 * np.arange(steps)
        if times.shape != (steps,) or not np.isfinite(times).all():
            raise ValueError(f"Invalid Active Matter timestamps in {shard}.")

        order = np.empty(len(frames), dtype=np.float64)
        enstrophy = np.empty_like(order)
        vorticity = np.empty((len(frames), nx, ny), dtype=np.float32) if include_vorticity else None
        for index, frame in enumerate(frames):
            c = concentration[trajectory, frame]
            d = orientation[trajectory, frame]
            if np.any(c <= 0) or not np.isfinite(c).all():
                raise ValueError(f"Invalid concentration in {shard}, trajectory {trajectory}, frame {frame}.")
            gap = np.hypot(d[..., 0, 0] - d[..., 1, 1], d[..., 0, 1] + d[..., 1, 0])
            order[index] = np.mean(gap / c, dtype=np.float64)

            coefficients = np.fft.rfft2(velocity[trajectory, frame], axes=(0, 1))
            curl = kx[:, None] * coefficients[..., 1] - ky[None, :] * coefficients[..., 0]
            omega = np.fft.irfft2(curl, s=(nx, ny), axes=(0, 1))
            enstrophy[index] = 0.5 * np.mean(np.square(omega))
            if vorticity is not None:
                vorticity[index] = omega

        if not np.isfinite(order).all() or not np.isfinite(enstrophy).all():
            raise ValueError(f"Nonfinite physical measurements in {shard}, trajectory {trajectory}.")
        return PhysicalTrajectory(order, enstrophy, times[frames], vorticity)
