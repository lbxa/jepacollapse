from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import h5py
import numpy as np

from video.pointwise import display_fields, interpolate_periodic, read_fields


class PointwiseTests(unittest.TestCase):
    def test_periodic_wave_stays_registered_to_pixel_centers(self):
        def wave(n):
            x = 2 * np.pi * (np.arange(n) + .5) / n
            return np.sin(2*x[:, None] - 3*x[None, :]) + .3*np.cos(x[:, None])

        for size in (9, 10):
            with self.subTest(size=size):
                fine = interpolate_periodic(wave(size), 4*size)
                np.testing.assert_allclose(fine, wave(4*size), atol=1e-12)

    def test_nyquist_mode_and_old_centers_are_preserved(self):
        x = np.arange(8)
        checkerboard = (-1.)**(x[:, None] + x[None, :])
        upscaled = interpolate_periodic(checkerboard, 24)
        np.testing.assert_allclose(upscaled[1::3, 1::3], checkerboard, atol=1e-12)
        self.assertLessEqual(np.abs(upscaled).max(), 1.00000001)

    def test_scores_use_raw_errors_including_values_below_display_floor(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "test.h5"
            with h5py.File(path, "w") as h:
                h.attrs.update(axes="time, x, y", length=10.)
                h["frame"], h["time"] = [31, 32], [7.75, 8.]
                h["defects"] = np.array([[31, 2.5, 2.5, .5]])
                h["truth"] = np.zeros((2, 2, 2))
                h["residual/hjepa8"] = np.array([[[-.002, .004], [.006, -.003]]]*2)
                h["residual/persistence"] = np.full((2, 2, 2), .003)
                h["distance_to_defect"] = np.array([[[0., 5.], [5., 7.]], [[np.inf]*2]*2])
            *_, fields, shares = read_fields(path, .25)
        _, absolute, advantage = display_fields(fields, 0, 2)
        np.testing.assert_array_equal(absolute, np.full((2, 2), .01))
        self.assertAlmostEqual(advantage[0, 0], .001)
        np.testing.assert_allclose(shares, [[1., np.nan], [0., .25], [.25, .25]])
