import unittest

import numpy as np

from physics_hjepa.spatial_forecast_eval import PeriodicPatches, decode_fields


class DenseSpatialReadoutTests(unittest.TestCase):
    def test_periodic_overlap_preserves_pixels_and_orientation(self):
        field = np.arange(16 * 16, dtype=np.float32).reshape(1, 16, 16)
        patches = PeriodicPatches(resolution=16, cells=4)
        extracted = patches.extract(field).reshape(4, 4, 8, 8)
        self.assertEqual(extracted[0, 0, 0, 0], field[0, -2, -2])
        self.assertEqual(extracted[0, 0, 3, 2], field[0, 1, 0])
        np.testing.assert_array_equal(patches.blend(patches.extract(field)), field)

    def test_readout_learns_distinct_pixel_values_within_a_cell(self):
        texture = np.tile(np.arange(16).reshape(4, 4), (4, 4)).astype(np.float32)
        train_signal = np.array([-2, -1, 1, 2], dtype=np.float32)
        train_states = np.broadcast_to(train_signal[:, None, None, None], (4, 1, 4, 4))
        train_truth = train_signal[:, None, None] * texture
        forecast = np.full((1, 1, 4, 4), 0.5, dtype=np.float32)
        encoded_target = -forecast
        decoded, reconstructed = decode_fields(train_states, train_truth, forecast, encoded_target, alpha=1e-6)
        self.assertEqual(decoded.shape, (1, 16, 16))
        np.testing.assert_allclose(decoded[0], 0.5 * texture, atol=1e-5)
        np.testing.assert_allclose(reconstructed[0], -0.5 * texture, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
