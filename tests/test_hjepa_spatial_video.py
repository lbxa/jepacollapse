import unittest

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from physics_hjepa.hjepa_spatial_video import RIDGE, checked_readout
from physics_hjepa.spatial_forecast_eval import PeriodicPatches


class SpatialMovieReadoutTests(unittest.TestCase):
    def test_collinear_features_match_an_independent_double_precision_svd_fit(self):
        rng = np.random.default_rng(14)
        common = rng.normal(size=(15, 1, 4, 4))
        z = (common + .0001 * rng.normal(size=(15, 6, 4, 4))).astype(np.float32)
        truth = rng.normal(size=(12, 16, 16)).astype(np.float32)
        predicted, reconstructed, first_single, sensitivity, _ = checked_readout(z[:12], truth, z[12:14], z[14:])
        patches = PeriodicPatches(16, 4)
        tokens = np.moveaxis(z.astype(np.float64), 1, -1).reshape(15, 16, 6)
        train = tokens[:12].reshape(-1, 6)
        scaler = StandardScaler().fit(train)
        svd = Ridge(alpha=RIDGE, solver="svd").fit(scaler.transform(train), patches.extract(truth).astype(np.float64))
        expected = patches.blend(svd.predict(scaler.transform(tokens[12:].reshape(-1, 6))))
        np.testing.assert_allclose(predicted, expected[:2], atol=1e-6)
        np.testing.assert_allclose(reconstructed, expected[2:], atol=1e-6)
        self.assertEqual(first_single.shape, (16, 16))
        self.assertTrue(np.isfinite(sensitivity))


if __name__ == "__main__":
    unittest.main()
