"""Numerical checks independent of the evaluation schedule."""

import unittest

import numpy as np
import torch

from eval import collapse


class CollapseTests(unittest.TestCase):
    def test_selection_rejects_constant_and_single_direction_embeddings(self):
        for features, expected in (
            (np.zeros((4, 3)), True),
            (np.outer([0., 1., 2., 3.], [10., -20., 3.]), True),
            (np.eye(4), False),
        ):
            stats, _ = collapse.spectrum(features)
            self.assertEqual(collapse.is_collapsed(stats), expected)

    def test_population_statistics_and_training_pca(self):
        train = np.array([[10, 0, 0], [11, 0, 0], [12, 0, 0]])
        val = np.array([[0, 0, 0], [1, 2, 0], [2, 4, 0]], dtype=float)
        stats, arrays = collapse.embedding_statistics(train, val)
        np.testing.assert_allclose(arrays["center"], [11, 0, 0])
        np.testing.assert_allclose(np.abs(arrays["scores"][:, 0]), [11, 10, 9])
        np.testing.assert_allclose(arrays["covariance_matrix"], np.cov(val.T, bias=True))
        np.testing.assert_allclose(arrays["std_per_dimension"], val.std(axis=0))
        self.assertTrue(np.isnan(arrays["correlation_matrix"][2]).all())
        self.assertAlmostEqual(stats["dead_dim_fraction"], 1 / 3)
        self.assertAlmostEqual(stats["mean_abs_offdiag_corr"], 1)
        self.assertAlmostEqual(stats["relative_covariance_rank"], 0.5)
        np.testing.assert_allclose(arrays["pairwise_cosine"], [1])

    def test_undefined_metrics_are_omitted(self):
        zeros = np.zeros((3, 2))
        stats, _ = collapse.embedding_statistics(zeros, zeros)
        for name in ("pc1_fraction", "pc3_cumulative", "components_90", "mean_pairwise_cosine",
                     "mean_abs_offdiag_corr"):
            self.assertNotIn(name, stats)
        for name in ("covariance_rank", "singular_rank", "rms_std"):
            self.assertEqual(stats[name], 0)
        grids = collapse.GridStatistics(offset=0, stride=1)
        grids.update([("a", 0, 0)], np.zeros((1, 1, 2, 1, 1)), None)
        stats, arrays = grids.finish()
        self.assertEqual(arrays["temporal_similarity_by_lag"].shape, (0, 2))
        for name in ("temporal_variance_ratio", "temporal_delta_rms", "temporal_effective_rank",
                     "prediction_mse", "persistence_mse", "prediction_skill"):
            self.assertNotIn(name, stats)

    def test_overlapping_windows_and_batched_channel_statistics(self):
        a = np.random.default_rng(7).normal(size=(3, 3, 2, 2))
        b = np.random.default_rng(8).normal(size=(2, 3, 2, 2))
        windows = np.stack([a[:2], a[1:], b])
        grids = collapse.GridStatistics(offset=1, stride=2)
        grids.update([("a", 0, 0)], windows[:1], None)
        grids.update([("a", 0, 2), ("a", 1, 0)], windows[1:], None)
        stats, arrays = grids.finish()
        np.testing.assert_array_equal(arrays["timestamps"], [1, 3, 5, 1, 3])
        np.testing.assert_array_equal(arrays["latent_states"], np.concatenate([a, b]))
        np.testing.assert_array_equal(arrays["temporal_similarity_by_lag"][:, 0], [2, 4])
        deltas = np.concatenate([np.diff(a, axis=0), np.diff(b, axis=0)]).reshape(3, -1)
        rank = collapse.spectrum(deltas)[0]["covariance_rank"]
        self.assertAlmostEqual(stats["temporal_effective_rank"], rank)
        self.assertAlmostEqual(stats["temporal_delta_rms"], np.sqrt(np.mean(deltas**2)))
        within = (3 * a.var(0).mean() + 2 * b.var(0).mean()) / 5
        total = np.concatenate([a, b]).var(0).mean()
        self.assertAlmostEqual(stats["within_trajectory_variance"], within)
        self.assertAlmostEqual(stats["between_trajectory_variance"], total - within)
        self.assertAlmostEqual(stats["temporal_variance_ratio"], within / total)
        np.testing.assert_allclose(arrays["sample_variance_map"], windows.var(0).mean((0, 1)))
        self.assertAlmostEqual(stats["spatial_variance"], windows.var((-2, -1)).mean())
        centered = windows - windows.mean(0)
        rows = centered.transpose(0, 1, 3, 4, 2).reshape(-1, 3)
        self.assertAlmostEqual(stats["channel_effective_rank"], collapse.spectrum(rows)[0]["covariance_rank"])

    def test_interleaved_timestamps_use_exact_stride_and_persistence(self):
        grids = collapse.GridStatistics(offset=0, stride=2)
        states = np.array([0., 2., 1., 3.]).reshape(2, 2, 1, 1, 1)
        prediction = torch.tensor([1., 1.])
        target = torch.tensor([2., 2.])
        last = torch.tensor([0., 0.])
        grids.update([("a", 0, 0), ("a", 0, 1)], states, (prediction, target, last))
        stats, _ = grids.finish()
        self.assertEqual(stats["temporal_delta_rms"], 2)
        self.assertEqual(stats["prediction_mse"], 1)
        self.assertEqual(stats["persistence_mse"], 4)
        self.assertEqual(stats["prediction_skill"], 0.75)
