"""Check causal block forecasts and tracked physical evaluation on tiny clips."""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import h5py
import numpy as np
import torch

from physics_hjepa.evaluation import embedding_geometry, score_probe_features, temporal_embedding_geometry
from physics_hjepa.course_evaluation import export_checkpoint, validation_metrics
from physics_hjepa.pca_latents import _read_frames
from physics_hjepa.hjepa_multihorizon import MultiHorizonJEPA
from physics_hjepa.run_results import _verify_neighbor_indices, read_history, refit_knn_mse, verify
from physics_hjepa.tracked_training import train_tracked
from physics_hjepa.train_hjepa import HJepaTrainer
from physics_jepa.utils.hydra import compose


CONFIG = Path(__file__).resolve().parents[1] / "configs/train_activematter_hjepa_multihorizon.yaml"


def _tiny_config(*overrides):
    return compose(str(CONFIG), [
        "dataset.num_chans=7", "dataset.resolution=8", "dataset.min_resolution=8",
        "model.dims=[2,4,4,8]", "model.num_res_blocks=[1,1,1,1]", "model.sigreg_projections=4",
        "model.long_forecast.hidden_dim=8", "train.device=cpu", "train.batch_size=2",
        "train.target_global_batch_size=2", "train.num_epochs=1", "+train.steps=1",
        "tracking.mode=disabled", "tracking.evaluation.n_neighbors=1", *overrides,
    ])


class MultiHorizonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.addClassCleanup(torch.set_num_threads, threads)

    def test_production_matrix(self):
        cfg = compose(str(CONFIG))
        self.assertEqual(cfg.train.num_epochs, 5)
        self.assertEqual(cfg.train.batch_size, cfg.train.target_global_batch_size)
        self.assertEqual(cfg.train.batch_size, 8)
        self.assertEqual(cfg.dataset.num_frames, 32)
        self.assertEqual(cfg.tracking.evaluation.n_neighbors, 15)
        self.assertEqual(list(cfg.tracking.evaluation.starts), [0])
        self.assertEqual(list(cfg.model.long_forecast.horizons), [8, 16, 32])
        names = []
        for variant in cfg.hierarchy_modes:
            for seed in (0, 1):
                run = compose(str(CONFIG), [f"hierarchy_mode={variant}", f"train.seed={seed}"])
                names.append(run.tracking.name)
        self.assertEqual(names, ["flat-s0", "flat-s1", "pool8-s0", "pool8-s1", "hjepa8-s0", "hjepa8-s1"])

    def test_effective_rank_tracks_variance_concentration_and_exact_collapse(self):
        vectors = np.array([[10, 0], [-10, 0], [0, 1], [0, -1]], dtype=np.float64)
        geometry = embedding_geometry(vectors)
        power = np.array([100.0, 1.0]) / 101
        self.assertAlmostEqual(geometry["variance_effective_rank"], np.exp(-np.dot(power, np.log(power))))
        self.assertLess(geometry["variance_effective_rank"], geometry["effective_rank"])
        scaled = embedding_geometry(vectors * 1e-7)
        self.assertAlmostEqual(scaled["variance_effective_rank"], geometry["variance_effective_rank"])
        self.assertAlmostEqual(scaled["rms_std"] / geometry["rms_std"], 1e-7)

        constant = embedding_geometry(np.full((7, 3), 0.1))
        self.assertEqual(constant["variance_effective_rank"], 0.0)
        self.assertEqual(constant["rms_std"], 0.0)

    def test_temporal_effective_rank_removes_trajectory_offsets(self):
        motion = np.array([[0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]])
        offsets = np.array([[-10, 0, 0], [0, 0, 0], [10, 0, 0]])
        states = offsets[:, None] + motion[None]
        self.assertAlmostEqual(embedding_geometry(states.mean(1))["variance_effective_rank"], 1.0)
        temporal = temporal_embedding_geometry(states)
        self.assertAlmostEqual(temporal["variance_effective_rank"], 2.0)
        self.assertAlmostEqual(temporal["rms_std"], np.sqrt(1 / 3))
        repeated = np.broadcast_to(np.array([0.1, 0.2, 0.3]), (3, 7, 3)).copy()
        self.assertEqual(temporal_embedding_geometry(repeated)["variance_effective_rank"], 0.0)

    def test_direct_forecast_and_target_alignment(self):
        observed, future = torch.randn(2, 7, 32, 8, 8), torch.randn(2, 7, 32, 8, 8)
        for mode, tokens in (("flat", 32), ("pool8", 4), ("hjepa8", 4)):
            with self.subTest(mode=mode):
                model = MultiHorizonJEPA(_tiny_config(f"hierarchy_mode={mode}"))
                sizes = []
                hook = model.long_predictor.register_forward_pre_hook(lambda _, args: sizes.append(args[0].size(1)))
                prediction, losses = model(observed, future)
                changed = future.clone()
                changed[:, :, 24:] += 1
                revised, _ = model(observed, changed)
                hook.remove()
                self.assertEqual(sizes, [tokens, tokens])
                torch.testing.assert_close(prediction, revised)
                _, targets = model.encode_targets(future)
                _, other_targets = model.encode_targets(changed)
                torch.testing.assert_close(targets[:, :2], other_targets[:, :2])
                self.assertGreater((targets[:, 2] - other_targets[:, 2]).abs().max().item(), 0)
                self.assertEqual(prediction.dtype, torch.bfloat16)
                self.assertEqual(losses["loss"].dtype, torch.float32)
                losses["loss"].backward()
                self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters()))

    def test_fifteen_neighbors_use_training_distances_and_labels(self):
        train = np.arange(20, dtype=np.float64).reshape(-1, 1)
        holdout = np.array([[20.5], [-1.5]])
        train_labels = np.column_stack((train[:, 0], train[:, 0]**2))
        labels = np.array([[30.0, 37.0], [75.0, 19.0]])
        _, _, fitted = score_probe_features([train], train_labels, [holdout], labels,
                                            n_neighbors=15, record_neighbors=True)
        expected = np.array([np.arange(19, 4, -1), np.arange(15)])
        np.testing.assert_array_equal(fitted["level_1_knn_indices"], expected)
        standardized = (train_labels - train_labels.mean(axis=0)) / train_labels.std(axis=0)
        np.testing.assert_allclose(fitted["level_1_knn_prediction"], standardized[expected].mean(axis=1))
        incorrect = expected.copy()
        incorrect[0, -1] = 0
        with self.assertRaises(AssertionError):
            _verify_neighbor_indices(incorrect, train, holdout, 15)

    def test_preflight_and_held_out_forecasts(self):
        with TemporaryDirectory() as directory, redirect_stdout(StringIO()):
            root = Path(directory)
            dataset = root / "active_matter"
            rng = np.random.default_rng(3)
            shape = (1, 67, 8, 8)  # Four official 32-frame windows per trajectory.
            for split, count in (("train", 20), ("valid", 2), ("test", 2)):
                folder = dataset / "data" / split
                folder.mkdir(parents=True)
                for index in range(count):
                    with h5py.File(folder / f"{index}.h5", "w") as file:
                        file["scalars/L"] = 10.0
                        file["scalars/alpha"] = float(index)
                        file["scalars/zeta"] = float(2 * index + 1)
                        file["t0_fields/concentration"] = np.ones(shape, dtype=np.float32)
                        file["t1_fields/velocity"] = rng.normal(size=(*shape, 2)).astype(np.float32)
                        file["t2_fields/D"] = rng.normal(size=(*shape, 2, 2)).astype(np.float32)

            out = root / "runs"
            cfg = _tiny_config("hierarchy_mode=hjepa8", "tracking.evaluation.n_neighbors=15",
                               f"dataset.data_dir={dataset}", f"out_path={out}")
            train_tracked(HJepaTrainer(cfg), check_gpu=True)
            self.assertFalse(out.exists())
            HJepaTrainer(cfg).train()
            bundle, = out.glob("*/bundle")
            checkpoint, rows = read_history(bundle)
            self.assertEqual(checkpoint["updates"], 1)
            report, = [row for row in rows if "test/physics/primary_mse" in row]
            official = validation_metrics(bundle / "course-embeddings.npz", dataset)
            for key, expected in official.items():
                self.assertEqual(report[key], expected)
            with np.load(bundle / "course-embeddings.npz") as submission:
                self.assertEqual(submission["X_train"].shape, (80, 8))
                i, = np.flatnonzero(submission["ids_train"] == "0.h5:0:3")
                # This window crosses the boundary between the two archived clips.
                model = MultiHorizonJEPA(cfg).eval()
                model.load_state_dict(checkpoint["models"][0])
                with h5py.File(dataset / "data/train/0.h5") as shard, torch.inference_mode():
                    clip = _read_frames(shard, 0, np.arange(3, 35), cfg.dataset).transpose(0, 1)[None]
                    expected = model.predict(clip).fine_states.mean((-2, -1)).float().mean(1)
                np.testing.assert_allclose(submission["X_train"][i], expected[0], rtol=1e-5, atol=1e-6)
                export_checkpoint(bundle / "checkpoint.pt", dataset, root / "recovered.npz")
                with np.load(root / "recovered.npz") as recovered:
                    for key in submission.files:
                        np.testing.assert_array_equal(recovered[key], submission[key])
            with self.assertRaisesRegex(ValueError, "digest"):
                export_checkpoint(bundle / "checkpoint.pt", dataset, root / "wrong.npz",
                                  snapshot=bundle / "course-embeddings.npz")
            self.assertFalse(any(key.startswith("course/test/") for key in report))
            self.assertAlmostEqual(checkpoint["best_score"], report["val/probe/mean/level_1/linear/mse_mean"])
            for split in ("train_eval", "val", "test"):
                for level in ("level_1", "long"):
                    for scope in ("mean", "temporal"):
                        key = f"{split}/{level}/{scope}_variance_effective_rank"
                        self.assertTrue(np.isfinite(report[key]))
            with np.load(bundle / "evaluations/step-00000001.npz", allow_pickle=False) as arrays:
                scale = arrays["test/physics/target_scale"]
                error = (arrays["test/physics/predicted"] - arrays["test/future"]) / scale
                self.assertAlmostEqual(float(np.mean(error[:, :2]**2)), report["test/physics/primary_mse"])
                self.assertEqual(arrays["test/sample_ids"].shape, (2,))
                for split in ("val", "test"):
                    self.assertEqual(report[f"{split}/probe/knn/n_neighbors"], 15)
                    self.assertEqual(report[f"{split}/probe/knn/n_train"], 20)
                    self.assertEqual(arrays[f"{split}/probe/mean/level_1_knn_indices"].shape, (2, 15))
                    np.testing.assert_allclose(
                        refit_knn_mse(arrays, split=split, pooling="mean", level=1),
                        [report[f"{split}/probe/mean/level_1/knn/{p}_mse"] for p in ("alpha", "zeta")],
                    )

                np.testing.assert_array_equal(arrays["test/pca/frame_indices"][0], np.arange(64))
                np.testing.assert_array_equal(arrays["test/pca/block_end_indices"][0], np.arange(7, 64, 8))
                for states, steps in (("fine_states", 64), ("block_states", 8)):
                    train, test = [np.concatenate((arrays[f"{split}/{states}"],
                                                   arrays[f"{split}/pca/future_{states}"]), axis=1)
                                   for split in ("train", "test")]
                    self.assertEqual(train.shape, (20, steps, 8))
                    train = train.reshape(-1, 8)
                    mean = train.mean(axis=0)
                    _, _, axes = np.linalg.svd(train - mean, full_matrices=False)
                    projected = (test - mean) @ axes[:3].T
                    self.assertEqual(projected.shape, (2, steps, 3))
                    self.assertTrue(np.isfinite(projected).all())
            verify(bundle)


if __name__ == "__main__":
    unittest.main()
