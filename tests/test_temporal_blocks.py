from contextlib import redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import h5py
import numpy as np
import torch

from physics_hjepa.temporal_blocks import TemporalBlockJEPA, TemporalBlockTrainer, temporal_block_config, train_block_trial
from physics_hjepa.history_window import HistoryWindowJEPA, history_config
from physics_hjepa.run_results import refit_knn_mse, verify


CONFIGS = Path(__file__).resolve().parents[1] / "configs"
ARMS = ("ordered-2", "spectral-2", "ordered-3", "spectral-3")
TINY = (
    "dataset.num_chans=7", "dataset.resolution=8", "dataset.min_resolution=8",
    "model.dims=[2,4,4,8]", "model.num_res_blocks=[1,1,1,1]", "model.long_forecast.hidden_dim=8",
    "train.device=cpu", "train.batch_size=2", "train.target_global_batch_size=2", "+train.steps=1",
    "tracking.mode=disabled",
)


class TemporalBlockTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.addClassCleanup(torch.set_num_threads, threads)

    def test_matched_recipe_and_initial_parameters(self):
        for seed in (0, 1):
            previous = history_config(CONFIGS, 8, seed)
            torch.manual_seed(seed)
            reference = dict(HistoryWindowJEPA(previous).named_parameters())
            for arm in ARMS:
                with self.subTest(arm=arm, seed=seed):
                    cfg = temporal_block_config(CONFIGS, arm, seed)
                    self.assertEqual(cfg.dataset, previous.dataset)
                    self.assertEqual(cfg.train, previous.train)
                    self.assertEqual(cfg.tracking.evaluation, previous.tracking.evaluation)
                    self.assertEqual(cfg.tracking.selection_metric, previous.tracking.selection_metric)
                    self.assertEqual(cfg.tracking.name, f"hjepa-{arm}-s{seed}")
                    for key, value in previous.model.items():
                        if key == "long_forecast":
                            for option, setting in value.items():
                                self.assertEqual(cfg.model.long_forecast[option], setting)
                        else:
                            self.assertEqual(cfg.model[key], value)
                    torch.manual_seed(seed)
                    model = TemporalBlockJEPA(cfg)
                    shared = {k: v for k, v in model.named_parameters() if not k.startswith("level3.")}
                    self.assertEqual(reference.keys(), shared.keys())
                    for key in reference:
                        torch.testing.assert_close(reference[key], shared[key], rtol=0, atol=0)
                    count = sum(p.numel() for p in model.parameters())
                    self.assertEqual(count, 3_069_968 if cfg.model.long_forecast.depth == 2 else 3_251_472)

    def test_signed_modes_and_separate_output_slots(self):
        for arm in ARMS[:2]:
            torch.manual_seed(6)
            model = TemporalBlockJEPA(temporal_block_config(CONFIGS, arm, 0, TINY)).eval()
            basis = model.basis_matrix
            torch.testing.assert_close(basis @ basis.T, torch.eye(8))
            if model.block_basis == "ordered":
                torch.testing.assert_close(basis, torch.eye(8))
            else:
                torch.testing.assert_close(basis @ torch.ones(8), torch.tensor([8**0.5] + [0.] * 7))
                mode3 = torch.cos(3 * torch.pi * (torch.arange(8) + 0.5) / 8)
                torch.testing.assert_close(basis @ mode3, torch.tensor([0., 0., 0., 2., 0., 0., 0., 0.]))
            # Excite one input frame or cosine mode. Other output slots must be independent.
            frames = torch.randn(2, 4, 8, 8)
            altered = frames + basis[3, :, None] * torch.arange(8.)
            before, after = (model._encode_blocks(x) for x in (frames, altered))
            keep = torch.arange(8) != 3
            torch.testing.assert_close(after[..., keep], before[..., keep])
            self.assertGreater((after[..., 3] - before[..., 3]).abs().max().item(), 1e-3)

    def test_future_alignment_horizon_weights_and_gradients(self):
        observed, future = torch.randn(2, 7, 32, 8, 8), torch.randn(2, 7, 32, 8, 8)
        for arm in ARMS:
            with self.subTest(arm=arm):
                model = TemporalBlockJEPA(temporal_block_config(CONFIGS, arm, 0, (*TINY, "train.precision=fp32")))
                result = model.predict(observed)
                future_fine, targets = model.encode_targets(future)
                all_blocks = model.encode_contiguous_blocks(future_fine.mean(dim=(-2, -1)))
                torch.testing.assert_close(targets, all_blocks[:, [0, 1, 3]])
                torch.manual_seed(11)
                losses = model.loss(result, future_fine, targets)
                if model.level3 is not None:
                    observed_pairs = result.block_states.unflatten(1, (2, 2)).flatten(-2)
                    torch.testing.assert_close(result.level3_states, model.level3.encoder(observed_pairs))
                    upper_targets = model.level3.encoder(all_blocks.unflatten(1, (2, 2)).flatten(-2))
                    lower_errors = (result.long - targets).square().mean(dim=(0, 2))
                    upper_errors = (result.level3 - upper_targets).square().mean(dim=(0, 2))
                    for i, h in enumerate((16, 32)):
                        torch.testing.assert_close(losses[f"level_3/h{h}/prediction_mse"], upper_errors[i])
                    expected = (lower_errors[0] + ((lower_errors[1:] + upper_errors) / 2).sum()) / 3
                    torch.testing.assert_close(expected, losses["coarse/weighted_mse"])
                    torch.testing.assert_close(losses["loss"], losses["level_1/loss"] + expected
                                               + 0.09 * losses["coarse/sigreg_loss"])
                    grad, = torch.autograd.grad(upper_errors.sum(), result.fine_states, retain_graph=True)
                    self.assertGreater(grad.abs().sum().item(), 0)
                losses["loss"].backward()
                self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters()))

    def test_tracked_probes_frequency_errors_and_epoch_recovery(self):
        with TemporaryDirectory() as temporary, redirect_stdout(StringIO()) as logs, patch.dict(os.environ):
            root = Path(temporary)
            data = root / "active_matter"
            rng = np.random.default_rng(4)
            shape = (1, 67, 8, 8)  # The course k=50 candidate needs at least 50 training windows.
            for split, count in (("train", 16), ("valid", 2), ("test", 2)):
                directory = data / "data" / split
                directory.mkdir(parents=True)
                for index in range(count):
                    with h5py.File(directory / f"{index:02}.h5", "w") as file:
                        file["scalars/L"] = 10.0
                        file["scalars/alpha"] = float(index)
                        file["scalars/zeta"] = float(index + 1)
                        file["t0_fields/concentration"] = np.ones(shape, dtype=np.float32)
                        file["t1_fields/velocity"] = rng.normal(size=(*shape, 2)).astype(np.float32)
                        file["t2_fields/D"] = rng.normal(size=(*shape, 2, 2)).astype(np.float32)
            for arm in ("ordered-2", "spectral-3"):
                out = root / arm
                overrides = (*TINY, f"dataset.data_dir={data}", f"out_path={out}", "train.num_epochs=2")
                cfg = temporal_block_config(CONFIGS, arm, 0, overrides)
                volume = Mock()
                volume.commit.side_effect = [InterruptedError("preempted"), None]
                with self.assertRaisesRegex(InterruptedError, "preempted"):
                    train_block_trial(TemporalBlockTrainer(cfg), "ab100f09ee12", volume)
                bundle, = out.glob("*/bundle")
                prefix = (bundle / "history.jsonl").read_bytes()
                self.assertEqual(torch.load(bundle / "checkpoint.pt", weights_only=True)["updates"], 1)
                train_block_trial(TemporalBlockTrainer(cfg), "ab100f09ee12", volume)
                self.assertEqual([bundle], list(out.glob("*/bundle")))
                self.assertTrue((bundle / "history.jsonl").read_bytes().startswith(prefix))
                self.assertIn("training from 1/2 optimizer steps", logs.getvalue())
                for name in ("physics_hjepa/temporal_blocks.py", "physics_hjepa/temporal_blocks.yaml",
                             "physics_hjepa/history_window.py"):
                    self.assertEqual((bundle / "study_source" / name).read_bytes(), (CONFIGS.parent / name).read_bytes())
                verify(bundle)
                rows = [json.loads(line) for line in (bundle / "history.jsonl").read_text().splitlines()]
                report, = (row for row in rows if "test/windows" in row)
                with np.load(bundle / "evaluations/step-00000002.npz", allow_pickle=False) as arrays:
                    self.assertIn("val/collapse/level_1/channels/covariance_rank", report)
                    self.assertEqual(arrays["val/collapse/level_1/channels/state_index"], 15)
                    for level in range(1, int(arm[-1]) + 1):
                        prefix = f"collapse/level_{level}/mean"
                        self.assertIn(f"val/{prefix}/singular_rank", report)
                        self.assertIn(f"val/{prefix}/covariance_rank", report)
                        self.assertIn(f"train/{prefix}/explained_variance_ratio", arrays)
                        self.assertEqual(arrays[f"val/{prefix}/scores"].shape[1], 3)
                        self.assertIn(f"test/{prefix}/singular_values", arrays)
                    for split in ("val", "test"):
                        probe = f"{split}/probe/mean/level_1"
                        self.assertEqual(report[f"{split}/probe/knn/n_neighbors"], 15)
                        np.testing.assert_allclose(arrays[f"{split}/level_1_mean_features"],
                                                   arrays[f"{split}/fine_states"].mean(axis=1))
                        np.testing.assert_allclose(refit_knn_mse(arrays, split=split, pooling="mean", level=1),
                                                   [report[f"{probe}/knn/{p}_mse"] for p in ("alpha", "zeta")])
                        linear = arrays[f"{split}/probe/mean/level_1_linear_prediction"]
                        labels = arrays[f"{split}/probe/mean/eval_labels_zscore"]
                        np.testing.assert_allclose(((linear - labels)**2).mean(axis=0),
                                                   [report[f"{probe}/linear/{p}_mse"] for p in ("alpha", "zeta")])
                        slot = "frame" if arm == "ordered-2" else "dct"
                        for h in (8, 16, 32):
                            mses = [report[f"{split}/long/h{h}/{slot}_{i}_mse"] for i in range(8)]
                            self.assertAlmostEqual(float(np.mean(mses)), report[f"{split}/long/h{h}/prediction_mse"])
                        if arm == "spectral-3":
                            np.testing.assert_array_equal(arrays[f"{split}/pca/level_3_end_indices"][0], [15, 31, 47, 63])
                            err = arrays[f"{split}/level_3_prediction"] - arrays[f"{split}/pca/future_level_3_states"]
                            np.testing.assert_allclose(np.square(err).mean(axis=(0, 2)),
                                                       [report[f"{split}/level_3/h{h}/prediction_mse"] for h in (16, 32)])


if __name__ == "__main__":
    unittest.main()
