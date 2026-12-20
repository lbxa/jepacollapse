"""Exercise the evaluation lifecycle without a dataset, GPU or network."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from omegaconf import OmegaConf
import torch

from eval.harness import EvaluationHarness, EvaluationPass, EvaluationSchedule, ProbeResult, previous_result


class EvaluationPolicyTests(unittest.TestCase):
    def test_independent_intervals_share_work_only_when_due(self):
        schedule = EvaluationSchedule(probe_every=3, collapse_every=2)
        passes = [schedule.at_step(step, total_steps=8) for step in range(9)]
        diagnostics = EvaluationPass(probes=False, diagnostics=True)
        probe = EvaluationPass(probes=True, diagnostics=False)
        both = EvaluationPass(probes=True, diagnostics=True)
        self.assertEqual(passes, [both, None, diagnostics, probe, diagnostics, None, both, None, both])

    def test_lower_level_collapse_blocks_even_perfect_probes(self):
        scores = {"linear_mse": 0., "knn_mse": 0.}
        levels = {1: {"zero_spread": 1}, 2: {"zero_spread": 0, "covariance_rank": 3., "rms_std": 1.}}
        result = ProbeResult(scores, levels)
        self.assertFalse(result.improves(float("inf")))
        self.assertEqual(result.rejected_levels, [1])
        self.assertNotIn("selection/mean_mse", result.metrics())
        self.assertEqual(result.metrics()["val/knn_mse"], 0.)


class HarnessTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, HF_BUCKET="tests/offline", HF_TOKEN="test", WANDB_API_KEY="test"))
        self.cfg = OmegaConf.create({
            "dataset": {"name": "active_matter"},
            "model": {"loss": "vicreg"},
            "train": {"wandb": False, "std_coeff": 1, "probe_every": 3, "collapse_every": 2},
            "out_path": str(root), "run_id": "example", "results_path": str(root / "results.tsv"),
            "embeddings_bucket": None,
        })
        self.model = torch.nn.Linear(2, 2)
        self.optimizer = torch.optim.SGD(self.model.parameters(), lr=0.1)

    def harness(self, resume=None):
        return EvaluationHarness(self.cfg, "hjepa", self.model, resume=resume)

    def test_resume_merges_final_diagnostics_with_probe_and_retains_previous_best(self):
        state = {
            "run_id": "example", "steps": 3, "last_probe_step": 3, "total_eval_seconds": 4.5,
            "best": {"linear_mse": 0.2, "knn_mse": 0.4, "covariance_rank": 2., "rms_std": 0.3},
            "best_mean_mse": 0.3, "totals": {"wall_minutes": 5., "gpu_hours": 1., "peak_vram_gb": 2.},
        }
        harness = self.harness(state)
        with patch.object(harness, "_evaluate_checkpoint") as evaluate:
            with harness.training(self.optimizer, total_steps=4):
                self.optimizer.step()
                saved = harness.state_dict()
        evaluate.assert_called_once_with(EvaluationPass(probes=True, diagnostics=True))
        self.assertEqual(saved["untrained"], {})  # Legacy restart has no step-zero scores.
        self.assertEqual((saved["steps"], saved["last_probe_step"]), (4, 4))
        for key in ("run_id", "best", "best_mean_mse", "total_eval_seconds"):
            self.assertEqual(saved[key], state[key])
        row = previous_result(self.cfg.results_path, "example")
        self.assertEqual((row["status"], row["linear_mse"], row["knn_mse"]), ("completed", "0.2", "0.4"))
        self.assertGreaterEqual(float(row["wall_minutes"]), 5.)
        self.assertEqual(float(row["gpu_hours"]), 1.)

    def test_failed_initial_diagnostics_restore_rng_and_detach_optimizer_hook(self):
        harness = self.harness()
        initial = torch.get_rng_state()

        def fail(event):
            self.assertEqual(event, EvaluationPass(probes=True, diagnostics=True))
            torch.rand(4)
            raise RuntimeError("diagnostics failed")

        with patch.object(harness, "_evaluate_checkpoint", fail), self.assertRaisesRegex(RuntimeError, "diagnostics"):
            with harness.training(self.optimizer):
                self.fail("Training started after a failed initial check")
        self.assertTrue(torch.equal(torch.get_rng_state(), initial))
        self.optimizer.step()
        self.assertEqual(harness.steps, 0)
        self.assertEqual(previous_result(self.cfg.results_path, "example")["status"], "failed")

    def test_resume_retries_failed_diagnostic_upload_without_selecting_it(self):
        self.cfg.embeddings_bucket = "team/weights"
        harness = self.harness({"run_id": "example", "steps": 2})
        with (patch("eval.environment.HF_HUB_OFFLINE", False),
              patch("eval.artifacts.batch_bucket_files", side_effect=[OSError(), OSError(), None]) as upload,
              self.assertWarns(UserWarning)):
            with self.assertRaises(KeyboardInterrupt), harness.training(self.optimizer):
                with harness.artifacts.stage() as directory:
                    harness.artifacts.save_step(2, directory, self.model, None)
                state = harness.state_dict()
                raise KeyboardInterrupt
            self.assertEqual(state["pending_uploads"], [2])
            resumed = self.harness(state)
            with self.assertRaises(KeyboardInterrupt), resumed.training(self.optimizer):
                raise KeyboardInterrupt
        self.assertEqual(resumed.artifacts.pending_steps, set())
        self.assertEqual(upload.call_count, 3)
        upload.assert_called_with("team/weights", token="test", add=[
            (harness.output / "checkpoints/2/model.pt", "example/checkpoints/2/model.pt")])

    def test_worker_propagates_primary_failure_without_writing_results(self):
        with (patch("eval.harness.dist.is_initialized", return_value=True),
              patch("eval.harness.dist.get_world_size", return_value=2),
              patch("eval.harness.dist.get_rank", return_value=1),
              patch("eval.harness.dist.broadcast") as broadcast):
            harness = self.harness()
            with self.assertRaisesRegex(RuntimeError, "Validation failed on rank 0"):
                with harness.training(self.optimizer):
                    self.fail("Worker ignored primary failure")
        broadcast.assert_called_once()
        self.assertFalse(Path(self.cfg.results_path).exists())
        self.assertFalse(harness.output.exists())

    def test_invalid_intervals_and_run_id_fail_before_training(self):
        with self.assertRaisesRegex(ValueError, "different run"):
            self.harness({"run_id": "other"})
        for name, value in (("probe_every", 0), ("probe_every", True), ("collapse_every", "bad")):
            with self.subTest(name=name, value=value), self.assertRaisesRegex(ValueError, name):
                self.cfg.train[name] = value
                self.harness()
            self.cfg.train[name] = None
