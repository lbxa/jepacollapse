"""Verify each NYU job without allocating a GPU or contacting Slurm."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import torch
from omegaconf import OmegaConf
from physics_jepa.utils.hydra import compose
from physics_hjepa import submit_hjepa
from physics_hjepa.hjepa import HierarchicalJEPA
from physics_hjepa.train_hjepa import stage_restart


EXPECTED = {
    "hjepa-l3-s8": (3, 32, (16, 24, 32)),
    "multi-horizon-l1-s8": (1, 16, (16, 24, 32)),
    "single-horizon-l1": (1, 16, (16,)),
    "direct-l1-s16": (1, 16, (16, 32)),
    "direct-l1-s4": (1, 16, (16, 20)),
    "direct-l1-s8": (1, 16, (16, 24)),
}


class ControlTests(unittest.TestCase):
    def test_controls_match_overlap_training_and_forecast_endpoints(self):
        overlap = submit_hjepa.CONFIG.with_name("train_activematter_hjepa_overlap.yaml")
        original = compose(str(overlap))
        self.assertTrue(set(EXPECTED).isdisjoint(original.variants))
        for variant, (depth, history, endpoints) in EXPECTED.items():
            with self.subTest(variant=variant):
                cfg = compose(str(submit_hjepa.CONFIG), [f"experiment={variant}", "~launch"])
                self.assertEqual(cfg.dataset, original.dataset)
                self.assertEqual(cfg.tracking, original.tracking)
                self.assertEqual(dict(cfg.train), {**original.train, "run_name": f"{variant}-seed1"})
                self.assertEqual(dict(cfg.model), {**original.model, "levels": cfg.model.levels})
                with torch.device("meta"), torch.no_grad():
                    model = HierarchicalJEPA(cfg).eval()
                    forecasts, _ = model.forecast(torch.empty(4, 11, 64, 224, 224))
                self.assertEqual((len(forecasts), model.history_frames, model.horizons),
                                 (depth, history, endpoints))
                for _, prediction, target in forecasts:
                    self.assertEqual(prediction.shape, target.shape)

    def test_each_job_is_submitted_individually_and_once(self):
        script = submit_hjepa.ROOT / submit_hjepa.SCRIPT
        self.assertNotIn("--array", script.read_text())
        for batch, seed in (("george", 1), ("noga", 2)):
            with patch.object(submit_hjepa.subprocess, "run") as run, redirect_stdout(StringIO()):
                submit_hjepa.main([batch, "--all"])
            self.assertEqual(run.call_count, 6)
            self.assertCountEqual(
                [call.args[0] for call in run.call_args_list],
                [["sbatch", f"--job-name={batch}-{variant}-seed{seed}", submit_hjepa.SCRIPT, batch, variant]
                 for variant in EXPECTED],
            )

    def test_single_job_preview_and_invalid_selections_do_not_submit(self):
        with patch.object(submit_hjepa.subprocess, "run") as run, redirect_stdout(StringIO()) as preview:
            submit_hjepa.main(["noga", "direct-l1-s4", "--resume-job", "120", "--dry-run"])
            self.assertEqual(shlex.split(preview.getvalue()),
                             ["sbatch", "--job-name=noga-direct-l1-s4-seed2", submit_hjepa.SCRIPT,
                              "noga", "direct-l1-s4", "120"])
            for args in (["george"], ["george", "hjepa-l3"], ["noga", "--all", "--resume-job", "120"]):
                with self.assertRaises(SystemExit), redirect_stderr(StringIO()):
                    submit_hjepa.main(args)
            run.assert_not_called()

    def test_import_preserves_training_state_and_rejects_mismatches(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            src, dst = root / "modal.pt", root / "job-1/restart.pt"
            path = submit_hjepa.CONFIG.with_name("train_activematter_hjepa_overlap.yaml")
            cfg = compose(str(path), ["~launch", f"out_path={dst.parent}", f"++train.restart_path={dst}"])
            saved = OmegaConf.to_container(cfg, resolve=True)
            saved["out_path"] = "/mnt/anticollapse/job"
            saved["train"]["restart_path"] = "/mnt/anticollapse/job/restart.pt"
            saved["tracking"]["entity"] = "noga-nyu"
            training = {"models": [1], "gradients": [[2]], "optimizer": {"step": 13}, "scheduler": {"idx": 13}}
            torch.save({**training, "config": saved, "next_epoch": 1, "out_path": "/mnt/weights"}, src)
            cfg.train.seed = 2
            with self.assertRaisesRegex(ValueError, "does not match"):
                stage_restart(src, cfg)
            self.assertFalse(dst.exists())
            cfg.train.seed = 1
            stage_restart(src, cfg)
            result = torch.load(dst, weights_only=True)
            self.assertEqual(result["config"], OmegaConf.to_container(cfg, resolve=True))
            self.assertEqual(result["out_path"], str(dst.parent / "weights"))
            for key, value in training.items():
                self.assertEqual(result[key], value)
            torch.save({**result, "next_epoch": 3}, dst)
            stage_restart(src, cfg)
            self.assertEqual(torch.load(dst, weights_only=True)["next_epoch"], 3)

    def test_worker_reuses_only_the_requested_checkpoint(self):
        # Echo the real script's arguments in place of starting the trainer.
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            python = root / ".venv/bin/python"
            python.parent.mkdir(parents=True)
            python.symlink_to(shutil.which("echo"))
            for split in ("train", "valid"):
                (root / "active_matter/data" / split).mkdir(parents=True)
            env = {"PATH": os.environ["PATH"], "HJEPA_SCRATCH": folder, "SLURM_SUBMIT_DIR": folder,
                   "SLURM_JOB_ID": "120"}
            command = ["bash", str(submit_hjepa.ROOT / submit_hjepa.SCRIPT), "noga", "direct-l1-s4"]
            first = subprocess.run(command, env=env, text=True, capture_output=True, check=True)
            checkpoint = root / "checkpoints/active_matter_hjepa/noga/direct-l1-s4/job-120/restart.pt"
            self.assertIn(f"++train.restart_path={checkpoint}", first.stdout)
            self.assertIn("batch=noga experiment=direct-l1-s4 ~launch", first.stdout)
            env["SLURM_JOB_ID"] = "121"
            retry = [*command, "120"]
            missing = subprocess.run(retry, env=env, text=True, capture_output=True)
            self.assertNotEqual(missing.returncode, 0)
            self.assertIn("Cannot resume", missing.stderr)
            checkpoint.symlink_to(submit_hjepa.CONFIG)
            resumed = subprocess.run(retry, env=env, text=True, capture_output=True, check=True)
            self.assertEqual(resumed.stdout, first.stdout)
