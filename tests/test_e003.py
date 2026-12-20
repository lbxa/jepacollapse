"""Exercise the offline E003 report with local trainer artifacts."""

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from eval.artifacts import _append_result
from index.E003.evaluate import report_screens, screen_comparison, screen_result
from physics_hjepa.trace import save_report


class ScreenReportTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))

    def screen(self, case, *, minutes=3, loss=1., mse=.5, commit="760ce51", script=None):
        folder = self.root / case
        run = f"original-{case}"
        probes = folder / "probes" / run
        probes.mkdir(parents=True)
        workers = 0 if case == "baseline" else 4
        train = dict(seed=0, num_workers=workers, prefetch_factor=2 if workers else None)
        model = dict(checkpoint_encoder=case != "workers4-no-checkpoint",
                     levels=[dict(encoder_batch_size=32 if case == "workers4-chunk32" else 8)])
        # The copied artifact tree has a different root from the training job.
        cfg = dict(out_path=f"/scratch/group/{case}", run_id=run, train=train, model=model)
        launch = dict(config=cfg, git_commit=commit, gpu="NVIDIA A100-SXM4-40GB",
                      job=case, node=case, uuid=case, torch="2.15.0+cu132")
        if script:
            launch["script_sha256"] = script
        save_report(folder / "launch.json", launch)
        _append_result(folder / "results.tsv", dict(run_id=run, seed=0, status="completed", steps=2188,
                                                    wall_minutes=minutes, peak_vram_gb=2.63))
        event = {"train/step": 2188, "selection/eligible": True, "compute/eval_seconds": 60,
                 "val/linear_mse": mse - .25, "val/knn_mse": mse + .25}
        for level in (1, 2):
            event[f"selection/level_{level}_collapsed"] = False
            event[f"collapse/level_{level}_num_windows"] = 1200
            event[f"collapse/level_{level}_covariance_rank"] = 90 + level
        with (probes / "evaluations.jsonl").open("w") as stream:
            print(json.dumps(event), file=stream)
        np.savez(probes / "collapse_2188.npz", ids_val=np.arange(1200).astype(str))
        np.savez(probes / "embeddings.npz", num_frames=16)
        torch.save({}, probes / "model.pt")

        with (folder / "updates.jsonl").open("w") as stream:
            for step in range(1, 2189):
                start = (step - 1) % 1094 * 8
                windows = [["train.h5", i // 50, i % 50] for i in range(start, min(start + 8, 8750))]
                crops = [[0, 1]] * (len(windows) // 2)
                hashes = [{"context": "a" * 64, "target": "b" * 64}] * len(crops) if step <= 16 else []
                row = {"step": step, "windows": windows, "crops": crops, "wait_s": .01,
                       "input_sha256": hashes, "train/lr": .001, "train/loss": loss}
                print(json.dumps(row), file=stream)
        return folder

    def report(self):
        with redirect_stdout(StringIO()) as output:
            report_screens(self.root)
        return output.getvalue()

    def test_training_time_excludes_both_baseline_and_final_evaluation(self):
        folder = self.screen("baseline")
        path = folder / "probes/original-baseline/evaluations.jsonl"
        final = path.read_text()
        with path.open("w") as stream:
            print(json.dumps({"train/step": 0, "compute/eval_seconds": 30}), file=stream)
            stream.write(final)
        summary = screen_result(self.root, "baseline").summary
        self.assertEqual(summary["training_s"], 90)
        self.assertEqual(summary["eval_s"], 90)

    def test_faster_with_higher_validation_error_still_gets_a_comparison(self):
        self.screen("baseline", script="legacy")
        trial = self.screen("workers4", script="legacy", minutes=2, mse=.625, loss=.75)
        output = self.report()
        self.assertIn("workers4 vs baseline", output)
        report = json.loads((trial / "comparison.json").read_text())
        self.assertEqual(report["git_commit"], "760ce51")
        self.assertEqual(report["script_sha256"], "legacy")
        self.assertEqual(report["speedup"], 2.)
        self.assertEqual(report["mse_delta"], .125)
        self.assertEqual(report["max_abs_loss_delta"], .25)
        self.assertNotIn("release", report)
        summary = json.loads((trial / "summary.json").read_text())
        self.assertEqual(summary, report["trial"])
        self.assertEqual(summary["run"], "original-workers4")
        self.assertEqual(summary["training_s"], 60)
        self.assertAlmostEqual(summary["wait_s"], 21.88)
        self.assertEqual(summary["collapse"]["collapse/level_2_covariance_rank"], 92)

    def test_missing_serial_and_failed_chunk_leave_other_results_available(self):
        control = self.screen("workers4")
        chunk = self.screen("workers4-chunk32")
        _append_result(chunk / "results.tsv", dict(run_id="original-workers4-chunk32", status="failed"))
        other = self.screen("workers4-no-checkpoint")
        output = self.report()
        self.assertIn("baseline unavailable", output)
        self.assertIn("workers4-chunk32 unavailable", output)
        self.assertTrue((control / "summary.json").exists())
        self.assertFalse((control / "comparison.json").exists())
        self.assertFalse((chunk / "comparison.json").exists())
        report = json.loads((other / "comparison.json").read_text())
        self.assertEqual(report["control"]["case"], "workers4")
        self.assertEqual(report["trial"]["case"], "workers4-no-checkpoint")

    def test_unmatched_revision_only_blocks_its_pair(self):
        self.screen("baseline", commit="other")
        workers = self.screen("workers4")
        chunk = self.screen("workers4-chunk32")
        self.assertIn("Unmatched git_commit", self.report())
        self.assertFalse((workers / "comparison.json").exists())
        self.assertTrue((chunk / "comparison.json").exists())

    def test_unmatched_training_or_validation_inputs(self):
        self.screen("baseline")
        self.screen("workers4")
        control = screen_result(self.root, "baseline")
        trial = screen_result(self.root, "workers4")
        for key in ("windows", "crops", "train/lr", "input_sha256"):
            with self.subTest(changed=key):
                trial.updates[13][key] = None
                with self.assertRaisesRegex(ValueError, key):
                    screen_comparison(control, trial)
                trial.updates[13][key] = control.updates[13][key]
        trial.validation_ids.reverse()
        with self.assertRaisesRegex(ValueError, "Validation windows"):
            screen_comparison(control, trial)
