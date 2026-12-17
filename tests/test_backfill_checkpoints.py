"""Exercise the checkpoint allowlist, immutable sync and download verification offline."""

import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from scripts.active_matter import backfill_checkpoints as backup


class BackfillTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.data = self.root / "runs"
        self.output = self.data / "one" / "probes" / "run"
        self.step = self.output / "checkpoints" / "0"
        self.step.mkdir(parents=True)
        self.model = self.step / "model.pt"
        torch.save({"model": {"w": torch.ones(2)}, "config": {}}, self.model)
        self.sync = self.enterContext(patch.object(backup.subprocess, "run"))
        self.download = self.enterContext(patch.object(backup, "download_bucket_files"))
        self.enterContext(patch.dict(os.environ, HF_TOKEN="test-token"))

    def test_preview_only_stages_weight_files(self):
        for name in ("embeddings.npz", "collapse_0.npz", "restart.pt", ".env"):
            (self.step / name).touch()
        (self.output / "model.pt").hardlink_to(self.model)
        jepa = self.data / "two" / "probes" / "other" / "checkpoints" / "42"
        jepa.mkdir(parents=True)
        for name in ("ConvEncoder.pth", "ConvPredictor.pth", "config.yaml"):
            (jepa / name).touch()
        files = list(backup.evaluation_files(self.data))
        self.assertCountEqual([str(item.key) for item in files], [
            "run/model.pt", "run/checkpoints/0/model.pt", "other/checkpoints/42/ConvEncoder.pth",
            "other/checkpoints/42/ConvPredictor.pth", "other/checkpoints/42/config.yaml"])
        backup.backfill(files, "team/archive", self.root)
        self.sync.assert_called_once_with(["hf", "buckets", "sync", str(self.root / "upload"),
                                           "hf://buckets/team/archive", "--ignore-existing", "--dry-run"], check=True)
        self.download.assert_not_called()

    def test_mixed_checkpoints_only_export_configuration_and_weights(self):
        state = {"config": {"seed": 1}, "model": {"w": torch.ones(2)}, "optimizer": {"state": 1}}
        torch.save(state, self.output.parents[1] / "restart.pt")
        old = self.root / "active_matter_hjepa" / "job"
        old.mkdir(parents=True)
        torch.save({"models": [state["model"]], **state}, old / "best.pt")
        torch.save(state["model"], old / "HierarchicalJEPA_2.pth")
        (old / "config.yaml").touch()
        (old / "unknown.pth").touch()
        files = list(backup.evaluation_files(self.data, include_training=True))
        files.extend(backup.legacy_files(self.root))
        self.assertEqual(len(files), 5)
        backup.backfill(files, "team/archive", self.root)
        for key, field in (("run/restart-weights/model.pt", "model"),
                           ("legacy/active_matter_hjepa/job/best.weights.pt", "models")):
            data = torch.load(self.root / "upload" / key, weights_only=True)
            self.assertEqual(set(data), {"config", field})
            torch.testing.assert_close(data[field], state[field] if field == "model" else [state["model"]])

    def test_duplicate_run_and_step_stop_before_sync(self):
        files = list(backup.evaluation_files(self.data))
        with self.assertRaisesRegex(ValueError, "Multiple sources"):
            backup.backfill(files + files, "team/archive", self.root)
        self.sync.assert_not_called()

    def test_batches_split_on_byte_budget_and_preserve_large_files(self):
        keys = [Path(name) for name in ("small", "next", "large", "last")]
        for key, length in zip(keys, (2, 3, 9, 4)):
            with (self.root / key).open("wb") as file:
                file.truncate(length)
        batches = list(backup.transfer_batches(self.root, keys, limit=5))
        self.assertEqual(batches, [keys[:2], keys[2:3], keys[3:]])

    def test_verify_the_download_and_refuse_mismatching_existing_objects(self):
        files = list(backup.evaluation_files(self.data))
        self.download.side_effect = lambda bucket, targets, **kwargs: shutil.copyfile(self.model, targets[0][1])
        rows = backup.backfill(files, "team/archive", self.root, apply=True)
        self.assertEqual(rows, [("hf://buckets/team/archive/run/checkpoints/0/model.pt",
                                 self.model.stat().st_size, backup.sha256(self.model), self.model)])
        self.assertEqual(self.sync.call_args.args[0][-3:], ["--ignore-existing", "--include",
                                                           "run/checkpoints/0/model.pt"])
        self.download.side_effect = lambda bucket, targets, **kwargs: targets[0][1].touch()
        with TemporaryDirectory() as tmp, self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            backup.backfill(files, "team/archive", Path(tmp), apply=True)
