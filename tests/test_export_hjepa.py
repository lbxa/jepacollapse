"""Exercise the Burst export path without training, GPU allocation or CPU inference."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import h5py
import numpy as np
from omegaconf import OmegaConf
import torch

from physics_hjepa.course_evaluation import export_embeddings, score_file
from physics_hjepa.export_hjepa import cache_key, load_epoch, main


class ExportTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.scratch = Path(temp.name)
        self.run = self.scratch / "checkpoints/active_matter_hjepa/lucas/hjepa-l2-s4-seed1/job-42"
        self.run.mkdir(parents=True)
        self.config = dict(experiment="hjepa-l2-s4", dataset=dict(resolution=224),
                           model=dict(prediction_mode="adjacent"),
                           train=dict(seed=1, restart_path=str(self.run / "restart.pt")))
        self.key = "levels.0.encoder.weight"
        torch.save(dict(config=self.config, next_epoch=3, models=[{self.key: torch.ones(1)}]),
                   self.run / "restart.pt")

    def test_numbered_weights_and_atomic_restart(self):
        saved = self.run / "training_time"
        saved.mkdir()
        OmegaConf.save(OmegaConf.create(self.config), saved / "config.yaml")
        torch.save({self.key: torch.zeros(1)}, saved / "HierarchicalJEPA_1.pth")
        _, latest, current = load_epoch(self.run)
        _, pinned, previous = load_epoch(self.run, 2)
        self.assertEqual((latest, pinned), (3, 2))
        self.assertNotEqual(cache_key(current, self.scratch), cache_key(previous, self.scratch))
        for missing in (1, 4):
            with self.assertRaises(ValueError):
                load_epoch(self.run, missing)

    @patch("torch.cuda.is_available", return_value=False)
    def test_no_cpu_fallback(self, _):
        with self.assertRaisesRegex(RuntimeError, "CUDA"):
            main(["42", "--data", str(self.scratch), "--scratch", str(self.scratch)])

    def test_interrupted_export_reuses_completed_shards_and_passes_scorer(self):
        for split in ("train", "valid", "test"):
            folder = self.scratch / "data" / split
            folder.mkdir(parents=True)
            for i in range(2):
                with h5py.File(folder / f"{split}{i}.h5", "w") as file:
                    file["t0_fields/field"] = np.zeros((1, 81, 1, 1))
                    file["scalars/alpha"], file["scalars/zeta"] = -i, 2 * i
        encoder = Mock(frames=16)
        cache = self.scratch / "shards"
        path = self.scratch / "model.npz"
        encoder.trajectory.side_effect = [np.zeros((50, 2)), InterruptedError()]
        with self.assertRaises(InterruptedError):
            export_embeddings(encoder, self.scratch, path, shard_cache=cache)
        self.assertFalse(path.exists())
        encoder.trajectory.reset_mock()
        encoder.trajectory.side_effect = [np.full((50, 2), i % 2) for i in range(1, 6)]
        export_embeddings(encoder, self.scratch, path, shard_cache=cache)
        self.assertEqual(encoder.trajectory.call_count, 5)
        with np.load(path, allow_pickle=False) as result:
            self.assertEqual(result["ids_val"][-1], "valid1.h5:0:49")
            np.testing.assert_array_equal(result["X_train"][:, 0], np.repeat([0, 1], 50))
        score_file(path, self.scratch)
