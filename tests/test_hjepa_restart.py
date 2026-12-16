"""Exercise both H-JEPA restart paths with the real CPU reader and training loop."""

from copy import deepcopy
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import h5py
import numpy as np
import torch

from physics_hjepa.check_restart import check_restart
from physics_hjepa.trace import matched_updates
from physics_jepa.utils.hydra import compose


class RestartTests(unittest.TestCase):
    def test_serial_and_four_worker_replay(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, THE_WELL_DATA_DIR=str(root), WANDB_MODE="disabled",
                                     WANDB_API_KEY="test-key", HF_TOKEN="test-token", HF_BUCKET="tests/archives"))
        folder = root / "active_matter/data/train"
        folder.mkdir(parents=True)
        # Exactly five updates leave no extra prefetched batches at shutdown.
        rng = np.random.default_rng(42)
        for i in range(2):
            with h5py.File(folder / f"{i}.h5", "w") as shard:
                shard["t0_fields/x"] = rng.standard_normal((1, 51, 20, 20), dtype="f")
                shard["scalars/alpha"] = float(i)
                shard["scalars/zeta"] = 0.0
        config = Path(__file__).resolve().parents[1] / "configs/train_hjepa_e003.yaml"
        cfg = compose(str(config), [
            "train.device=cpu", "train.required_gpu=null", "train.expected_windows=null",
            "dataset.num_chans=1", "dataset.resolution=16",
            "model.dims=[2,4,4,8]", "model.num_res_blocks=[1,1,1,1]",
        ])
        output = root / "diagnostic"
        report = check_restart(cfg, output)
        self.assertEqual(list(output.iterdir()), [output / "restart.json"])
        self.assertEqual(json.loads((output / "restart.json").read_text()), report)
        self.assertEqual(cfg.train.restart_every, 50)
        self.assertTrue(cfg.train.wandb)
        self.assertEqual(report["serial_workers_max_abs_loss_delta"], 0)
        self.assertEqual(matched_updates(report["serial"]["original"], report["original"]), 0)

        for workers, case in ((0, report["serial"]), (4, report)):
            with self.subTest(workers=workers):
                self.assertEqual(case["checkpoint_step"], 3)
                self.assertEqual(case["max_abs_loss_delta"], 0)
                self.assertEqual([row["step"] for row in case["original"]], [1, 2, 3, 4, 5])
                self.assertEqual([row["step"] for row in case["replay"]], [4, 5])
                self.assertEqual(matched_updates(case["original"][3:], case["replay"]), 0)
                for leg in ("original", "replay"):
                    readers = {tuple(reader) for row in case[leg] for reader in row["readers"]}
                    if workers:
                        self.assertEqual({worker for worker, _ in readers}, set(range(4)))
                        pids = {pid for _, pid in readers}
                        self.assertEqual(len(pids), 4)
                        self.assertNotIn(os.getpid(), pids)
                    else:
                        self.assertEqual(readers, {(-1, os.getpid())})
                    for row in case[leg]:
                        self.assertEqual(len(row["input_sha256"]), 4)
                        for hashes in row["input_sha256"]:
                            self.assertEqual(set(hashes), {"context", "target"})
                            for digest in hashes.values():
                                self.assertRegex(digest, r"^[0-9a-f]{64}$")

        for field in ("windows", "crops", "train/lr", "input_sha256"):
            with self.subTest(changed=field):
                wrong = deepcopy(report["replay"])
                wrong[0][field] = None
                with self.assertRaisesRegex(ValueError, field):
                    matched_updates(report["original"][3:], wrong)
