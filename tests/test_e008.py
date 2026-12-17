"""E008: clip-level and run-level anti-collapse terms, the contrastive trainer's loss and the readout export."""

import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch
from omegaconf import OmegaConf

from eval.readouts import check_output, encode_split, load_encoder, readouts
from physics_jepa.model import get_model_and_loss_cnn
from physics_jepa.train import Trainer
from physics_jepa.train_jepa import JepaTrainer
from physics_jepa.train_contrastive import (LOGGED_TERMS, ContrastiveJepaTrainer, RunLevelProjector,
                                           parse_settings)
from physics_jepa.utils.hydra import compose
from regularizers.vicreg import VICReg
from regularizers.run_level import (ClipQueue, PooledQueueTerms, RunLevelTerms, info_nce, spatial_stats,
                                    std_cov_terms)

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "e008" / "contrastive-b64-seed1.yaml"


class ClipStatisticsTest(unittest.TestCase):
    def test_spatial_stats_are_channel_mean_then_std(self):
        maps = torch.randn(3, 5, 4, 4)
        stats = spatial_stats(maps)
        self.assertEqual(stats.shape, (3, 10))
        torch.testing.assert_close(stats[:, :5], maps.flatten(2).mean(-1))
        torch.testing.assert_close(stats[:, 5:], maps.flatten(2).std(-1, unbiased=False))

    def test_queue_keeps_newest_rows_without_gradient(self):
        queue = ClipQueue(3)
        first, second = torch.ones(2, 4, requires_grad=True), 2 * torch.ones(2, 4, requires_grad=True)
        queue.push(first)
        queue.push(second)
        self.assertEqual(queue.values.shape, (3, 4))
        self.assertFalse(queue.values.requires_grad)
        torch.testing.assert_close(queue.values[:, 0], torch.tensor([2.0, 2.0, 1.0]))


class PooledTermsTest(unittest.TestCase):
    def test_identical_clips_are_penalised_even_with_a_strong_spatial_pattern(self):
        # Every clip has the same map: positions vary, clip means do not. Per-position VICReg passes this; the pooled
        # variance hinge is at its maximum (std 0.01 from the epsilon, so relu(1 - 0.01) / 2 ≈ 0.495 per stream).
        pattern = 3 * torch.randn(1, 8, 6, 6)
        maps = pattern.repeat(32, 1, 1, 1)
        terms = PooledQueueTerms(std_weight=40, cov_weight=2, queue_size=0, accum_steps=1)
        out = terms(maps, maps)
        self.assertAlmostEqual(out["pooled_std_loss"].item(), 2 * 0.495, places=3)

    def test_queue_grows_only_in_training_and_scales_with_accumulation(self):
        maps = torch.randn(4, 8, 6, 6)
        with torch.no_grad():
            validation = PooledQueueTerms(40, 2, queue_size=60, accum_steps=16)
            validation(maps, maps)
        self.assertIsNone(validation.queues["pred"].values)
        one, sixteen = PooledQueueTerms(40, 2, 60, 1), PooledQueueTerms(40, 2, 60, 16)
        torch.testing.assert_close(sixteen(maps, maps)["total"], 16 * one(maps, maps)["total"])
        self.assertEqual(sixteen.queues["target"].values.shape, (4, 8))


class RunLevelTermsTest(unittest.TestCase):
    def test_info_nce_prefers_matching_pairs(self):
        torch.manual_seed(0)
        keys = torch.randn(8, 16)
        matched = info_nce(keys + 0.01 * torch.randn(8, 16), keys, None, temperature=0.1)
        shuffled = info_nce(keys[torch.randperm(8)], keys, None, temperature=0.1)
        self.assertLess(matched.item(), 0.05)
        self.assertGreater(shuffled.item(), 1.0)

    def test_queued_negatives_raise_the_loss(self):
        torch.manual_seed(0)
        queries = torch.randn(4, 16)
        keys = queries + 0.5 * torch.randn(4, 16)
        alone = info_nce(queries, keys, None, 0.1)
        crowded = info_nce(queries, keys, torch.cat([keys, queries]) + 0.2 * torch.randn(8, 16), 0.1)
        self.assertGreater(crowded.item(), alone.item())

    def test_total_is_weighted_sum_and_queues_follow_gradient_mode(self):
        context, target = torch.randn(4, 16), torch.randn(4, 16)
        terms = RunLevelTerms(contrastive_weight=10, temperature=0.1, queue_size=256, persistence_weight=0.2,
                              accum_steps=16)
        with torch.no_grad():
            out = terms(context, target)
        self.assertIsNone(terms.queues["target"].values)
        torch.testing.assert_close(out["total"], 10 * out["infonce_loss"] + 0.2 * out["persistence_loss"])
        terms(context.requires_grad_(), target)
        self.assertEqual(terms.queues["context"].values.shape, (4, 16))


    def test_persistence_equals_reference_vicreg_on_low_variance_pairs(self):
        # Nearly collapsed projections: the variance hinges are close to their maximum, 25 × (0.495 + 0.495).
        torch.manual_seed(0)
        context = 0.01 * torch.randn(32, 16)
        target = context + 0.01 * torch.randn(32, 16)
        terms = RunLevelTerms(contrastive_weight=3, temperature=0.1, queue_size=0, persistence_weight=0.2,
                              accum_steps=1)
        with torch.no_grad():
            persistence = terms(context, target)["persistence_loss"]
        reference = VICReg(sim_coeff=25, std_coeff=25, cov_coeff=1).feature_loss(context, target)[0]
        self.assertGreater(reference.item(), 24)
        torch.testing.assert_close(persistence, reference)

class SettingsTest(unittest.TestCase):
    def test_run_file_parses(self):
        settings = parse_settings(compose(str(CONFIG)))
        self.assertEqual(settings.seed, 1)
        self.assertEqual((settings.pooled.std_weight, settings.pooled.queue), (40.0, 60))
        self.assertEqual((settings.run_level.weight, settings.run_level.queue), (3.0, 256))

    def test_malformed_blocks_are_rejected(self):
        for change in ({"run_level": {"weight": 10}}, {"pooled": {"std_weight": True, "cov_weight": 2, "queue": 60}},
                       {"pooled": {"std_weight": 40, "cov_weight": -2, "queue": 60}},
                       {"pooled": {"std_weight": 40, "cov_weight": 2, "queue": 60.5}}, {"train": {"seed": None}},
                       {"smoke": {"train_batches": 0, "val_batches": 5}}, {"smoke": {"train_batches": 40}}):
            cfg = compose(str(CONFIG))
            OmegaConf.set_struct(cfg, False)
            for block, values in change.items():
                cfg[block] = OmegaConf.merge(cfg[block], values) if block == "train" else values
            with self.subTest(change=change), self.assertRaises(ValueError):
                parse_settings(cfg)


class TrainerLossTest(unittest.TestCase):
    def test_loss_is_reference_vicreg_plus_both_terms(self):
        torch.manual_seed(0)
        encoder, predictor, loss_fn = get_model_and_loss_cnn([4, 8, 8, 16, 16], [1, 1, 1, 1, 1], 16, in_chans=11,
                                                             sim_coeff=2, std_coeff=40, cov_coeff=2)
        projector = RunLevelProjector(32, 64, 32)
        trainer = object.__new__(ContrastiveJepaTrainer)  # only pred_fn's state; no data, GPU or tracking
        trainer.settings = parse_settings(compose(str(CONFIG)))
        trainer.pooled_terms = PooledQueueTerms(40, 2, 60, 16)
        trainer.run_level_terms = RunLevelTerms(10, 0.1, 256, 0.2, 16)
        batch = {"context": torch.randn(2, 11, 16, 32, 32), "target": torch.randn(2, 11, 16, 32, 32)}

        torch.manual_seed(1)  # the reference loss shuffles rows; the same seed replays its draw below
        prediction, loss = trainer.pred_fn(batch, [encoder, predictor, projector], loss_fn)
        torch.manual_seed(1)
        with torch.no_grad():
            context_map, target_map = encoder(batch["context"]), encoder(batch["target"])
            reference = loss_fn(predictor(context_map).unsqueeze(2), target_map.unsqueeze(2))["loss"]
        pooled = 16 * (40 * loss["pooled_std_loss"] + 2 * loss["pooled_cov_loss"])
        run_level = 10 * loss["infonce_loss"] + 0.2 * loss["persistence_loss"]
        torch.testing.assert_close(loss["loss"].detach(), reference + pooled + run_level)

        loss["loss"].backward()
        self.assertTrue(all(p.grad is not None for p in projector.parameters()))
        self.assertTrue(all(p.grad is not None for p in encoder.parameters()))
        self.assertEqual(prediction.shape, context_map.shape)
        self.assertEqual(trainer.run_level_terms.queues["target"].values.shape, (2, 32))


class TrainingLoopTest(unittest.TestCase):
    def test_extra_terms_are_registered_with_the_real_harness_tracker(self):
        """Runs ContrastiveJepaTrainer.training_loop against the real EvaluationHarness and training_run, with the
        reference epoch loop replaced by a probe. No data, GPU, network or evaluation."""
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, HF_BUCKET="tests/offline", HF_TOKEN="test", WANDB_API_KEY="test"))
        cfg = OmegaConf.create({
            "dataset": {"name": "active_matter"}, "model": {"loss": "vicreg"},
            "train": {"wandb": False, "std_coeff": 40, "probe_every": None, "collapse_every": "probes",
                      "batch_size": 4, "target_global_batch_size": 64, "num_epochs": 1},
            "out_path": str(root), "run_id": "e008-test", "results_path": None, "embeddings_bucket": None,
        })
        trainer = object.__new__(ContrastiveJepaTrainer)
        trainer.cfg, trainer.train_cfg, trainer.world_size, trainer.is_iterable_dataset = cfg, cfg.train, 1, True
        components = [torch.nn.Linear(2, 2), torch.nn.Linear(2, 2), torch.nn.Linear(2, 2)]
        optimizer = torch.optim.SGD([p for c in components for p in c.parameters()], lr=0.1)
        seen = {}

        def epoch_loop(self, model_components, loss_fn, optimizer, run_name, *, harness):
            seen["names"] = dict(harness.tracker.names)
            seen["components"] = len(model_components)

        with patch.object(Trainer, "training_loop", epoch_loop):
            trainer.training_loop(components, None, optimizer, "e008-test")
        self.assertTrue(set(LOGGED_TERMS) <= set(seen["names"]))
        self.assertEqual(seen["components"], 3)


class SmokeRunTest(unittest.TestCase):
    def test_smoke_block_runs_exactly_the_requested_batches(self):
        """Builds the trainer through its own __init__ with smoke.train_batches=40 and smoke.val_batches=5, then runs
        the reference epoch loop and validation over 100-batch loaders. Data loading and the model step are stubbed;
        the loop and the batch limits are the real ones."""
        cfg = compose(str(CONFIG), ["+smoke.train_batches=40", "+smoke.val_batches=5", "train.num_epochs=1",
                                    "train.wandb=false"])
        OmegaConf.set_struct(cfg, False)
        cfg.dry_run = True

        def load_without_data(self, cfg, stage="train"):
            self.cfg, self.train_cfg, self.rank, self.world_size = cfg, cfg[stage], 0, 1
            items = [{"context": torch.zeros(1)}] * 100
            self.train_loader = torch.utils.data.DataLoader(items, batch_size=1)
            self.val_loader = torch.utils.data.DataLoader(items, batch_size=1)
            self.is_iterable_dataset = False

        with patch.object(JepaTrainer, "__init__", load_without_data):
            trainer = ContrastiveJepaTrainer(cfg, parse_settings(cfg))
        weight = torch.nn.Parameter(torch.ones(()))
        counts = {"train": 0, "val": 0}

        def step(batch, model_components, loss_fn, device, log=False):
            counts["train" if torch.is_grad_enabled() else "val"] += 1
            return torch.zeros(1), {"loss": weight * 1.0}

        trainer.step = step
        self.assertEqual((len(trainer.train_loader), len(trainer.val_loader)), (40, 5))
        Trainer.training_loop(trainer, [torch.nn.Linear(1, 1)], None, torch.optim.SGD([weight], lr=0.0), "e008-test")
        self.assertEqual(counts, {"train": 40, "val": 5})

class ReadoutExportTest(unittest.TestCase):
    class Dataset(torch.utils.data.Dataset):
        """Two trajectories of 81 frames; each item a 16-frame context and the next 16 frames."""

        def __init__(self):
            self.index = [(name, 0, t0) for name in ("a.hdf5", "b.hdf5") for t0 in range(81 - 32 + 1)]

        def __len__(self):
            return len(self.index)

        def __getitem__(self, i):
            generator = torch.Generator().manual_seed(i)
            return {"context": torch.randn(11, 16, 8, 8, generator=generator),
                    "target": torch.randn(11, 16, 8, 8, generator=generator)}

    def test_windows_match_the_scorer_and_long_windows_average_both_clips(self):
        dataset = self.Dataset()
        windows_32 = {f"{name}:0:{t0}" for name in ("a.hdf5", "b.hdf5") for t0 in range(81 - 64 + 1)}
        encoder = torch.nn.Conv3d(11, 4, 1).eval()
        encode = lambda clip: encoder(clip).mean(2)
        out = encode_split(encode, dataset, windows_32, torch.device("cpu"), batch_size=7, workers=0)
        self.assertEqual(len(out["ids_16"]), 100)
        self.assertEqual(set(out["ids_32"]), windows_32)
        self.assertEqual(out[(16, "stats")].shape, (100, 8))
        row_16, row_32 = out["ids_16"].index("b.hdf5:0:5"), out["ids_32"].index("b.hdf5:0:5")
        item = dataset[row_16]
        with torch.no_grad():
            first, second = readouts(encode(item["context"][None])), readouts(encode(item["target"][None]))
        np.testing.assert_allclose(out[(32, "stats")][row_32], ((first["stats"] + second["stats"]) / 2)[0].numpy(),
                                   atol=1e-5)

    def test_output_checks_reject_duplicates_bad_shapes_and_nan(self):
        expected = {f"a.hdf5:0:{t0}": (0.0, 1.0) for t0 in range(5)}
        ids = list(expected)
        check_output("val", ids, np.zeros((5, 8)), expected)
        for bad_ids, features in ((ids + ids[:1], np.zeros((6, 8))), (ids, np.zeros((4, 8))),
                                  (ids, np.full((5, 8), np.nan)), (ids, np.zeros((5, 2048)))):
            with self.subTest(rows=len(bad_ids), shape=features.shape), self.assertRaises(ValueError):
                check_output("val", bad_ids, features, expected)

    def test_loads_every_checkpoint_format(self):
        torch.manual_seed(0)
        config = {"dataset": {"num_frames": 16, "num_chans": 11},
                  "model": {"dims": [4, 8, 8, 16, 16], "num_res_blocks": [1, 1, 1, 1, 1]}}
        encoder, _, _ = get_model_and_loss_cnn(config["model"]["dims"], config["model"]["num_res_blocks"], 16, in_chans=11)
        root = Path(self.enterContext(TemporaryDirectory()))
        snapshot, epochs = root / "snapshot", root / "run"
        snapshot.mkdir(), epochs.mkdir()
        for folder, name in ((snapshot, "ConvEncoder.pth"), (epochs, "ConvEncoder_1.pth")):
            torch.save(encoder.state_dict(), folder / name)
            OmegaConf.save(OmegaConf.create(config), folder / "config.yaml")
        torch.save({"models": [encoder.state_dict()], "config": config}, root / "restart.pt")
        clip = torch.randn(1, 11, 16, 32, 32)
        with torch.no_grad():
            expected = encoder(clip)
            for checkpoint in (snapshot, epochs / "ConvEncoder_1.pth", root / "restart.pt"):
                loaded, _ = load_encoder(checkpoint, torch.device("cpu"))
                torch.testing.assert_close(loaded(clip), expected, msg=str(checkpoint))

if __name__ == "__main__":
    unittest.main()
