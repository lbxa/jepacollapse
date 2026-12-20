"""Run both frozen encoders and the supplied probes on the same synthetic windows."""

from contextlib import ExitStack
import csv
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import call, patch
from uuid import uuid4

import h5py
from huggingface_hub import batch_bucket_files, download_bucket_files
import numpy as np
from omegaconf import OmegaConf
import torch

from eval import score
from eval.embeddings import untrained_scores, write_embeddings
from eval.environment import check_training_environment, require_environment
from eval.harness import EvaluationHarness, log_test
from eval.tracking import TrainingMetrics
from physics_hjepa.export_embeddings import encode, encode_batches, export as export_hjepa
from physics_hjepa.hjepa import FrameEncoder, HierarchicalJEPA
from physics_hjepa.run import run as run_file
from physics_hjepa.run_config import RunConfig, load_run
from physics_hjepa.train_hjepa import train
from physics_jepa.data import get_dataset
from physics_jepa.export_embeddings import export as export_jepa
from physics_jepa.model import get_model_and_loss_cnn
from physics_jepa.train_jepa import JepaTrainer
from physics_jepa.utils.hydra import compose
from physics_jepa.utils.model_utils import ConvEncoder


class EmbeddingTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)
        self.run_dir = Path(self.enterContext(TemporaryDirectory()))
        # Keep regular tests offline even when the checkout has a real token.
        self.enterContext(patch.dict(os.environ, THE_WELL_DATA_DIR=str(self.run_dir), WANDB_MODE="disabled"))
        self.offline = self.enterContext(ExitStack())
        self.offline.enter_context(patch.dict(os.environ, HF_TOKEN="test-token", HF_BUCKET="tests/archives",
                                              WANDB_API_KEY="test-key"))
        self.offline.enter_context(patch("eval.environment.HF_HUB_OFFLINE", True))
        self.root = self.run_dir / "active_matter"

    def prepare_data(self, frames):
        rng = np.random.default_rng(42)
        for split in score.FOLDERS.values():
            folder = self.root / "data" / split
            folder.mkdir(parents=True, exist_ok=True)
            # Two train shards with 25 windows each cover the largest kNN setting.
            steps = 2 * frames + (24 if split == "train" else 1)
            for i in range(2):
                with h5py.File(folder / f"{i}.h5", "w") as shard:
                    shard["t0_fields/x"] = rng.normal(size=(1, steps, 16, 16)).astype("f")
                    shard["scalars/alpha"] = float(i)
                    shard["scalars/zeta"] = float(1 - i)
        with h5py.File(self.root / "data/valid/0.h5") as shard:
            self.context = torch.from_numpy(shard["t0_fields/x"][:, :frames]).unsqueeze(1)

    def config(self, name, *overrides, frames=None):
        if frames is None:
            frames = 8 if name == "train_activematter_hjepa.yaml" else 4
        self.prepare_data(frames)
        config = Path(__file__).resolve().parents[1] / "configs" / name
        return compose(str(config), [
            f"dataset.num_frames={frames}", "dataset.num_chans=1", "dataset.resolution=16", "dataset.offset=8",
            "model.dims=[2,4,4,8]", "model.num_res_blocks=[1,1,1,1]", "train.batch_size=4",
            f"out_path={self.run_dir}", f"results_path={self.run_dir / 'results.tsv'}", *overrides,
        ])

    def check_export(self, export, checkpoint, encoder_type, expected):
        forward = encoder_type.forward

        def frozen_forward(encoder, inputs):
            self.assertFalse(encoder.training)
            self.assertFalse(torch.is_grad_enabled())
            self.assertFalse(any(p.requires_grad for p in encoder.parameters()))
            return forward(encoder, inputs)

        with patch.object(encoder_type, "forward", frozen_forward):
            path = export(checkpoint, "cpu")
        self.assertEqual(path, self.run_dir / "embeddings.npz")
        with np.load(path) as arrays:
            self.assertEqual(arrays["X_train"].shape, (50, expected.size(1)))
            self.assertEqual(arrays["ids_val"][0], "0.h5:0:0")
            torch.testing.assert_close(torch.from_numpy(arrays["X_val"][:1]), expected)
        shape, linear, knn = score.score(path, self.root)
        with np.load(path) as arrays:
            baseline = untrained_scores({k: arrays[k] for k in arrays if not k.endswith("_test")})
        self.assertEqual((baseline["linear_lambda"], baseline["knn_k"]), (linear[0], knn[0]))
        self.assertAlmostEqual(baseline["linear_mse"], linear[1].mean())
        self.assertAlmostEqual(baseline["knn_mse"], knn[1].mean())
        self.assertEqual(baseline["knn_mse"], min(baseline[f"knn_mse_k{k}"] for k in score.NEIGHBOURS))
        self.assertEqual(shape, (self.context.size(2), expected.size(1)))
        for _, mse in (linear, knn):
            self.assertTrue(np.isfinite(mse).all())

    def test_jepa_encoder_checkpoint(self):
        cfg = self.config("train_activematter_small.yaml")
        OmegaConf.save(cfg, self.run_dir / "config.yaml")
        encoder, _, _ = get_model_and_loss_cnn(
            cfg.model.dims, cfg.model.num_res_blocks, num_frames=cfg.dataset.num_frames,
            in_chans=cfg.dataset.num_chans,
        )
        encoder.eval()
        with torch.no_grad():
            expected = encoder(self.context).mean(dim=(2, 3))
        checkpoint = self.run_dir / "ConvEncoder_0.pth"
        for prefix in ("", "module."):
            with self.subTest(prefix=prefix):
                torch.save(encoder.state_dict(prefix=prefix), checkpoint)
                self.check_export(export_jepa, checkpoint, ConvEncoder, expected)

    def test_hjepa_train_export_and_score(self):
        cfg = self.config("train_activematter_hjepa.yaml", "train.device=cpu", "train.num_epochs=1",
                          "train.warmup_epochs=0", "train.probe_every=1", "train.collapse_every=1")
        train(cfg)
        output = self.check_result("hjepa", steps=1)
        self.check_diagnostics(output, levels=2)
        checkpoint = self.run_dir / "model.pt"
        model = HierarchicalJEPA(cfg).eval()
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["model"])
        with torch.no_grad():
            lower, upper = model.encode(self.context)
            other = model.levels[1].encode(lower[:, 1:])
            expected = torch.stack((upper, other), dim=2).flatten(1)
            self.assertEqual(expected.shape, (1, 32))
        self.check_export(export_hjepa, checkpoint, FrameEncoder, expected)

    @torch.inference_mode()
    def test_hjepa_full_width_readout_passes_both_probes(self):
        cfg = self.config("train_activematter_hjepa.yaml", "dataset.resolution=224",
                          "model.dims=[2,4,4,8,8]", "model.num_res_blocks=[1,1,1,1,1]", frames=16)
        model = HierarchicalJEPA(cfg).eval()
        dataset = get_dataset("active_matter", 16, split="val", resolution=224, offset=1)
        lower = model.encode(dataset[0]["context"].unsqueeze(0))[0]
        expected = model.levels[1].encode_frames(lower).flatten(1)
        self.assertEqual(expected.shape, (1, score.MAX_DIM))
        checkpoint = self.run_dir / "model.pt"
        torch.save({"config": OmegaConf.to_container(cfg, resolve=True), "model": model.state_dict()}, checkpoint)
        self.check_export(export_hjepa, checkpoint, FrameEncoder, expected)

    def test_screening_runs_share_the_final_probe_and_all_diagnostics(self):
        for name, architecture in (("small", "jepa"), ("hjepa", "hjepa")):
            cfg = self.config(f"train_activematter_{name}.yaml")
            model = torch.nn.Linear(1, 1)
            optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
            for interval, expected in ((None, [5]), (2, [2, 4, 5]), (5, [5])):
                with self.subTest(model=name, probe_every=interval):
                    cfg.train.probe_every = interval
                    harness = EvaluationHarness(cfg, architecture, model)
                    events = []

                    def record(event):
                        events.append((harness.steps, event.probes, event.diagnostics))

                    with patch.object(harness, "_evaluate_checkpoint", record), harness.training(optimizer):
                        for _ in range(5):
                            optimizer.step()
                    self.assertEqual(events, [(step, True, True) for step in [0, *expected]])

    def test_untrained_evaluation_skips_test_and_never_selects_a_checkpoint(self):
        cfg = self.config("train_activematter_hjepa.yaml", "train.collapse_every=null")
        model = HierarchicalJEPA(cfg)
        optimizer = torch.optim.SGD(model.parameters(), lr=.1)
        harness = EvaluationHarness(cfg, "hjepa", model)
        state = torch.get_rng_state()
        with patch("eval.embeddings.get_dataset", wraps=get_dataset) as dataset, harness.training(optimizer):
            self.assertEqual(harness.steps, 0)
            self.assertEqual([c.kwargs["split"] for c in dataset.call_args_list], ["train", "val"])
            self.assertEqual(harness.best, {})
            self.assertFalse((harness.output / "embeddings.npz").exists())
            self.assertTrue(torch.equal(state, torch.get_rng_state()))
            self.assertEqual(harness.untrained, harness.state_dict()["untrained"])
            self.assertIn("knn_mse_k50", harness.untrained)
            optimizer.step()
        self.assertAlmostEqual(harness.best["linear_mse"], harness.untrained["linear_mse"])

    def test_hjepa_crops_do_not_change_the_next_epoch_shuffle(self):
        cfg = self.config("train_activematter_hjepa.yaml", "train.device=cpu", "results_path=null")
        orders = {}

        def observe_epochs(cfg, model, loader, *args):
            orders[model.prediction_mode] = []
            for _ in range(2):
                for batch in loader:
                    orders[model.prediction_mode].append(batch["context"])
                    model(torch.cat((batch["context"], batch["target"]), dim=2))

        with patch("physics_hjepa.train_hjepa._train_epochs", side_effect=observe_epochs):
            for mode in ("teacher_forced", "sliding"):
                cfg.model.prediction_mode = mode
                train(cfg)
        torch.testing.assert_close(orders["teacher_forced"], orders["sliding"], rtol=0, atol=0)

    def test_hjepa_config_enables_trace_in_the_normal_trainer(self):
        cfg = self.config("train_hjepa_e003.yaml", "train.device=cpu", "train.required_gpu=null",
                          "train.num_workers=0", "train.prefetch_factor=null", "train.expected_windows=8",
                          "train.batch_size=2", "train.num_epochs=1", "train.warmup_epochs=0",
                          "results_path=null", "+run_id=trace-test", frames=16)
        train(cfg)
        launch = json.loads((self.run_dir / "launch.json").read_text())
        self.assertEqual(launch["config"]["run_id"], "trace-test")
        self.assertEqual(launch["config"]["train"]["num_workers"], 0)
        updates = self.run_dir / "updates.jsonl"
        row = json.loads(updates.read_text())
        self.assertEqual(row["step"], 1)
        self.assertEqual(row["readers"], [[-1, os.getpid()]] * 4)
        self.assertEqual(len(row["input_sha256"]), 4)
        self.assertTrue(np.isfinite(row["train/loss"]))
        cfg.train.seed += 1
        with self.assertRaisesRegex(ValueError, "configuration changed"):
            train(cfg)
        self.assertEqual(json.loads(updates.read_text()), row)

    def test_e004_e005_paired_training_and_five_diagnostic_passes(self):
        # Four updates preserve the five checks and partial final batches for both seeds.
        self.prepare_data(frames=16)
        directory = Path(__file__).resolve().parents[1] / "configs/e004_e005"
        orders = {}
        run_ids = set()
        for path in sorted(directory.glob("*.yaml")):
            data = load_run(path).model_dump(mode="json")
            data["train"].update(device="cpu", required_gpu=None, num_workers=0, prefetch_factor=None,
                                 expected_windows=14, collapse_every=1, wandb=False)
            data["dataset"].update(num_chans=1, resolution=16, offset=4)
            data["model"].update(dims=[2, 4, 4, 8], num_res_blocks=[1, 1, 1, 1])
            cfg = RunConfig.model_validate(data)
            run_file(cfg, self.run_dir, "smoke", check_config=False)
            seed = cfg.train.seed
            out = self.run_dir / f"seed{seed}" / cfg.experiment
            self.assertTrue((out / "restart.pt").is_file())
            recorded = json.loads((out / "launch.json").read_text())["config"]
            self.assertEqual({k: recorded[k] for k in data}, data)
            self.assertEqual(torch.load(out / "model.pt", weights_only=True)["config"], recorded)
            with (out / "results.tsv").open() as stream:
                row, = csv.DictReader(stream, delimiter="\t")
            self.assertEqual((row["seed"], row["steps"], row["status"]), (str(seed), "4", "completed"))
            self.assertNotIn(row["run_id"], run_ids)
            run_ids.add(row["run_id"])
            updates = list(map(json.loads, (out / "updates.jsonl").read_text().splitlines()))
            order = [update["windows"] for update in updates]
            self.assertEqual([len(batch) for batch in order], [8, 6, 8, 6])
            self.assertEqual(orders.setdefault(seed, order), order)
            probes = out / "probes" / row["run_id"]
            events = list(map(json.loads, (probes / "evaluations.jsonl").read_text().splitlines()))
            self.assertEqual([row["train/step"] for row in events], list(range(5)))
            self.assertEqual([row["train/step"] for row in events if "val/linear_mse" in row], [4])
            self.assertIn("val/knn_mse", events[-1])
            with np.load(probes / "embeddings.npz") as final:
                for step, event in enumerate(events):
                    self.assertTrue((probes / "checkpoints" / str(step) / "model.pt").is_file())
                    with np.load(probes / f"collapse_{step}.npz") as arrays:
                        np.testing.assert_array_equal(arrays["ids_val"], final["ids_val"])
                        for level in range(1, len(cfg.model.levels) + 1):
                            self.assertEqual(arrays[f"level_{level}/scores"].shape, (4, 3))
                            for key in ("rms_std", "covariance_rank", "temporal_effective_rank",
                                        "prediction_mse", "persistence_mse"):
                                self.assertTrue(np.isfinite(event[f"collapse/level_{level}_{key}"]))
        self.assertEqual(len(run_ids), 8)
        self.assertNotEqual(orders[1], orders[2])

    def test_e010_probes_each_level_at_initialization_and_every_checkpoint(self):
        self.prepare_data(frames=16)
        directory = Path(__file__).resolve().parents[1] / "configs/e010"
        for name in ("0-single-3-seed3.yaml", "1-3-3-seed3.yaml"):
            # Four small CPU updates retain the five evaluation passes of the real schedule.
            data = load_run(directory / name).model_dump(mode="json")
            data["train"].update(device="cpu", required_gpu=None, num_workers=0, prefetch_factor=None,
                                 expected_windows=14, probe_every=1, wandb=False)
            data["dataset"].update(num_chans=1, resolution=16, offset=4)
            data["model"].update(dims=[2, 4, 4, 8], num_res_blocks=[1, 1, 1, 1])
            cfg = RunConfig.model_validate(data)
            depth = len(cfg.model.levels)
            with patch("eval.embeddings.get_dataset", wraps=get_dataset) as dataset:
                run_file(cfg, self.run_dir, "smoke", check_config=False)
            self.assertEqual([c.kwargs["split"] for c in dataset.call_args_list],
                             ["train", "val"] + ["train", "val", "test"] * 4)
            out = self.run_dir / "seed3" / cfg.experiment
            probes = out / "probes" / f"smoke-seed3-{cfg.experiment}"
            events = list(map(json.loads, (probes / "evaluations.jsonl").read_text().splitlines()))
            self.assertEqual([e["train/step"] for e in events], list(range(5)))
            self.assertNotIn("selection/eligible", events[0])
            for step, event in enumerate(events):
                self.assertTrue((probes / "checkpoints" / str(step) / "model.pt").is_file())
                prefix = "val" if step else "untrained"
                for level in range(1, depth + 1):
                    key = f"{prefix}/level_{level}_"
                    for target in ("alpha", "zeta"):
                        for probe in ("linear", "knn", "constant"):
                            field = f"{probe}_mse_{target}"
                            self.assertTrue(np.isfinite(event[key + field]))
                            ref = f"untrained/level_{level}_{field}"
                            self.assertEqual(event[ref], events[0][ref])
                            if level == depth and probe != "constant":
                                self.assertEqual(event[key + field], event[f"{prefix}/{field}"])
                        k = event[key + "knn_k"]
                        self.assertEqual(event[key + f"knn_mse_{target}"], event[key + f"knn_mse_k{k}_{target}"])
                    for field in ("rms_std", "covariance_rank", "temporal_variance_ratio", "temporal_delta_rms"):
                        self.assertTrue(np.isfinite(event[f"collapse/level_{level}_{field}"]))
            best = min((e for e in events[1:] if e["selection/eligible"]),
                       key=lambda e: e[f"val/level_{depth}_mean_mse"])
            # Independently export each selected grid as the final layer and use the official scorer.
            model = HierarchicalJEPA(cfg)
            model.load_state_dict(torch.load(probes / "model.pt", weights_only=True)["model"])
            for level in range(1, depth + 1):
                if level == depth:
                    path = probes / "embeddings.npz"
                else:
                    single = cfg.model_copy(update={"model": cfg.model.model_copy(update={
                        "levels": cfg.model.levels[:level],
                    })})
                    path = write_embeddings(model, single, encode_batches, "cpu", self.run_dir / "lower.npz")
                _, linear, knn = score.score(path, self.root)
                for probe, (setting, errors) in (("linear", linear), ("knn", knn)):
                    key = f"val/level_{level}_"
                    self.assertEqual(best[key + ("knn_k" if probe == "knn" else "linear_lambda")], setting)
                    for target, error in zip(("alpha", "zeta"), errors, strict=True):
                        self.assertAlmostEqual(best[key + f"{probe}_mse_{target}"], error)

    def test_e011_paired_training_and_identity_export(self):
        self.prepare_data(frames=16)
        directory = Path(__file__).resolve().parents[1] / "configs/e011"
        reference = {}
        for path in sorted(directory.glob("*-seed6.yaml")):
            data = load_run(path).model_dump(mode="json")
            data["train"].update(device="cpu", required_gpu=None, num_workers=0, prefetch_factor=None,
                                 expected_windows=14, probe_every=1, wandb=False)
            data["dataset"].update(num_chans=1, resolution=16, offset=4)
            data["model"].update(dims=[2, 4, 4, 8], num_res_blocks=[1, 1, 1, 1])
            cfg = RunConfig.model_validate(data)
            run_file(cfg, self.run_dir, "smoke", check_config=False)
            out = self.run_dir / "seed6" / cfg.experiment
            updates = [json.loads(line) for line in (out / "updates.jsonl").read_text().splitlines()]
            self.assertEqual(len(updates), 4)
            for i, update in enumerate(updates):
                for key in ("windows", "input_sha256", "train/lr"):
                    self.assertEqual(update[key], reference.setdefault((i, key), update[key]))
                for level, starts in enumerate(zip(*update["crops"], strict=True)):
                    self.assertEqual(starts, reference.setdefault((i, level), starts))
            probes = out / "probes" / f"smoke-seed6-{cfg.experiment}"
            events = [json.loads(line) for line in (probes / "evaluations.jsonl").read_text().splitlines()]
            self.assertEqual([event["train/step"] for event in events], list(range(5)))
            for i, event in enumerate(events):
                prefix = "val" if i else "untrained"
                for probe in ("linear", "knn"):
                    score = event[f"{prefix}/level_1_{probe}_mse"]
                    if cfg.experiment in ("single", "stop"):
                        self.assertEqual(score, reference.setdefault((i, probe), score))
                    if cfg.model.levels[-1].encoder == "identity":
                        self.assertEqual(score, event[f"{prefix}/level_2_{probe}_mse"])
            state = torch.load(out / "model.pt", map_location="cpu", weights_only=True)
            restored = HierarchicalJEPA(OmegaConf.create(state["config"]))
            restored.load_state_dict(state["model"])

    def test_hjepa_restart_replays_partial_accumulation_and_preserves_training(self):
        cfg = self.config("train_hjepa_rapid.yaml", "train.device=cpu", "dataset.offset=1",
                          "train.accumulation=5", "+train.restart_every=1", "+run_id=reference", frames=16)
        # Twelve batches per epoch, including a short final update.
        cfg.out_path = str(self.run_dir / "reference")
        train(cfg)
        reference = torch.load(Path(cfg.out_path) / "restart.pt", weights_only=True)
        cfg.out_path, cfg.run_id = str(self.run_dir), "recovered"
        forward = HierarchicalJEPA.forward
        calls = 0

        def interrupt(model, video):
            nonlocal calls
            calls += 1
            if calls == 7:
                raise KeyboardInterrupt
            return forward(model, video)

        with patch.object(HierarchicalJEPA, "forward", interrupt), self.assertRaises(KeyboardInterrupt):
            train(cfg)
        restart = self.run_dir / "restart.pt"
        self.assertEqual(torch.load(restart, weights_only=True)["evaluation"]["steps"], 1)
        cfg.train.seed += 1
        with self.assertRaisesRegex(ValueError, "Configuration or training windows changed"):
            train(cfg)
        cfg.train.seed -= 1
        train(cfg)
        recovered = torch.load(restart, weights_only=True)
        for key in ("model", "optimizer", "scheduler", "shuffle", "cpu_rng"):
            torch.testing.assert_close(recovered[key], reference[key], rtol=0, atol=0)
        with (self.run_dir / "results.tsv").open() as file:
            baseline, stopped, resumed = csv.DictReader(file, delimiter="\t")
        self.assertEqual((stopped["status"], stopped["steps"]), ("stopped", "1"))
        self.assertEqual((resumed["run_id"], resumed["steps"]), ("recovered", "6"))
        self.assertEqual(resumed["status"], "completed")
        for key in ("linear_mse", "knn_mse", "covariance_rank", "rms_std"):
            self.assertEqual(resumed[key], baseline[key])

    def test_hjepa_restart_after_final_probe_failure_only_retries_evaluation(self):
        cfg = self.config("train_hjepa_rapid.yaml", "train.device=cpu", "+train.restart_every=50", frames=16)
        with patch("eval.harness.validation_scores", side_effect=RuntimeError("probe failed")):
            with self.assertRaisesRegex(RuntimeError, "probe failed"):
                train(cfg)
        with patch.object(HierarchicalJEPA, "forward", side_effect=AssertionError("retrained")):
            train(cfg)
        with patch("physics_hjepa.train_hjepa.training_run", side_effect=AssertionError("already finished")):
            train(cfg)
        with (self.run_dir / "results.tsv").open() as file:
            failed, recovered = csv.DictReader(file, delimiter="\t")
        self.assertEqual((failed["status"], recovered["status"]), ("failed", "completed"))
        self.assertEqual(failed["run_id"], recovered["run_id"])
        self.assertEqual(failed["steps"], recovered["steps"])
        self.assertGreater(float(recovered["wall_minutes"]), float(failed["wall_minutes"]))
        output = self.run_dir / "probes" / recovered["run_id"]
        self.assertTrue((output / "embeddings.npz").is_file())
        initial, final = map(json.loads, (output / "evaluations.jsonl").read_text().splitlines())
        self.assertEqual(initial["train/step"], 0)
        self.assertEqual(initial["untrained/mean_mse"], final["untrained/mean_mse"])

    def test_default_final_evaluation_records_cost_and_preserves_all_metrics(self):
        cfg = self.config("train_activematter_hjepa.yaml", "train.device=cpu", "train.num_epochs=1",
                          "train.warmup_epochs=0", "model.prediction_mode=sliding")
        with patch("eval.artifacts.batch_bucket_files") as upload:
            train(cfg)
        upload.assert_not_called()
        output = self.check_result("hjepa", steps=1)
        initial, row = map(json.loads, (output / "evaluations.jsonl").read_text().splitlines())
        self.assertEqual(initial["train/step"], 0)
        self.assertTrue((output / "checkpoints/0/model.pt").is_file())
        self.assertTrue((output / "collapse_0.npz").is_file())
        self.assertEqual(row["train/step"], 1)
        self.assertGreater(row["compute/eval_seconds"], 0)
        self.assertTrue(0 < row["compute/eval_fraction"] <= 1)
        self.assertEqual(sum(k.startswith("val/") for k in row), 8)
        self.assertEqual(sum(k.startswith("collapse/") for k in row), 52)
        self.assertTrue((output / "collapse_1.npz").is_file())

    def test_selected_checkpoint_on_storage_without_hard_links(self):
        cfg = self.config("train_activematter_hjepa.yaml", "train.device=cpu", "train.num_epochs=1",
                          "train.warmup_epochs=0")
        with patch.object(Path, "hardlink_to", side_effect=OSError("unsupported")):
            train(cfg)
        output = self.check_result("hjepa", steps=1)
        self.assertEqual((output / "model.pt").read_bytes(), (output / "checkpoints/1/model.pt").read_bytes())

    def check_uploads(self, upload, output, steps, weights, *, selected=True, bucket="tests/archives"):
        def batch(directory, names):
            files = [(directory / name, (directory / name).relative_to(output.parent).as_posix()) for name in names]
            return call(bucket, token="test-token", add=files)

        calls = [batch(output / "checkpoints" / str(step), weights) for step in steps]
        if selected:
            calls.append(batch(output, ("embeddings.npz", *weights)))
        self.assertEqual(upload.call_args_list, calls)

    def test_upload_failure_keeps_completed_run_and_local_archive(self):
        cfg = self.config("train_activematter_hjepa.yaml", "train.device=cpu", "train.num_epochs=1",
                          "train.warmup_epochs=0", "+run_id=local-run")
        del os.environ["HF_BUCKET"]
        with (patch("eval.environment.HF_HUB_OFFLINE", False),
              patch("eval.environment.dotenv_values", return_value={"HF_BUCKET": "tests/from-file"}),
              patch("eval.artifacts.batch_bucket_files", side_effect=OSError("offline")) as upload,
              self.assertWarnsRegex(UserWarning, "Upload to tests/from-file/local-run/checkpoints/0 failed")):
            train(cfg)
        output = self.check_result("hjepa", steps=1)
        self.check_uploads(upload, output, [0, 1, 0, 1], ("model.pt",), bucket="tests/from-file")

    def test_retry_only_failed_checkpoint_even_when_validation_fails(self):
        cfg = self.config("train_activematter_hjepa.yaml", "train.device=cpu", "train.num_epochs=1",
                          "train.warmup_epochs=0", "+run_id=interrupted", "+embeddings_bucket=team/backups")
        with (patch("eval.environment.HF_HUB_OFFLINE", False),
              patch("eval.artifacts.batch_bucket_files", side_effect=[OSError("private"), None, None]) as upload,
              patch("eval.harness.validation_scores", side_effect=ValueError("bad scores")),
              self.assertWarnsRegex(UserWarning, "checkpoints/0 failed") as warning,
              self.assertRaisesRegex(ValueError, "bad scores")):
            train(cfg)
        self.assertNotIn("private", str(warning.warning))
        output = self.run_dir / "probes" / "interrupted"
        self.check_uploads(upload, output, [0, 1, 0], ("model.pt",), selected=False, bucket="team/backups")

    @unittest.skipUnless(os.getenv("JEPA_TEST_HF_UPLOAD") == "1", "Opt-in private bucket round trip")
    def test_live_upload_hjepa(self):
        cfg = self.config("train_activematter_hjepa.yaml", "train.device=cpu", "train.num_epochs=1",
                          "train.warmup_epochs=0", f"+run_id=cpu-test-{uuid4().hex}")
        self.check_live_upload(cfg, "hjepa", train, export_hjepa, "model.pt")

    @unittest.skipUnless(os.getenv("JEPA_TEST_HF_UPLOAD") == "1", "Opt-in private bucket round trip")
    def test_live_upload_jepa(self):
        cfg = self.config("train_activematter_small.yaml", "train.num_epochs=1", "+dry_run=false",
                          f"+run_id=cpu-test-{uuid4().hex}")
        self.check_live_upload(cfg, "jepa", self.run_jepa, export_jepa,
                               "ConvEncoder.pth", "config.yaml", "ConvPredictor.pth")

    def check_live_upload(self, cfg, architecture, train_model, export, checkpoint, *extra_files):
        self.offline.close()
        require_environment()
        bucket, token = os.environ["HF_BUCKET"], os.environ["HF_TOKEN"]
        downloaded = self.run_dir / "download"
        downloaded.mkdir()
        names = ["embeddings.npz", checkpoint, *extra_files]
        for step in (0, 1):
            (downloaded / "checkpoints" / str(step)).mkdir(parents=True)
            names.extend(f"checkpoints/{step}/{name}" for name in (checkpoint, *extra_files))
        files = [(f"{cfg.run_id}/{name}", downloaded / name) for name in names]
        try:
            train_model(cfg)
            local = self.check_result(architecture, steps=1)
            download_bucket_files(bucket, files, token=token, raise_on_missing_files=True)
            for key, path in files:
                self.assertTrue((local / path.relative_to(downloaded)).read_bytes() == path.read_bytes(), key)
            replay = export(downloaded / checkpoint, "cpu", output=downloaded / "replay.npz")
            with np.load(downloaded / "embeddings.npz") as saved, np.load(replay) as restored:
                self.assertCountEqual(saved.files, restored.files)
                for field in saved.files:
                    # Forecast diagnostics change the validation batch shape and float32 rounding.
                    if field.startswith("X_"):
                        np.testing.assert_allclose(restored[field], saved[field], atol=1e-6, rtol=0)
                    else:
                        np.testing.assert_array_equal(restored[field], saved[field])
        finally:
            batch_bucket_files(bucket, delete=[key for key, _ in files], token=token)

    @torch.inference_mode()
    def test_overlapping_hjepa_windows_match_dense_encoding_and_forecasts(self):
        cfg = self.config("train_activematter_hjepa.yaml")
        cfg.dataset.num_frames = 16
        # Two objects in one shard, with the full Active Matter time dimension.
        with h5py.File(self.root / "data/valid/long.h5", "w") as shard:
            shard["t0_fields/x"] = np.random.default_rng(7).normal(size=(2, 81, 16, 16)).astype("f")
            shard["scalars/alpha"] = 0.
            shard["scalars/zeta"] = 1.
        dataset = get_dataset("active_matter", 16, split="val", resolution=16, offset=1)
        self.assertEqual(len(dataset), 100)
        dense = next(iter(torch.utils.data.DataLoader(dataset, batch_size=len(dataset))))
        for mode in ("teacher_forced", "sliding"):
            cfg.model.prediction_mode = mode
            model = HierarchicalJEPA(cfg).eval()
            for forecasts in (False, True):
                with self.subTest(mode=mode, forecasts=forecasts):
                    seen = []
                    hook = model.levels[0].encoder.register_forward_pre_hook(
                        lambda _, args: seen.append(len(args[0])))
                    batches = [list(batch) for batch in encode_batches(model, dataset, "cpu", 4, forecasts)]
                    hook.remove()
                    # Each trajectory supplies 50 windows of 16 or 32 frames.
                    self.assertEqual(sum(seen), 2 * (81 if forecasts else 65))
                    target = dense["target"] if forecasts else None
                    for i, (states, forecast) in enumerate(encode(model, dense["context"], target)):
                        torch.testing.assert_close(torch.cat([b[i][0] for b in batches]), states)
                        if forecasts:
                            for j, expected in enumerate(forecast):
                                torch.testing.assert_close(torch.cat([b[i][1][j] for b in batches]), expected)
                        else:
                            self.assertTrue(all(b[i][1] is None for b in batches))

    def mock_tracking(self):
        self.enterContext(patch.dict(os.environ, WANDB_MODE="offline", WANDB_PROJECT="test-only"))
        init = self.enterContext(patch("wandb.init"))
        artifact = self.enterContext(patch("wandb.Artifact"))
        run = init.return_value.__enter__.return_value
        run.id, run.config, run.summary, run.resumed = "training-id", {}, {}, False
        return init, artifact, run

    def test_wandb_history_artifacts_and_explicit_test_run(self):
        cfg = self.config("train_activematter_hjepa.yaml", "train.device=cpu", "train.num_epochs=2",
                          "train.warmup_epochs=0", "train.accumulation=1", "train.probe_every=3",
                          "train.collapse_every=2")
        init, artifact, run = self.mock_tracking()
        train(cfg)
        init.assert_called_once()
        self.assertEqual(init.call_args.kwargs["project"], "test-only")
        self.assertEqual(init.call_args.kwargs["config"], OmegaConf.to_container(cfg, resolve=True))
        self.assertTrue({"git_commit", "parameter_count", "precision", "gpu_model", "gpu_count"} <= run.config.keys())
        self.assertEqual(run.summary["results"]["run_id"], run.id)
        self.assertEqual(run.summary["results"]["steps"], 4)
        for name in ("wall_minutes", "gpu_hours", "peak_vram_gb"):
            self.assertEqual(run.summary[f"compute/{name}"], run.summary["results"][name])
        history = [call.args[0] for call in run.log.call_args_list]
        self.assertFalse(any(k.startswith("test/") for row in history for k in row))
        self.assertTrue(all(k.count("/") == 1 for row in history for k in row))
        updates = [row for row in history if "train/loss" in row]
        self.assertEqual([row["train/step"] for row in updates], [1, 2, 3, 4])
        self.assertEqual([row["train/epoch"] for row in updates], [1, 1, 2, 2])
        for row in updates:
            self.assertGreater(row["train/grad_norm"], 0)
            self.assertGreater(row["train/lr"], 0)
            self.assertNotIn("train/sigreg_loss", row)
            for term in ("loss", "repr_loss", "std_loss", "cov_loss"):
                self.assertAlmostEqual(row[f"train/{term}"],
                                       row[f"train/level_1_{term}"] + row[f"train/level_2_{term}"], places=4)
        compute = [row for row in history if "compute/wall_minutes" in row]
        self.assertEqual([row["train/step"] for row in compute], [2, 4])
        self.assertGreater(compute[-1]["compute/samples_per_second"], 0)
        self.assertEqual(compute[-1]["compute/gpu_hours"], 0)
        self.assertNotIn("compute/gpu_utilization", compute[-1])
        validation = [row for row in history if "val/linear_mse" in row]
        self.assertEqual([row["train/step"] for row in validation], [3, 4])
        references = [row for row in history if "untrained/linear_mse" in row]
        self.assertEqual([row["train/step"] for row in references], [0, 3, 4])
        self.assertEqual(len({row["untrained/linear_mse"] for row in references}), 1)
        diagnostics = [row for row in history if "collapse/level_1_num_windows" in row]
        self.assertEqual([row["train/step"] for row in diagnostics], [0, 2, 4])
        self.assertIs(validation[-1], diagnostics[-1])
        self.assertEqual(run.log_artifact.call_count, 3)
        readme = (Path(__file__).resolve().parents[1] / "README.md").read_text()
        keys = set(re.findall(r"`collapse/level_1_(\w+)`", readme))
        self.assertEqual(len(keys), 26)
        for level in (1, 2):
            expected = {f"collapse/level_{level}_{key}" for key in keys}
            self.assertTrue(all(expected <= row.keys() for row in diagnostics))
        for call, step in zip(artifact.return_value.add_file.call_args_list, (0, 2, 4), strict=True):
            with np.load(call.args[0]) as arrays:
                self.assertEqual(arrays["train/step"], step)
                for level in (1, 2):
                    for field in ("embedding_norm", "pairwise_cosine", "std_per_dimension",
                                  "covariance_matrix", "correlation_matrix", "singular_values",
                                  "explained_variance_ratio", "center", "axes", "scores",
                                  "latent_states", "temporal_similarity_by_lag", "sample_variance_map"):
                        self.assertIn(f"level_{level}/{field}", arrays)

        path = self.run_dir / "probes" / run.id / "embeddings.npz"
        run.log.reset_mock()
        log_test(path)
        self.assertEqual(init.call_args.kwargs["job_type"], "test")
        self.assertEqual(init.call_args.kwargs["config"]["training_run_id"], run.id)
        run.log.assert_called_once()
        fields = run.log.call_args.args[0]
        self.assertEqual(len(fields), 8)
        self.assertEqual(set(fields), {k.replace("val/", "test/") for k in validation[0] if k.startswith("val/")})
        _, (_, linear), (_, knn) = score.score(path, self.root, split="test")
        self.assertEqual(fields["test/linear_mse"], linear.mean())
        self.assertEqual(fields["test/knn_mse"], knn.mean())
        self.assertIn(score.fingerprint(path), run.summary["test/receipt"])
        self.assertIn(score.fingerprint(score.__file__), run.summary["test/receipt"])

    def check_diagnostics(self, output, levels):
        with (output / "evaluations.jsonl").open() as file:
            initial, combined = [json.loads(line) for line in file]
        self.assertEqual([initial["train/step"], combined["train/step"]], [0, 1])
        self.assertFalse(any(key.startswith(("val/", "selection/")) for key in initial))
        for key in ("linear_mse", "knn_mse", "mean_mse"):
            self.assertEqual(initial[f"untrained/{key}"], combined[f"untrained/{key}"])
        self.assertEqual({k for k in combined if k.startswith("val/")}, {
            "val/linear_mse", "val/linear_mse_alpha", "val/linear_mse_zeta", "val/linear_lambda",
            "val/knn_mse", "val/knn_mse_alpha", "val/knn_mse_zeta", "val/knn_k",
        })
        for step, row in enumerate((initial, combined)):
            with np.load(output / f"collapse_{step}.npz") as arrays, np.load(output / "embeddings.npz") as probe:
                self.assertEqual(arrays["train/step"], step)
                for key in ("ids_val", "y_val"):
                    np.testing.assert_array_equal(arrays[key], probe[key])
                for level in range(1, levels + 1):
                    prefix = f"collapse/level_{level}_"
                    self.assertEqual(sum(k.startswith(prefix) for k in row), 26)
                    self.assertEqual(row[prefix + "num_windows"], 4)
                    self.assertEqual(arrays[f"level_{level}/scores"].shape, (4, 3))
                    self.assertEqual(arrays[f"level_{level}/sample_variance_map"].shape,
                                     (1, 1) if levels == 2 else (2, 2))
                    self.assertTrue(np.isfinite(row[prefix + "prediction_skill"]))
                if levels == 2:
                    # Both phase offsets contribute one grid per frame pair, even at Level 2.
                    np.testing.assert_array_equal(arrays["level_2/timestamps"], arrays["level_1/timestamps"])
                if step == 1:
                    top = f"level_{levels}"
                    np.testing.assert_allclose(arrays[f"{top}/center"], probe["X_train"].astype(float).mean(0))
                    scores = (probe["X_val"] - arrays[f"{top}/center"]) @ arrays[f"{top}/axes"].T
                    np.testing.assert_allclose(arrays[f"{top}/scores"], scores)
                    if levels == 2:
                        # The two windows per trajectory start one frame apart, so all pair
                        # timestamps are unique. One upper prediction spans two pairs.
                        grids = probe["X_val"].astype(float).reshape(4, 4, 8)
                        deltas = grids[:, 2:] - grids[:, :-2]
                        self.assertAlmostEqual(row["collapse/level_2_temporal_delta_rms"],
                                               np.sqrt(np.square(deltas).mean()))

    def check_result(self, model, steps):
        with (self.run_dir / "results.tsv").open() as file:
            row, = csv.DictReader(file, delimiter="\t")
        self.assertEqual(row["model"], model)
        self.assertEqual(row["regularizer"], "vicreg")
        self.assertEqual(row["status"], "completed")
        self.assertEqual(int(row["steps"]), steps)
        output = self.run_dir / "probes" / row["run_id"]
        path = output / "embeddings.npz"
        _, (_, linear), (_, knn) = score.score(path, self.root)
        self.assertAlmostEqual(float(row["linear_mse"]), linear.mean())
        self.assertAlmostEqual(float(row["knn_mse"]), knn.mean())
        with np.load(path) as arrays:
            features = arrays["X_val"]
        self.assertAlmostEqual(float(row["rms_std"]), np.sqrt(features.astype(float).var(axis=0).mean()))
        self.assertGreaterEqual(float(row["covariance_rank"]), 0)
        return output

    def run_jepa(self, cfg):
        # Exercise the reference loop with CPU batches, bypassing its CUDA-only initialization.
        check_training_environment(cfg)
        trainer = JepaTrainer.__new__(JepaTrainer)
        trainer.cfg, trainer.train_cfg = cfg, cfg.train
        trainer.rank, trainer.world_size = "cpu", 1
        trainer.is_iterable_dataset = False
        trainer.train_loader = torch.utils.data.DataLoader(
            get_dataset("active_matter", 4, offset=8), batch_size=4,
        )
        trainer.val_loader = torch.utils.data.DataLoader(
            get_dataset("active_matter", 4, split="val", offset=1), batch_size=4,
        )
        trainer.train()

    def test_jepa_training_loop_exports_and_scores(self):
        cfg = self.config("train_activematter_small.yaml", "train.num_epochs=1", "+dry_run=true",
                          "train.probe_every=1", "train.collapse_every=1")
        self.run_jepa(cfg)
        output = self.check_result("jepa", steps=1)
        self.check_diagnostics(output, levels=1)
        for step in ("0", "1"):
            files = output / "checkpoints" / step
            self.assertCountEqual([p.name for p in files.iterdir()],
                                  ["ConvEncoder.pth", "ConvPredictor.pth", "config.yaml"])
        self.assertEqual((output / "ConvPredictor.pth").read_bytes(),
                         (output / "checkpoints/1/ConvPredictor.pth").read_bytes())
        with np.load(output / "embeddings.npz") as arrays:
            saved = arrays["X_val"]
        replay = export_jepa(output / "ConvEncoder.pth", "cpu", output=self.run_dir / "replay.npz")
        with np.load(replay) as arrays:
            np.testing.assert_array_equal(arrays["X_val"], saved)

    def test_jepa_sigreg_wandb(self):
        cfg = self.config("train_activematter_small.yaml", "train.num_epochs=1", "+dry_run=false",
                          "+train.target_global_batch_size=4", "+model.loss=gaussian_matching",
                          "+train.bcs_coeff=3", "+train.num_slices=8", "train.collapse_every=2")
        init, _, run = self.mock_tracking()
        with (patch("wandb.log") as legacy_logger,
              patch("eval.environment.HF_HUB_OFFLINE", False),
              patch("eval.artifacts.batch_bucket_files") as upload):
            self.run_jepa(cfg)
        init.assert_called_once()
        legacy_logger.assert_not_called()
        output = self.run_dir / "probes" / run.id
        self.check_uploads(upload, output, [0, 2], ("ConvEncoder.pth", "config.yaml", "ConvPredictor.pth"))
        prefix = f"hf://buckets/tests/archives/{run.id}"
        self.assertEqual(run.summary["val/checkpoint_uri"], f"{prefix}/ConvEncoder.pth")
        self.assertEqual(run.summary["val/predictor_uri"], f"{prefix}/ConvPredictor.pth")
        self.assertEqual(run.summary["val/config_uri"], f"{prefix}/config.yaml")
        history = [call.args[0] for call in run.log.call_args_list]
        updates = [row for row in history if "train/loss" in row]
        self.assertEqual([row["train/step"] for row in updates], [1, 2])
        for row in updates:
            self.assertEqual(set(row), {"train/step", "train/epoch", "train/grad_norm", "train/lr",
                                        "train/loss", "train/repr_loss", "train/sigreg_loss"})
            self.assertAlmostEqual(row["train/loss"], 2 * row["train/repr_loss"] + 3 * row["train/sigreg_loss"],
                                   places=5)
        self.assertEqual(run.summary["results"]["regularizer"], "sigreg")
        self.assertEqual([r["train/step"] for r in history if "val/knn_mse" in r], [2])
        self.assertEqual([r["train/step"] for r in history if "collapse/level_1_prediction_mse" in r], [0, 2])
        self.assertEqual([r["train/step"] for r in history if "compute/eval_seconds" in r], [0, 2])

    def test_accumulated_update_and_compute_accounting(self):
        cfg = self.config("train_activematter_small.yaml")
        _, _, run = self.mock_tracking()
        param = torch.nn.Parameter(torch.tensor([1., 2.]))
        optimizer = torch.optim.SGD([param], lr=0.05)
        metrics = TrainingMetrics(cfg, "jepa", optimizer, run)
        metrics.begin_epoch(1)
        metrics.observe({"loss": torch.tensor(2.)}, 3)
        metrics.observe({"loss": torch.tensor(6.)}, 1)
        param.grad = torch.tensor([3., 4.])
        metrics.update(optimizer, 1)
        update = run.log.call_args.args[0]
        self.assertEqual(update["train/loss"], 3.)
        self.assertEqual(update["train/grad_norm"], 5.)
        self.assertEqual(update["train/lr"], 0.05)
        torch.testing.assert_close(param.grad, torch.tensor([3., 4.]))

        metrics.cuda = True
        metrics.started, metrics.epoch_start, metrics.evaluation_seconds = 0., 3590., 8.
        with (patch("eval.tracking.monotonic", return_value=3600.),
              patch("torch.cuda.synchronize"), patch("torch.cuda.utilization", return_value=75),
              patch("torch.cuda.max_memory_allocated", return_value=2_500_000_000)):
            metrics.end_epoch(1)
        self.assertEqual(run.log.call_args.args[0], {
            "train/step": 1, "compute/gpu_hours": 1., "compute/wall_minutes": 60.,
            "compute/peak_vram_gb": 2.5, "compute/gpu_utilization": 75.,
            "compute/samples_per_second": 2.,
        })

        run.resumed = True
        run.summary.update(run.log.call_args.args[0])
        with patch("eval.tracking.monotonic", side_effect=[3600., 3660.]):
            resumed = TrainingMetrics(cfg, "jepa", optimizer, run)
            self.assertEqual(resumed.totals(0), {"wall_minutes": 61., "gpu_hours": 1., "peak_vram_gb": 2.5})

    def test_intermediate_probes_keep_the_best_snapshot_without_changing_training(self):
        cfg = self.config("train_activematter_hjepa.yaml", "train.device=cpu", "train.num_epochs=5",
                          "train.warmup_epochs=0", "train.accumulation=2", "train.probe_every=3",
                          "train.collapse_every=2")
        # Step 3 wins on linear MSE alone. Step 5 wins on the mean of both probes.
        snapshots = []

        def scores(path):
            with np.load(path) as arrays:
                snapshots.append(arrays["X_val"])
            if len(snapshots) == 1:
                return {"linear_mse": 0.2, "knn_mse": 0.8}
            return {"linear_mse": 0.5, "knn_mse": 0.1}

        with patch("eval.harness.validation_scores", side_effect=scores):
            train(cfg)
        self.assertEqual(len(snapshots), 2)
        with (self.run_dir / "results.tsv").open() as file:
            row, = csv.DictReader(file, delimiter="\t")
        self.assertEqual(row["steps"], "5")
        self.assertEqual((row["linear_mse"], row["knn_mse"]), ("0.5", "0.1"))
        best = self.run_dir / "probes" / row["run_id"]
        with (best / "evaluations.jsonl").open() as file:
            events = [json.loads(line) for line in file]
        self.assertEqual([e["train/step"] for e in events if "val/linear_mse" in e], [3, 5])
        self.assertEqual([e["selection/mean_mse"] for e in events if "val/linear_mse" in e], [0.5, 0.3])
        self.assertEqual([e["train/step"] for e in events if "collapse/level_1_num_windows" in e], [0, 2, 4])
        archive = best / "checkpoints"
        self.assertCountEqual([p.name for p in archive.iterdir()], ["0", "2", "3", "4", "5"])
        replay = export_hjepa(archive / "3/model.pt", "cpu", output=self.run_dir / "earlier.npz")
        with np.load(replay) as arrays:
            np.testing.assert_array_equal(arrays["X_val"], snapshots[0])
        with np.load(best / "embeddings.npz") as arrays:
            np.testing.assert_array_equal(arrays["X_val"], snapshots[1])
        replay = export_hjepa(best / "model.pt", "cpu", output=self.run_dir / "replay.npz")
        with np.load(replay) as arrays:
            np.testing.assert_array_equal(arrays["X_val"], snapshots[1])

        probed = torch.load(self.run_dir / "model.pt", weights_only=True)["model"]
        cfg.results_path = None
        train(cfg)
        baseline = torch.load(self.run_dir / "model.pt", weights_only=True)["model"]
        torch.testing.assert_close(probed, baseline, rtol=0, atol=0)

    def test_collapsed_upper_level_cannot_win_with_perfect_probes(self):
        cfg = self.config("train_activematter_hjepa.yaml", "train.probe_every=1",
                          "train.collapse_every=null")
        _, _, run = self.mock_tracking()
        model = HierarchicalJEPA(cfg)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        harness = EvaluationHarness(cfg, "hjepa", model, run=run)
        # Swapping the two errors must leave the selection score unchanged.
        scores = [{"linear_mse": 0.4, "knn_mse": 0.2}, {"linear_mse": 0.2, "knn_mse": 0.4},
                  {"linear_mse": 0., "knn_mse": 0.}]
        with (patch("eval.harness.untrained_scores", return_value={"linear_mse": 0., "knn_mse": 0.}),
              patch("eval.harness.validation_scores", side_effect=scores),
              patch("eval.environment.HF_HUB_OFFLINE", False),
              patch("eval.artifacts.batch_bucket_files") as upload,
              harness.training(optimizer)):
            optimizer.step()
            optimizer.step()
            with torch.no_grad():
                for param in model.levels[1].encoder.parameters():
                    param.zero_()
            optimizer.step()
        self.check_uploads(upload, harness.output, [0, 1, 2, 3], ("model.pt",))
        self.assertEqual(run.summary["val/checkpoint_uri"],
                         f"hf://buckets/tests/archives/{run.id}/model.pt")
        self.assertNotIn("val/config_uri", run.summary)
        self.assertEqual(run.summary["val/embeddings_uri"],
                         f"hf://buckets/tests/archives/{run.id}/embeddings.npz")
        self.assertEqual(run.summary["val/best_step"], 1)
        self.assertEqual(run.summary["results"]["knn_mse"], 0.2)
        initial, *events = map(json.loads, (harness.output / "evaluations.jsonl").read_text().splitlines())
        self.assertEqual(initial["untrained/linear_mse"], 0.)
        self.assertNotIn("selection/eligible", initial)
        self.assertEqual([e["selection/eligible"] for e in events], [True, True, False])
        self.assertEqual(events[0]["selection/mean_mse"], events[1]["selection/mean_mse"])
        self.assertTrue(events[2]["selection/level_2_collapsed"])
        self.assertFalse(events[2]["selection/level_1_collapsed"])
        self.assertEqual(events[2]["val/linear_mse"], 0.)
        self.assertNotIn("selection/mean_mse", events[2])
        self.assertFalse(list(harness.output.glob("collapse_*.npz")))
        rejected = torch.load(harness.output / "checkpoints/3/model.pt", weights_only=True)
        torch.testing.assert_close(rejected["model"], model.state_dict(), rtol=0, atol=0)
        self.assertEqual((harness.output / "model.pt").read_bytes(),
                         (harness.output / "checkpoints/1/model.pt").read_bytes())

    def test_all_collapsed_run_has_no_selected_checkpoint(self):
        cfg = self.config("train_activematter_small.yaml", "train.probe_every=1", "train.collapse_every=2")
        encoder, predictor, _ = get_model_and_loss_cnn(cfg.model.dims, cfg.model.num_res_blocks,
                                                       num_frames=4, in_chans=1)
        with torch.no_grad():
            for param in encoder.parameters():
                param.zero_()
        optimizer = torch.optim.SGD(encoder.parameters(), lr=0.01)
        harness = EvaluationHarness(cfg, "jepa", encoder, predictor=predictor)
        with (patch("eval.environment.HF_HUB_OFFLINE", False),
              patch("eval.artifacts.batch_bucket_files") as upload, harness.training(optimizer)):
            optimizer.step()
            with torch.no_grad():
                for param in predictor.parameters():
                    param.zero_()
            optimizer.step()
        self.check_uploads(upload, harness.output, [0, 1, 2], ("ConvEncoder.pth", "config.yaml", "ConvPredictor.pth"),
                           selected=False)
        self.assertFalse((harness.output / "embeddings.npz").exists())
        self.assertFalse((harness.output / "ConvEncoder.pth").exists())
        self.assertFalse((harness.output / "ConvPredictor.pth").exists())
        self.assertTrue((harness.output / "collapse_2.npz").exists())
        archive = harness.output / "checkpoints"
        first = torch.load(archive / "1/ConvPredictor.pth", weights_only=True)
        last = torch.load(archive / "2/ConvPredictor.pth", weights_only=True)
        torch.testing.assert_close(last, predictor.state_dict(), rtol=0, atol=0)
        self.assertTrue(any(not torch.equal(first[key], last[key]) for key in first))
        encoder.load_state_dict(torch.load(archive / "1/ConvEncoder.pth", weights_only=True))
        predictor.load_state_dict(first)
        with (self.run_dir / "results.tsv").open() as file:
            row, = csv.DictReader(file, delimiter="\t")
        self.assertEqual(row["status"], "collapsed")
        self.assertEqual((row["linear_mse"], row["knn_mse"]), ("", ""))

    def test_failed_and_stopped_runs_append_rows_without_scores(self):
        cfg = self.config("train_activematter_hjepa.yaml", "train.device=cpu", "train.num_epochs=1",
                          "train.warmup_epochs=0")
        with patch("eval.harness.validation_scores", side_effect=ValueError("invalid embeddings")):
            with self.assertRaisesRegex(ValueError, "invalid embeddings"):
                train(cfg)
        with patch("physics_hjepa.train_hjepa._train_epochs", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                train(cfg)
        with (self.run_dir / "results.tsv").open() as file:
            rows = list(csv.DictReader(file, delimiter="\t"))
        self.assertEqual([row["status"] for row in rows], ["failed", "stopped"])
        self.assertNotEqual(rows[0]["run_id"], rows[1]["run_id"])
        for row in rows:
            for key in ("linear_mse", "knn_mse", "covariance_rank", "rms_std"):
                self.assertEqual(row[key], "")
