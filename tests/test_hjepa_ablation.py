"""Check the causal controls in the E011 run files and model."""

from pathlib import Path
import unittest

from omegaconf import OmegaConf
import torch

from eval.tracking import config_snapshot
from physics_hjepa.export_embeddings import encode
from physics_hjepa.hjepa import HierarchicalJEPA
from physics_hjepa.run_config import RunConfig, load_run
from physics_hjepa.train_hjepa import probe_shape


FILES = Path(__file__).resolve().parents[1] / "configs/e011"
ARMS = ("single", "learned", "stop", "identity", "prediction", "regularization")


def small_model(arm):
    run = load_run(next(FILES.glob(f"*-{arm}-seed6.yaml")))
    cfg = config_snapshot(run)
    cfg["dataset"].update(num_chans=2, resolution=16)
    cfg["model"].update(dims=[4, 4, 8, 8], num_res_blocks=[0, 0, 0, 0])
    cfg["model"]["levels"][0]["compression"] = [8, 8]
    torch.manual_seed(run.train.seed)
    return HierarchicalJEPA(RunConfig.model_validate(cfg))


class AblationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_matrix_and_export_shapes(self):
        self.assertEqual(len(list(FILES.glob("*.yaml"))), 18)
        reference = {}
        for task in range(18):
            seed, arm = 6 + task // 6, ARMS[task % 6]
            cfg = load_run(FILES / f"{task}-{arm}-seed{seed}.yaml")
            self.assertEqual((cfg.experiment_ids, cfg.train.seed, cfg.experiment), (("E011",), seed, arm))
            self.assertTrue(cfg.model.paired_sampling and cfg.train.probe_all_levels)
            self.assertEqual(probe_shape(cfg, (224, 224)), (8, 8, 4, 4))
            raw = config_snapshot(cfg)
            raw["train"].pop("seed")
            self.assertEqual(raw, reference.setdefault(arm, raw))
            self.assertEqual(cfg.model.levels[0], load_run(FILES / "0-single-seed6.yaml").model.levels[0])
            if arm == "single":
                self.assertEqual(len(cfg.model.levels), 1)
                continue
            upper = cfg.model.levels[1]
            self.assertEqual((upper.window, upper.stride, upper.context), (1, 2, 3))
            self.assertEqual(upper.stop_gradient, arm == "stop")
            self.assertEqual(upper.encoder, "latent_mlp" if arm in ("learned", "stop") else "identity")
            self.assertEqual(upper.objective, arm if arm in ("prediction", "regularization") else "full")

    def test_identity_preserves_dense_readout_and_strides_forecasts(self):
        model = small_model("identity").eval()
        context = torch.randn(2, 2, 16, 16, 16)
        lower, upper = model.encode(context)
        self.assertTrue(torch.equal(upper, lower[:, ::2]))
        first, second = encode(model, context, torch.randn_like(context))
        self.assertTrue(torch.equal(first[0], second[0]))
        self.assertTrue(torch.equal(second[1][1], lower[:, 2:8:2]))
        restored = HierarchicalJEPA(OmegaConf.create(config_snapshot(load_run(FILES / "3-identity-seed6.yaml"))))
        self.assertIsInstance(restored.levels[1].encoder, torch.nn.Identity)

    def test_matched_gradients_and_loss_components(self):
        video = torch.randn(2, 2, 32, 16, 16)
        reference = {}
        for arm in ARMS:
            model = small_model(arm)
            for name, value in model.state_dict().items():
                self.assertTrue(torch.equal(value, reference.setdefault(name, value)), name)
            # Perturb the default RNG by a different amount in each configuration.
            torch.rand(len(arm))
            _, metrics = model(video, microbatch=4375)
            for i, start in enumerate(model.last_crop_starts):
                self.assertEqual(start, reference.setdefault(i, start))
            for key, value in metrics.items():
                if key.startswith("level_1/"):
                    self.assertTrue(torch.equal(value, reference.setdefault(key, value)), key)
            if arm == "single":
                continue
            loss = metrics["level_2/loss"]
            pred = 2 * metrics["level_2/repr_loss"]
            reg = 40 * metrics["level_2/std_loss"] + 2 * metrics["level_2/cov_loss"]
            expected = {"prediction": pred, "regularization": reg}.get(arm, pred + reg)
            torch.testing.assert_close(loss, expected)
            torch.testing.assert_close(metrics["loss"], metrics["level_1/loss"] + loss)
            loss.backward()
            lower, upper = model.levels
            if arm == "stop":
                self.assertTrue(all(p.grad is None for p in lower.parameters()))
            else:
                self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in lower.parameters()))
            self.assertTrue(any(p.grad.abs().sum() > 0 for p in upper.predictor.parameters()))
            if arm in ("learned", "stop"):
                self.assertTrue(any(p.grad.abs().sum() > 0 for p in upper.encoder.parameters()))

    def test_single_and_stop_have_the_same_l1_trajectory(self):
        models = [small_model(arm) for arm in ("single", "stop")]
        optimizers = [torch.optim.AdamW(model.parameters(), lr=0.001) for model in models]
        for step in range(30):
            video = torch.randn(2, 2, 32, 16, 16)
            for model, optimizer in zip(models, optimizers, strict=True):
                optimizer.zero_grad(set_to_none=True)
                _, metrics = model(video, microbatch=step)
                metrics["loss"].backward()
                optimizer.step()
            first, second = (model.levels[0] for model in models)
            for a, b in zip(first.parameters(), second.parameters(), strict=True):
                self.assertTrue(torch.equal(a.grad, b.grad), step)
                self.assertTrue(torch.equal(a, b), step)

    def test_invalid_identity_and_objective_fail_before_training(self):
        config = config_snapshot(load_run(FILES / "3-identity-seed6.yaml"))
        for field, value in (("window", 2), ("hidden", 384), ("objective", "none"), ("stop_gradient", "false")):
            with self.subTest(field=field), self.assertRaises(ValueError):
                raw = config_snapshot(RunConfig.model_validate(config))
                raw["model"]["levels"][1][field] = value
                RunConfig.model_validate(raw)
