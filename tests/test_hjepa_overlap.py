"""Temporal boundaries and gradient checks for the spatial H-JEPA ablation."""

from pathlib import Path
import unittest

import torch
from torch import nn

from physics_hjepa.course_evaluation import CourseEncoder
from physics_hjepa.hjepa import HierarchicalJEPA
from physics_jepa.utils.hydra import compose
from physics_jepa.utils.model_utils import ConvEncoder, ConvPredictor, ResidualBlock


CONFIG = Path(__file__).resolve().parents[1] / "configs/train_activematter_hjepa_overlap.yaml"


def config(variant="hjepa-l3", *, small=False):
    cfg = compose(str(CONFIG), [f"experiment={variant}"])
    if small:
        cfg.model.dims = [2, 4, 4, 8, 8]
        cfg.model.num_res_blocks = [1] * 5
    return cfg


class _FrameBounds(nn.Module):
    """Propagate the first and last source frame through each real window operation."""

    def forward(self, windows):
        return torch.cat((windows[:, :1, 0], windows[:, -1:, -1]), dim=1)


class OverlapTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_symmetric_windows_share_a_cutoff_and_have_disjoint_targets(self):
        video = torch.arange(1, 65).float().view(1, 1, 64, 1, 1).expand(1, 11, 64, 16, 16)
        variants = {
            "hjepa-l2-s4": (4, (16, 20)),
            "hjepa-l2-s8": (8, (16, 24)),
            "hjepa-l2-s16": (16, (16, 32)),
            "hjepa-l3": (4, (16, 20, 24)),
        }
        self.assertEqual(set(config().variants), {*variants, "multi-horizon-l1"})
        for variant, (stride, horizons) in variants.items():
            with self.subTest(variant=variant):
                cfg = config(variant, small=True)
                self.assertEqual(cfg.dataset.num_frames, 32)
                model = HierarchicalJEPA(cfg)
                for level in model.levels:
                    level.encoder = _FrameBounds()
                    level.predictor = nn.Identity()
                forecasts, metrics = model.forecast(video)
                self.assertEqual(model.horizons, horizons)
                self.assertEqual(len(forecasts), len(horizons))
                losses = [metrics[f"level_{i + 1}/loss"] for i in range(len(horizons))]
                torch.testing.assert_close(metrics["loss"], sum(losses) / len(losses))
                for i, (states, prediction, target) in enumerate(forecasts):
                    ends = range(32 - (len(horizons) - i - 1) * stride, 33, stride)
                    self.assertEqual(states[0, :, :, 0, 0].tolist(),
                                     [[end - horizons[i] + 1, end] for end in ends])
                    self.assertEqual(prediction[0, :, :, 0, 0].tolist(), [[33 - horizons[i], 32]])
                    self.assertEqual(target[0, :, :, 0, 0].tolist(), [[33, 32 + horizons[i]]])

    def test_reference_and_upper_spatial_maps(self):
        cfg = config()
        model = HierarchicalJEPA(cfg)
        first, second, third = model.levels
        self.assertIsInstance(first.encoder, ConvEncoder)
        self.assertIsNot(second.encoder, third.encoder)
        self.assertEqual((cfg.train.sim_coeff, cfg.train.std_coeff, cfg.train.cov_coeff), (2, 40, 2))
        for level in model.levels:
            self.assertEqual((level.context, level.regularizer), (1, "vicreg"))
            self.assertIsInstance(level.predictor, ConvPredictor)
        maps = torch.randn(1, 3, 128, 14, 14)
        for level, count in ((second, 2), (third, 1)):
            self.assertEqual(level.encoder.fuse.kernel_size, (2, 3, 3))
            self.assertEqual(sum(isinstance(m, ResidualBlock) for m in level.encoder.modules()), 3)
            maps = level.encode(maps)
            self.assertEqual(tuple(maps.shape), (1, count, 128, 14, 14))

    def test_full_resolution_shapes_without_allocating_activations(self):
        for variant in config().variants:
            cfg = config(variant)
            with self.subTest(variant=variant), torch.device("meta"), torch.no_grad():
                model = HierarchicalJEPA(cfg).eval()
                video = torch.empty(cfg.train.batch_size, 11, 64, 224, 224)
                forecasts, _ = model.forecast(video)
                for states, prediction, target in forecasts:
                    self.assertEqual(tuple(states.shape[2:]), (128, 14, 14))
                    self.assertEqual(tuple(prediction.shape[2:]), (128, 14, 14))
                    self.assertEqual(prediction.shape, target.shape)

    def test_probe_loads_only_one_frozen_l1_window_at_every_stride(self):
        for stride in (4, 8, 16):
            with self.subTest(stride=stride):
                cfg = config(f"hjepa-l2-s{stride}", small=True)
                model = HierarchicalJEPA(cfg)
                probe = CourseEncoder.from_weights(cfg, model.state_dict(), "cpu")
                self.assertEqual((probe.frames, probe.unit, probe.offsets.tolist()), (16, 16, [0]))
                self.assertFalse(any(p.requires_grad for p in probe.model.parameters()))
                torch.testing.assert_close(probe.model.encoder.state_dict(), model.levels[0].encoder.state_dict())

    def test_targets_cannot_influence_predictions(self):
        model = HierarchicalJEPA(config(small=True)).eval()
        video = torch.randn(1, 11, 64, 32, 32)
        with torch.no_grad():
            before, _ = model.forecast(video)
            video[:, :, 32:] *= -1
            after, _ = model.forecast(video)
        for (_, pred, target), (_, new_pred, new_target) in zip(before, after, strict=True):
            torch.testing.assert_close(pred, new_pred)
            self.assertFalse(torch.equal(target, new_target))

    def test_vicreg_gradients_at_every_level(self):
        torch.manual_seed(19)
        model = HierarchicalJEPA(config(small=True))
        forecasts, metrics = model.forecast(torch.randn(2, 11, 64, 32, 32))
        stem = next(model.levels[0].encoder.parameters())
        for i, (_, prediction, target) in enumerate(forecasts, 1):
            reg = 40 * metrics[f"level_{i}/std_loss"] + 2 * metrics[f"level_{i}/cov_loss"]
            grads = torch.autograd.grad(reg, (prediction, target), retain_graph=True)
            for grad in grads:
                self.assertGreater(grad.norm().item(), 0)
            grad, = torch.autograd.grad(metrics[f"level_{i}/loss"], stem, retain_graph=True)
            self.assertGreater(grad.norm().item(), 0)
        metrics["loss"].backward()
        for level in model.levels:
            for module in (level.encoder, level.predictor):
                self.assertGreater(next(module.parameters()).grad.norm().item(), 0)

    def test_direct_control_has_three_predictions_from_one_map(self):
        model = HierarchicalJEPA(config("multi-horizon-l1", small=True))
        forecasts, metrics = model.forecast(torch.randn(2, 11, 64, 32, 32))
        (states, prediction, target), = forecasts
        self.assertEqual(states.size(1), 1)
        self.assertEqual(model.horizons, (16, 20, 24))
        self.assertEqual(prediction.size(1), 3)
        self.assertEqual(prediction.shape, target.shape)
        metrics["loss"].backward()
        for head in (model.levels[0].predictor, *model.levels[0].extra_predictors):
            self.assertGreater(next(head.parameters()).grad.norm().item(), 0)

    def test_rejects_short_or_misconfigured_clips(self):
        cfg = config(small=True)
        with self.assertRaisesRegex(ValueError, "64 frames"):
            HierarchicalJEPA(cfg)(torch.rand(1, 11, 63, 32, 32))
        cfg.model.levels[0].stride = 16
        with self.assertRaisesRegex(ValueError, "48 frames"):
            HierarchicalJEPA(cfg)
        cfg.model.levels[0].stride = 4
        cfg.model.levels[1].context = 2
        with self.assertRaisesRegex(ValueError, "context=1"):
            HierarchicalJEPA(cfg)


if __name__ == "__main__":
    unittest.main()
