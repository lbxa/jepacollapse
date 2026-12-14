"""Check the video state hierarchy and its training objective."""

from pathlib import Path
import unittest

from omegaconf import OmegaConf
import torch
from torch import nn

from physics_hjepa.hjepa import HierarchicalJEPA
from physics_hjepa.sigreg import SIGReg
from physics_jepa.utils.hydra import compose


def _config(*, stride=2, window=1, context=3, mode="teacher_forced", loss="sigreg"):
    return OmegaConf.create({
        "dataset": {"num_frames": 9, "num_chans": 2},
        "model": {
            "dims": [4, 8, 12, 16],
            "num_res_blocks": [1, 1, 1, 1],
            "loss": loss,
            "prediction_mode": mode,
            "sigreg_projections": 8,
            "levels": [
                {"window": 1, "stride": 1, "context": 3},
                {"window": window, "stride": stride, "context": context},
            ],
        },
        "train": {"sim_coeff": 1.0, "std_coeff": 40.0, "cov_coeff": 2.0, "sigreg_coeff": 0.09},
    })


class _ReadWindow(nn.Module):
    def forward(self, windows):
        return windows.sum(dim=(-2, -1))


class HierarchyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_cluster_hierarchy_modes(self):
        config_path = Path(__file__).resolve().parents[1] / "configs/train_activematter_hjepa_hierarchy.yaml"
        modes = (
            ("reference", 2, 1),
            ("longer_stride", 3, 1),
            ("adjacent_windows", 2, 2),
            ("overlapping_windows", 2, 3),
        )
        states = torch.arange(36).reshape(2, 18, 1, 1, 1).float()
        for mode, stride, window in modes:
            with self.subTest(mode=mode):
                cfg = compose(str(config_path), [f"hierarchy_mode={mode}"])
                self.assertEqual(cfg.tracking.evaluation.n_neighbors, 15)
                level = HierarchicalJEPA(cfg).levels[1]
                self.assertEqual((level.context, level.stride, level.window), (3, stride, window))
                level.encoder = _ReadWindow()
                starts = torch.arange(0, 18 - window + 1, stride)
                indices = starts[:, None] + torch.arange(window)
                observed = level.encode(states)[:, :, 0, -window:]
                torch.testing.assert_close(observed, states[:, indices, 0, 0, 0])
                if (stride, window) == (2, 3):
                    torch.testing.assert_close(observed[:, :-1, -1], observed[:, 1:, 0])

    def test_model_accepts_only_the_configured_video_tensor(self):
        model = HierarchicalJEPA(_config())
        video = torch.randn(2, 2, 18, 16, 16)
        with self.assertRaisesRegex(ValueError, "Expected a video tensor"):
            model({"context": video})
        with self.assertRaisesRegex(ValueError, "Expected 2 video channels"):
            model(torch.cat((video, video[:, :1]), dim=1))
        with self.assertRaises(TypeError):
            model(video, torch.zeros(2, 18, 1))

    def test_prefix_prediction_is_causal(self):
        level = HierarchicalJEPA(_config()).levels[1]
        states = torch.randn(2, 8, 16, 2, 2)
        prediction, target = level.forecast(states)
        perturbed = states.clone()
        perturbed[:, 2:] += 3
        revised, _ = level.forecast(perturbed)
        torch.testing.assert_close(prediction[:, :2], revised[:, :2])
        torch.testing.assert_close(target, states[:, 1:4])
        self.assertGreater((prediction[:, 2] - revised[:, 2]).abs().max().item(), 0)

    def test_sliding_context_pairs_match_legacy(self):
        model = HierarchicalJEPA(_config(mode="sliding", loss="vicreg", stride=3, window=3, context=5))
        self.assertEqual(model.state_counts(18, require_context=True), [18, 6])
        with self.assertRaisesRegex(ValueError, "Level 2 has 5 states and needs 6"):
            model.state_counts(17, require_context=True)
        states = torch.randn(1, 6, 16, 2, 2)
        level = model.levels[1]
        prediction, target = level.forecast(states)
        torch.testing.assert_close(prediction, level.predict(states[:, :-1]))
        torch.testing.assert_close(target, states[:, 5:])

    def test_latent_mlp_preserves_the_sampled_grid(self):
        cfg = _config()
        cfg.model.levels[1].encoder = "latent_mlp"
        level = HierarchicalJEPA(cfg).levels[1]
        states = torch.randn(2, 8, 16, 2, 3)
        encoded = level.encode(states)
        self.assertEqual(tuple(encoded.shape), (2, 4, 16, 2, 3))
        states[:, 1::2] += 5
        torch.testing.assert_close(level.encode(states), encoded)

    def test_frame_encoder_chunking_preserves_outputs_and_gradients(self):
        cfg = _config()
        cfg.model.checkpoint_encoder = True
        cfg.model.levels[0].encoder = "frame_cnn"
        cfg.model.levels[0].encoder_batch_size = 3
        level = HierarchicalJEPA(cfg).levels[0]
        frames = torch.randn(2, 4, 2, 16, 16, requires_grad=True)
        actual = level.encode(frames)
        expected = level.encoder(frames.flatten(0, 1)).unflatten(0, (2, 4))
        torch.testing.assert_close(actual, expected)
        actual_grad, = torch.autograd.grad(actual.square().mean(), frames)
        expected_grad, = torch.autograd.grad(expected.square().mean(), frames)
        torch.testing.assert_close(actual_grad, expected_grad)

    def test_upper_loss_trains_lower_encoder(self):
        for encoder in ("cnn", "latent_mlp"):
            with self.subTest(encoder=encoder):
                cfg = _config()
                cfg.model.levels[1].encoder = encoder
                model = HierarchicalJEPA(cfg)
                _, metrics = model(torch.randn(2, 2, 18, 16, 16))
                lower = next(model.levels[0].encoder.parameters())
                (grad,) = torch.autograd.grad(metrics["level_2/loss"], (lower,), retain_graph=True)
                self.assertGreater(grad.norm().item(), 0)
                metrics["loss"].backward()
                for level in model.levels:
                    for module in (level.encoder, level.predictor):
                        self.assertGreater(sum(p.grad.norm().item() for p in module.parameters()), 0)

    def test_sigreg_detects_constant_embeddings(self):
        torch.manual_seed(0)
        regularizer = SIGReg(projections=32, knots=17)
        normal = torch.randn(256, 8)
        collapsed = torch.zeros_like(normal)
        self.assertGreater(regularizer(collapsed).item(), regularizer(normal).item())

    def test_sigreg_scores_each_timestep_over_the_batch(self):
        regularizer = SIGReg(projections=8, knots=17)
        states = torch.randn(3, 5, 8)
        torch.manual_seed(17)
        grouped = regularizer(states)
        separate = []
        for timestep in states:
            torch.manual_seed(17)
            separate.append(regularizer(timestep))
        torch.testing.assert_close(grouped, torch.stack(separate).mean())


if __name__ == "__main__":
    unittest.main()
