"""Check the video state hierarchy and its training objective."""

from copy import deepcopy
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from omegaconf import OmegaConf
from ruamel.yaml import YAML
import torch

from eval.score import MAX_DIM
from eval.tracking import config_snapshot
from physics_hjepa.export_embeddings import encode
from physics_hjepa.hjepa import HierarchicalJEPA
from physics_hjepa.run_config import load_run
from physics_hjepa.train_hjepa import probe_shape, training_loader
from physics_jepa.model import vicreg_loss_3d
from physics_jepa.utils.hydra import compose
from regularizers import VICReg


def _config(*, stride=2, window=1, context=3, mode="teacher_forced"):
    return OmegaConf.create({
        "dataset": {"num_frames": 9, "num_chans": 2},
        "model": {
            "dims": [4, 8, 12, 16],
            "num_res_blocks": [1, 1, 1, 1],
            "loss": "vicreg",
            "prediction_mode": mode,
            "levels": [
                {"window": 1, "stride": 1, "context": 3},
                {"window": window, "stride": stride, "context": context},
            ],
        },
        "train": {"sim_coeff": 2, "std_coeff": 40, "cov_coeff": 2},
    })


class HierarchyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    @staticmethod
    def compressed_config(*overrides):
        config = Path(__file__).resolve().parents[1] / "configs/train_activematter_hjepa.yaml"
        return compose(str(config), overrides)

    def test_production_loader_and_encoder_defaults(self):
        cfg = self.compressed_config()
        loader = training_loader(range(16), cfg.train)
        self.assertEqual((loader.num_workers, loader.prefetch_factor), (4, 2))
        self.assertEqual((loader.batch_size, cfg.train.accumulation), (2, 4))
        first = HierarchicalJEPA(cfg).levels[0]
        self.assertFalse(first.checkpoint_encoder)
        self.assertEqual(first.encoder_batch_size, 8)

    def test_latent_convolution_combines_windows_at_the_configured_stride(self):
        cfg = _config(window=4, stride=2)
        cfg.dataset.num_frames = 10
        cfg.model.levels[1].encoder = "latent_conv"
        cfg.model.levels[1].channels = 8
        upper = HierarchicalJEPA(cfg).levels[1]
        states = torch.randn(2, 10, 16, 4, 4)
        self.assertEqual(upper.encode(states).shape, (2, 4, 8, 4, 4))

    def test_unknown_encoder_is_a_configuration_error(self):
        cfg = _config()
        cfg.model.levels[1].encoder = "latent_typo"
        with self.assertRaisesRegex(ValueError, "Unknown H-JEPA encoder 'latent_typo'"):
            HierarchicalJEPA(cfg)

    def test_unknown_prediction_mode_is_a_configuration_error(self):
        with self.assertRaisesRegex(ValueError, "Set model.prediction_mode"):
            HierarchicalJEPA(_config(mode="teacher_typo"))

    def test_selected_cnn_windows_keep_their_original_positions(self):
        upper = HierarchicalJEPA(_config(window=3, stride=2)).levels[1]
        states = torch.randn(2, 9, 16, 2, 3)
        selected = upper.encode(states, keep=[1, 3])
        dense = upper.encode(states)
        torch.testing.assert_close(selected[:, [1, 3]], dense[:, [1, 3]])
        self.assertEqual(selected[:, [0, 2]].count_nonzero().item(), 0)

    def test_standalone_files_can_be_copied_and_renamed(self):
        configs = Path(__file__).resolve().parents[1] / "configs"
        single = Path(self.enterContext(TemporaryDirectory())) / "run.yaml"
        files = [*configs.glob("e001/*/*.yaml"), *configs.glob("e003/*.yaml"),
                 *configs.glob("e004_e005/*.yaml"), *configs.glob("e010/*.yaml"),
                 configs / "train_activematter_hjepa.yaml",
                 configs / "hjepa_smoke.yaml"]
        self.assertEqual(len(files), 52)
        outputs = set()
        for path in files:
            with self.subTest(path=path):
                self.assertFalse(path.is_symlink())
                shutil.copyfile(path, single)
                raw = YAML(typ="safe").load(single)
                self.assertNotIn("defaults", raw)
                self.assertNotIn("${", single.read_text())
                if "experiment_ids" in raw:
                    cfg = load_run(single)
                    self.assertEqual(config_snapshot(cfg), raw)
                    self.assertEqual(cfg.train.probe_all_levels, raw["train"].get("probe_all_levels", False))
                    output = f"seed{cfg.train.seed}/{cfg.experiment}"
                else:
                    cfg = compose(str(single))
                    self.assertEqual(OmegaConf.to_container(cfg, resolve=True), raw)
                    output = cfg.out_path
                self.assertNotIn(output, outputs)
                outputs.add(output)
                self.assertEqual(len(HierarchicalJEPA(cfg).levels), len(raw["model"]["levels"]))

    def test_e001_standard_and_rapid_schedules(self):
        # Lower window, lower context, upper stride, upper context, history in frames.
        cases = [
            (2, 3, 2, 3, [6, 10]), (2, 3, 2, 6, [6, 22]),
            (2, 11, 2, 3, [22, 10]), (2, 11, 2, 6, [22, 22]),
            (2, 3, None, None, [6]), (2, 11, None, None, [22]),
            (2, 3, 2, 2, [6, 6]), (2, 3, 2, 5, [6, 18]),
            (2, 3, 4, 3, [6, 18]), (6, 3, 4, 3, [10, 22]),
        ]
        configs = Path(__file__).resolve().parents[1] / "configs"
        baseline = self.compressed_config()
        for window, context, stride, upper_context, histories in cases:
            label = f"l1-w{window}s2c{context}"
            if stride is not None:
                label += f"_l2-w1s{stride}c{upper_context}"
            with self.subTest(label=label):
                cfg = compose(str(configs / "e001/standard" / f"{label}.yaml"))
                rapid = compose(str(configs / "e001/rapid" / f"{label}.yaml"))
                self.assertEqual(cfg, compose(str(configs / "train_hjepa_screen.yaml"), [f"screen={label}"]))
                self.assertEqual(rapid, compose(str(configs / "train_hjepa_rapid.yaml"), [f"screen={label}"]))
                self.assertEqual((cfg.experiment, rapid.experiment), (label, label))
                self.assertEqual((Path(cfg.out_path).name, Path(rapid.out_path).name), (label, label))
                self.assertEqual((cfg.dataset.offset, rapid.dataset.offset), (1, 8))
                self.assertEqual(cfg.train, rapid.train)
                self.assertEqual((cfg.train.num_workers, cfg.train.prefetch_factor), (4, 2))
                self.assertEqual((cfg.train.num_epochs, cfg.train.warmup_epochs), (2, 1))
                self.assertEqual((cfg.train.probe_every, cfg.train.collapse_every), (None, "probes"))
                self.assertNotEqual(rapid.results_path, cfg.results_path)
                expected = deepcopy(baseline.model)
                expected.levels[0].window = window
                expected.levels[0].context = context
                if stride is None:
                    expected.levels.pop()
                else:
                    expected.levels[1].stride = stride
                    expected.levels[1].context = upper_context
                self.assertEqual(cfg.model, expected)
                self.assertEqual(rapid.model, expected)
                span, step = 1, 1
                for level, history in zip(cfg.model.levels, histories, strict=True):
                    span += (level.window - 1) * step
                    step *= level.stride
                    self.assertEqual(span + (level.context - 1) * step, history)
                self.assertEqual(probe_shape(cfg, (224, 224)), (6 if window == 6 else 8, 8, 4, 4))

    def test_probe_shape_validated_before_training(self):
        cfg = self.compressed_config()
        self.assertEqual(probe_shape(cfg, (224, 224)), (8, 8, 4, 4))
        cfg.dataset.num_frames = 17
        with self.assertRaisesRegex(ValueError, "Level 1 would skip input states"):
            probe_shape(cfg, (224, 224))
        cfg.dataset.num_frames = 18
        with self.assertRaisesRegex(ValueError, "1152 features.*1024"):
            probe_shape(cfg, (224, 224))

    @torch.inference_mode()
    def test_upper_encoder_is_nonlinear_and_predicts_at_stride_two(self):
        model = HierarchicalJEPA(self.compressed_config()).eval()
        first, upper = model.levels
        self.assertEqual((upper.window, upper.stride), (1, 2))
        self.assertIsNot(first.predictor, upper.predictor)
        x, y = torch.randn(2, 1, 8, first.channels, 4, 4)
        encoded = upper.encode(x)
        midpoint = upper.encode((x + y) / 2)
        self.assertFalse(torch.allclose(midpoint, (encoded + upper.encode(y)) / 2))
        x[:, 1::2] = y[:, 1::2]
        torch.testing.assert_close(upper.encode(x), encoded)

    @torch.inference_mode()
    def test_default_grid_uses_every_frame_and_spatial_position(self):
        cfg = self.compressed_config()
        model = HierarchicalJEPA(cfg).eval()
        first, upper = model.levels
        video = torch.randn(1, cfg.dataset.num_chans, 16, 224, 224)
        frames = first.encode_frames(video.transpose(1, 2))
        self.assertEqual(frames.shape, (1, 16, 128, 14, 14))
        lower = first.frame_states(frames)
        top = upper.encode_frames(lower)
        self.assertEqual(lower.shape, (1, 8, 8, 4, 4))
        self.assertEqual(top.shape, (1, 8, 8, 4, 4))
        self.assertEqual(top.flatten(1).size(1), MAX_DIM)
        torch.testing.assert_close(top[:, ::2], upper.encode(lower))
        torch.testing.assert_close(top[:, 1::2], upper.encode(lower[:, 1:]))
        self.assertEqual(model.state_counts(32, require_context=True), [16, 8])

        # Swapping two inputs inside the first block must change only that block.
        swapped = frames.clone()
        swapped[:, :2] = frames[:, :2].flip(1)
        reordered = upper.encode_frames(first.frame_states(swapped))
        self.assertFalse(torch.allclose(top[:, 0], reordered[:, 0]))
        torch.testing.assert_close(top[:, 1:], reordered[:, 1:])
        reflected = upper.encode_frames(first.frame_states(frames.flip(-1)))
        self.assertFalse(torch.allclose(top, reflected))

    def test_compression_is_trained_end_to_end_and_causal(self):
        cfg = self.compressed_config("model.dims=[4,8,12,16]", "model.num_res_blocks=[1,1,1,1]",
                                     "dataset.resolution=40", "dataset.num_chans=2")
        model = HierarchicalJEPA(cfg)
        video = torch.randn(2, 2, 32, 40, 40)
        first, upper = model.levels
        with patch("torch.randint", side_effect=[torch.tensor(9), torch.tensor(1)]):
            _, terms = model(video)
        terms["level_2/loss"].backward()
        for module in (first.encoder, first.compression, upper.encoder):
            for parameter in module.parameters():
                self.assertTrue(torch.isfinite(parameter.grad).all())
                self.assertGreater(parameter.grad.norm().item(), 0)

        model.eval()
        context, future = video.chunk(2, dim=2)
        observed = list(encode(model, context))
        diagnostics = list(encode(model, context, future))
        full = model.encode(video)
        for level, (states, forecast) in enumerate(diagnostics):
            torch.testing.assert_close(states, observed[level][0])
            torch.testing.assert_close(forecast[:2], model.levels[level].forecast(full[level]))
        torch.testing.assert_close(observed[1][0], upper.encode_frames(observed[0][0]))

        # Every space-time location can influence the exported descriptor.
        grids = torch.randn(1, 16, 16, 14, 14, requires_grad=True)
        embedding = upper.encode_frames(first.frame_states(grids)).flatten(1)
        grad, = torch.autograd.grad(embedding.square().sum(), grids)
        self.assertTrue((grad.abs().sum(dim=2) > 0).all())

    def test_compressed_crops_match_dense_grids(self):
        cfg = self.compressed_config("model.dims=[4,8,12,16]", "model.num_res_blocks=[1,1,1,1]",
                                     "dataset.resolution=40", "dataset.num_chans=2")
        model = HierarchicalJEPA(cfg)
        video = torch.randn(2, 2, 32, 40, 40)
        lower, upper = model.encode(video)
        with patch("torch.randint", side_effect=[torch.tensor(12), torch.tensor(1)]):
            selected = model.encode(video, sample_crops=True)
        torch.testing.assert_close(selected[0], lower[:, 12:16])
        torch.testing.assert_close(selected[1], upper[:, 1:5])

    def test_model_accepts_only_the_configured_video_tensor(self):
        model = HierarchicalJEPA(_config())
        video = torch.randn(2, 2, 18, 16, 16)
        with self.assertRaisesRegex(ValueError, "Expected a video tensor"):
            model({"context": video})
        with self.assertRaisesRegex(ValueError, "Expected 2 video channels"):
            model(torch.cat((video, video[:, :1]), dim=1))
        with self.assertRaises(TypeError):
            model(video, torch.zeros(2, 18, 1))

    @torch.inference_mode()
    def test_diagnostics_keep_future_frames_out_of_probe_features(self):
        context = torch.randn(2, 2, 9, 16, 16)
        target = torch.randn_like(context)
        for mode in ("teacher_forced", "sliding"):
            with self.subTest(mode=mode):
                model = HierarchicalJEPA(_config(mode=mode, window=3, stride=2)).eval()
                observed = model.encode(context)
                full = model.encode(torch.cat((context, target), dim=2))
                for i, (grids, forecast) in enumerate(encode(model, context, target)):
                    torch.testing.assert_close(grids, observed[i])
                    pred, truth, persistence = forecast
                    torch.testing.assert_close((pred, truth), model.levels[i].forecast(full[i]))
                    start = 1 if mode == "teacher_forced" else model.levels[i].context
                    torch.testing.assert_close(persistence, full[i][:, start - 1:start - 1 + truth.size(1)])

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

    def test_teacher_forced_crops_match_dense_loss_and_gradients(self):
        # The reference draws one start per level, shared across the batch.
        cfg = _config()
        cfg.model.levels[0].encoder = "frame_cnn"
        cfg.model.levels[1].encoder = "latent_mlp"
        model = HierarchicalJEPA(cfg)
        video = torch.randn(2, 2, 18, 16, 16, requires_grad=True)
        first, second = model.levels
        seen = []
        hook = first.encoder.register_forward_pre_hook(lambda _, args: seen.append(args[0].detach()))
        self.addCleanup(hook.remove)
        # Last valid crop in the lower stream, nonzero offset in the upper one.
        with patch("torch.randint", side_effect=[torch.tensor(14), torch.tensor(2)]) as draw:
            torch.manual_seed(42)
            pred, metrics = model(video)
        self.assertEqual([c.args for c in draw.call_args_list], [(15, ()), (6, ())])
        needed = [4, 6, 8, 10, 14, 15, 16, 17]
        torch.testing.assert_close(torch.cat(seen), video.transpose(1, 2)[:, needed].flatten(0, 1))

        torch.manual_seed(42)
        lower, upper = model.encode(video)
        expected_loss = 0
        for level, crop in ((first, lower[:, 14:18]), (second, upper[:, 2:6])):
            expected, truth = level.forecast(crop)
            torch.testing.assert_close(truth, crop[:, 1:])
            expected_loss += level.vicreg(expected.transpose(1, 2), truth.transpose(1, 2))["loss"]
        torch.testing.assert_close(pred, expected)
        torch.testing.assert_close(metrics["loss"], expected_loss)
        params = (video, *model.parameters())
        actual_grads = torch.autograd.grad(metrics["loss"], params)
        expected_grads = torch.autograd.grad(expected_loss, params)
        torch.testing.assert_close(actual_grads, expected_grads)

    def test_minimal_clip_crops_only_lower_level_and_keeps_upper_windows(self):
        model = HierarchicalJEPA(_config(window=3, stride=2))
        video = torch.randn(2, 2, 9, 16, 16)
        with patch("torch.randint", return_value=torch.tensor(5)) as draw:
            pred, _ = model(video)
        draw.assert_called_once_with(6, (), generator=None)
        lower, upper = model.encode(video)
        expected, _ = model.levels[1].forecast(upper)
        torch.testing.assert_close(pred, expected)
        self.assertEqual((lower.size(1), upper.size(1)), (9, 4))

    def test_sliding_is_the_last_prediction_of_each_complete_prefix(self):
        model = HierarchicalJEPA(_config(mode="sliding"))
        reference = HierarchicalJEPA(_config(mode="teacher_forced"))
        reference.load_state_dict(model.state_dict())
        video = torch.randn(2, 2, 18, 16, 16)
        with patch("torch.randint", side_effect=AssertionError("sliding must use every window")):
            final, _ = model(video)
        for level, teacher, states in zip(model.levels, reference.levels, model.encode(video), strict=True):
            pred, truth = level.forecast(states)
            expected = []
            for start in range(states.size(1) - level.context):
                window = states[:, start:start + level.context + 1]
                prefix, _ = teacher.forecast(window)
                expected.append(prefix[:, -1])
            torch.testing.assert_close(pred, torch.stack(expected, dim=1))
            torch.testing.assert_close(truth, states[:, level.context:])
        torch.testing.assert_close(final, pred)

    def test_sliding_context_pairs_match_legacy(self):
        model = HierarchicalJEPA(_config(mode="sliding", stride=3, window=3, context=5))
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

    def test_each_level_applies_its_vicreg_weights(self):
        cfg = _config()
        cfg.model.levels[0].encoder = "frame_cnn"
        cfg.model.levels[1].encoder = "latent_mlp"
        cfg.model.levels[1].update({"sim_coeff": 7, "std_coeff": 5, "cov_coeff": 3})
        model = HierarchicalJEPA(cfg).eval()
        video = torch.randn(2, 2, 18, 16, 16, requires_grad=True)
        # Replay the reference loss's random partition of spatial and temporal samples.
        torch.manual_seed(17)
        _, metrics = model(video)
        torch.manual_seed(17)
        expected = {}
        weights = [(2, 40, 2), (7, 5, 3)]
        for i, (level, states, coeffs) in enumerate(zip(model.levels, model.encode(video), weights, strict=True), 1):
            self.assertIsInstance(level.vicreg, VICReg)
            prediction, target = level.forecast(states)
            reference = vicreg_loss_3d(
                prediction.transpose(1, 2), target.transpose(1, 2), *coeffs, n_chunks=5,
            )
            expected.update({f"level_{i}/{key}": value for key, value in reference.items()})
        expected["loss"] = expected["level_1/loss"] + expected["level_2/loss"]
        torch.testing.assert_close(metrics, expected)
        actual_grad, = torch.autograd.grad(metrics["loss"], video)
        expected_grad, = torch.autograd.grad(expected["loss"], video)
        torch.testing.assert_close(actual_grad, expected_grad)


if __name__ == "__main__":
    unittest.main()
