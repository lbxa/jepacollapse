"""Exercise both JEPA training objectives with a small CPU batch."""

from pathlib import Path
import unittest

import torch

from physics_jepa.train_jepa import JepaTrainer
from physics_jepa.utils.hydra import compose


class JepaTests(unittest.TestCase):
    def test_training_step_with_each_loss(self):
        config = Path(__file__).resolve().parents[1] / "configs/train_shearflow_small.yaml"
        for loss in ("vicreg", "gaussian_matching"):
            with self.subTest(loss=loss):
                cfg = compose(str(config), [
                    "dataset.num_frames=4", "model.dims=[4,8,12,16]", "model.num_res_blocks=[1,1,1,1]",
                    f"+model.loss={loss}", "train.sim_coeff=3", "train.std_coeff=5", "train.cov_coeff=7",
                    "train.bcs_coeff=0.5", "train.num_slices=8",
                ])
                # Skip CUDA and dataset initialization, keeping the trainer's loss selection and step.
                trainer = JepaTrainer.__new__(JepaTrainer)
                trainer.cfg, trainer.train_cfg = cfg, cfg.train
                trainer.rank, trainer.world_size = "cpu", 1
                torch.manual_seed(17)
                components, criterion = trainer.get_model_components()
                encoder, predictor = components
                batch = {
                    key: torch.randn(2, cfg.dataset.num_chans, 4, 16, 16, requires_grad=True)
                    for key in ("context", "target")
                }
                prediction, terms = trainer.step(batch, components, criterion, "cpu")
                with torch.no_grad():
                    mse = (prediction - encoder(batch["target"])).square().mean()
                if loss == "vicreg":
                    torch.testing.assert_close(terms["repr_loss"], mse)
                    expected = 3 * mse + 5 * terms["std_loss"] + 7 * terms["cov_loss"]
                else:
                    torch.testing.assert_close(terms["sim_loss"], mse)
                    expected = 3 * mse + 0.5 * terms["bcs_loss"]
                torch.testing.assert_close(terms["loss"], expected)

                terms["loss"].backward()
                for tensor in (*batch.values(), *encoder.parameters(), *predictor.parameters()):
                    self.assertIsNotNone(tensor.grad)
                    self.assertTrue(tensor.grad.isfinite().all())
                for tensor in batch.values():
                    self.assertGreater(tensor.grad.norm().item(), 0)
