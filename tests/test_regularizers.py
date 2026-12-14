import unittest
from unittest.mock import patch

import torch

from physics_jepa import model
from regularizers import SIGReg, SIGRegLoss, VICReg


def _reference_grids():
    x = torch.tensor([0., 0.5, 1.5, -0.5, 0.75, -1., 1., 0.25])
    y = torch.tensor([0.25, -1., 0.5, 0., -0.25, 0.5, 1.25, -0.5])
    return x.reshape(2, 2, 2, 1, 1).requires_grad_(), y.reshape(2, 2, 2, 1, 1).requires_grad_()


def _check_reference(terms, inputs, expected, gradients):
    # Captured from physics_jepa/model.py at 29d9e09, before either loss was extracted.
    torch.testing.assert_close(terms, {key: torch.tensor(value) for key, value in expected.items()},
                               rtol=1e-6, atol=1e-7)
    actual = torch.autograd.grad(terms["loss"], inputs)
    torch.testing.assert_close(torch.stack(actual).flatten(1), torch.tensor(gradients), rtol=1e-6, atol=1e-7)


class RegularizerTests(unittest.TestCase):
    def test_vicreg_original_terms_and_gradients(self):
        x, y = _reference_grids()
        # Fix the two chunks independently of the installed PyTorch random generator.
        with patch("torch.randperm", return_value=torch.tensor([2, 0, 3, 1])):
            terms = VICReg(2, 40, 3, n_chunks=2)(x, y)
        _check_reference(terms, (x, y), {
            "loss": 25.76972580, "repr_loss": 0.9296875, "std_loss": 0.57798338, "cov_loss": 0.263671875,
            "std_loss_x": 0.28118336, "std_loss_y": 0.29680002,
            "cov_loss_x": 0.17578125, "cov_loss_y": 0.087890625,
        }, [
            [2.23348665, -1.11696529, -1.78706503, 0.98348665, -1.85848665, 1.11696529, 2.16206503, -0.85848665],
            [-2.16206503, 1.46852779, 1.85848665, -1.40425253, 1.78706503, -1.46852779, -2.23348665, 1.27925253],
        ])

    def test_sigreg_original_terms_and_gradients(self):
        x, y = _reference_grids()
        terms = SIGRegLoss(sim_coeff=2, sigreg_coeff=0.5, num_slices=3)(x, y)
        _check_reference(terms, (x, y), {
            "loss": 2.22134352, "sim_loss": 0.9296875, "sigreg_loss": 0.72393721,
        }, [
            [-0.02909510, 0.71565396, 0.61143148, -0.22300999, 0.59345645, -0.72223127, -0.07645062, 0.35973153],
            [0.20356566, -0.72928566, -0.45597199, 0.23936951, -0.48152363, 0.70815879, 0.18196437, -0.34525332],
        ])

        views = [grid.transpose(1, 2).flatten(1) for grid in (x, y)]
        penalty = SIGReg(num_slices=3)
        sequence = torch.stack([penalty(*views) for _ in range(3)])
        torch.testing.assert_close(sequence, torch.tensor([0.72393721, 0.27655768, 0.54281896]))

    def test_reference_model_uses_shared_vicreg(self):
        _, _, loss = model.get_model_and_loss_cnn([4, 8, 12, 16], [1, 1, 1, 1], num_frames=4)
        grids = [torch.randn(4, 8, 3, 2, 2) for _ in range(2)]
        criterion = VICReg(sim_coeff=25, std_coeff=25, cov_coeff=1, n_chunks=5)
        torch.manual_seed(17)
        expected = loss(*grids)
        torch.manual_seed(17)
        torch.testing.assert_close(criterion(*grids), expected, rtol=0, atol=0)

    def test_vicreg_single_chunk_matches_feature_loss(self):
        x, y = (torch.randn(4, 8, 3, 2, 2, requires_grad=True) for _ in range(2))
        criterion = VICReg(2, 40, 2, n_chunks=1, num_groups=2, zscore_for_cov=True, adaptive_cov_scale=True)
        torch.manual_seed(17)
        terms = criterion(x, y)
        torch.manual_seed(17)
        order = torch.randperm(4 * 3 * 2 * 2)
        rows = [grid.permute(0, 2, 3, 4, 1).reshape(-1, 8)[order] for grid in (x, y)]
        torch.testing.assert_close(tuple(terms.values()), criterion.feature_loss(*rows))
        expected = 2 * terms["repr_loss"] + 40 * terms["std_loss"] + 2 * terms["cov_loss"]
        torch.testing.assert_close(terms["loss"], expected)
        for grad in torch.autograd.grad(terms["loss"], (x, y)):
            self.assertTrue(grad.isfinite().all())

    def test_gaussian_matching_uses_upstream_two_view_api(self):
        self.assertIs(model.BCS, SIGReg)
        torch.manual_seed(0)
        normal = torch.randn(256, 8)
        collapsed = torch.zeros_like(normal)
        regularizer = SIGReg(num_slices=32)
        self.assertGreater(regularizer(collapsed, collapsed).item(), regularizer(normal, normal).item())
        self.assertEqual(regularizer.step, 2)

    def test_gaussian_matching_grid_loss(self):
        torch.manual_seed(17)
        x, y = (torch.randn(4, 8, 3, 2, 2, requires_grad=True) for _ in range(2))
        criterion = SIGRegLoss(sim_coeff=2, sigreg_coeff=0.5, num_slices=8)
        terms = criterion(x, y)
        views = [grid.permute(0, 2, 3, 4, 1).flatten(1) for grid in (x, y)]
        penalty = SIGReg(num_slices=8)(*views)
        mse = (x - y).square().mean()
        torch.testing.assert_close(terms["sim_loss"], mse)
        torch.testing.assert_close(terms["sigreg_loss"], penalty)
        torch.testing.assert_close(terms["loss"], 2 * mse + 0.5 * penalty)
        torch.testing.assert_close(criterion(x, y), terms, rtol=0, atol=0)
        legacy = model.vicreg_loss_bcs(x, y, sim_coeff=2, bcs_coeff=0.5, num_slices=8)
        torch.testing.assert_close(legacy["bcs_loss"], penalty)
        for grad in torch.autograd.grad(terms["sigreg_loss"], (x, y)):
            self.assertTrue(grad.isfinite().all())
            self.assertGreater(grad.norm().item(), 0)
