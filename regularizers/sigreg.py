"""Gaussian matching from helenqu/physical-representation-learning.

https://github.com/helenqu/physical-representation-learning/blob/bb77f7b5b506ba793ca7e746e1d0e3c12f70c0db/physics_jepa/model.py#L153-L211
"""

import torch
import torch.nn.functional as F
import torch.distributed as dist
from einops import rearrange


class SIGReg(torch.nn.Module):
    """Match two (batch, features) matrices to an isotropic Gaussian."""

    def __init__(self, num_slices=1024):
        super().__init__()
        self.num_slices = num_slices
        self.step = 0

    @staticmethod
    def epps_pulley(projections):
        """Measure the characteristic-function distance for each projection."""
        def all_reduce(values, op):
            if dist.is_available() and dist.is_initialized():
                op = dist.nn.ReduceOp.__dict__[op]
                dist.nn.all_reduce(values, op=op)
            return values

        frequencies = torch.linspace(-4, 4, 17, device=projections.device)
        gaussian_cf = torch.exp(-0.5 * frequencies**2)
        phase = projections.unsqueeze(2) * frequencies
        empirical_cf = (1j * phase).exp().mean(0)
        empirical_cf = all_reduce(empirical_cf, op="AVG")
        weighted_error = gaussian_cf * (empirical_cf - gaussian_cf).abs() ** 2
        return torch.trapz(weighted_error, frequencies, dim=1)

    def forward(self, x, y):
        views = torch.cat([x.unsqueeze(0), y.unsqueeze(0)], dim=0)
        with torch.no_grad():
            generator = torch.Generator(device=views.device)
            generator.manual_seed(self.step)
            shape = (views.size(2), self.num_slices)
            directions = torch.randn(shape, device=views.device, generator=generator)
            directions /= directions.norm(p=2, dim=0)
        projected_views = views @ directions
        self.step += 1
        return sum(self.epps_pulley(view).mean() for view in projected_views) / len(views)


class SIGRegLoss(torch.nn.Module):
    """Combine prediction MSE and SIGReg for (B, C, T, H, W) grids."""

    def __init__(self, sim_coeff, sigreg_coeff, num_slices=1024):
        super().__init__()
        self.sim_coeff = sim_coeff
        self.sigreg_coeff = sigreg_coeff
        self.num_slices = num_slices

    def forward(self, prediction, target):
        # The upstream grid loss starts the projection sequence at zero on every call.
        regularizer = SIGReg(num_slices=self.num_slices)
        prediction = rearrange(prediction, 'b c t h w -> b (t h w c)')
        target = rearrange(target, 'b c t h w -> b (t h w c)')
        sim_loss = F.mse_loss(prediction, target)
        sigreg_loss = regularizer(prediction, target)
        return {
            "loss": self.sim_coeff * sim_loss + self.sigreg_coeff * sigreg_loss,
            "sim_loss": sim_loss,
            "sigreg_loss": sigreg_loss,
        }
