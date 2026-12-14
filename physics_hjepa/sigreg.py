"""Sketched isotropic Gaussian regularization for encoder state vectors."""

import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F


class SIGReg(nn.Module):
    """Integrate projected empirical characteristic functions against a normal prior."""

    def __init__(self, projections, knots):
        super().__init__()
        if projections < 1 or knots < 2:
            raise ValueError("SIGReg needs positive projections and at least two integration knots.")
        self.projections = projections
        t = torch.linspace(0, 3, knots)
        gaussian = torch.exp(-t.square() / 2)
        weights = torch.full_like(t, 6 / (knots - 1))
        weights[[0, -1]] *= 0.5
        self.register_buffer("t", t)
        self.register_buffer("gaussian", gaussian)
        self.register_buffer("weights", weights * gaussian)

    def forward(self, vectors):
        """Score samples in each (..., samples, features) group independently."""
        n, channels = vectors.shape[-2:]
        directions = F.normalize(torch.randn(channels, self.projections, device=vectors.device), dim=0)
        distributed = self.training and dist.is_initialized() and dist.get_world_size() > 1
        if distributed:
            dist.broadcast(directions, src=0)

        phase = (vectors.float() @ directions).unsqueeze(-1) * self.t
        sums = torch.stack((phase.cos().sum(dim=-3), phase.sin().sum(dim=-3)))
        if distributed:
            world_size = dist.get_world_size()
            global_sums = sums.detach().clone()
            dist.all_reduce(global_sums)
            # Use the global statistic forward and compensate for DDP's gradient average backward.
            sums = global_sums + world_size * (sums - sums.detach())
            n *= world_size
        real, imaginary = sums / n
        distance = (real - self.gaussian).square() + imaginary.square()
        return n * (distance @ self.weights).mean()
