"""Sliced variance loss from the seed-1 SVReg experiments."""

import torch
import torch.nn.functional as F


def svreg_loss(context, target, prediction, cfg):
    # Pool encoder activations over batch and spatial/temporal positions.
    samples = torch.cat(
        [embedding.movedim(1, -1).flatten(0, -2) for embedding in (context, target)],
        dim=0,
    ).float()
    centered = samples - samples.mean(dim=0)
    channels = samples.shape[-1]
    directions = F.normalize(
        torch.randn(channels, cfg.num_slices, device=samples.device), dim=0,
    )
    # Compute projected variances without materializing all projected samples.
    covariance = centered.T @ centered / samples.shape[0]
    variances = (directions * (covariance @ directions)).sum(dim=0)
    projected_std = (variances.clamp_min(0) + 1e-8).sqrt()
    regularizer = F.relu(cfg.svreg_floor - projected_std).square().mean()
    prediction_loss = F.mse_loss(prediction.float(), target.float())
    return {
        "loss": cfg.sim_coeff * prediction_loss + cfg.svreg_coeff * regularizer,
        "repr_loss": prediction_loss,
        "svreg_loss": regularizer,
        "projected_std_mean": projected_std.mean(),
    }
