"""Regularizers shared by JEPA and H-JEPA."""

from .sigreg import SIGReg, SIGRegLoss
from .vicreg import VICReg

__all__ = ["VICReg", "SIGReg", "SIGRegLoss"]

# Preserve the original physics_jepa imports, defaults, and metric names.
BCS = SIGReg


def vicreg_loss_3d(x, y, sim_coeff, std_coeff, cov_coeff, n_chunks=10, num_groups=1,
                   fp32_stats=False, zscore_for_cov=False, adaptive_cov_scale=False):
    return VICReg(
        sim_coeff, std_coeff, cov_coeff, n_chunks=n_chunks, num_groups=num_groups,
        fp32_stats=fp32_stats, zscore_for_cov=zscore_for_cov, adaptive_cov_scale=adaptive_cov_scale,
    )(x, y)


def vicreg_loss(x, y, sim_coeff, std_coeff, cov_coeff, num_groups=8, fp32_stats=True,
                zscore_for_cov=False, adaptive_cov_scale=False):
    return VICReg(
        sim_coeff, std_coeff, cov_coeff, num_groups=num_groups,
        fp32_stats=fp32_stats, zscore_for_cov=zscore_for_cov, adaptive_cov_scale=adaptive_cov_scale,
    ).feature_loss(x, y)


def vicreg_loss_bcs(x, y, sim_coeff, bcs_coeff, num_slices=1024):
    terms = SIGRegLoss(sim_coeff, sigreg_coeff=bcs_coeff, num_slices=num_slices)(x, y)
    terms["bcs_loss"] = terms.pop("sigreg_loss")
    return terms
