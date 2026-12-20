"""Reference VICReg losses for feature matrices and spatiotemporal grids."""

from collections import defaultdict

import torch
import torch.nn.functional as F
from einops import rearrange


class VICReg(torch.nn.Module):
    """Prediction, variance, and covariance losses for a pair of feature grids."""

    def __init__(
        self, sim_coeff, std_coeff, cov_coeff, n_chunks=10, num_groups=1,
        fp32_stats=False, zscore_for_cov=False, adaptive_cov_scale=False,
    ):
        super().__init__()
        self.sim_coeff = sim_coeff
        self.std_coeff = std_coeff
        self.cov_coeff = cov_coeff
        self.n_chunks = n_chunks
        self.num_groups = num_groups
        self.fp32_stats = fp32_stats
        self.zscore_for_cov = zscore_for_cov
        self.adaptive_cov_scale = adaptive_cov_scale

    def forward(self, x, y, *, generator=None):
        """Average the loss terms over shuffled chunks of (B, C, T, H, W) grids."""

        # Flatten to (N, C) where N = B*T*H*W
        x = rearrange(x, 'b c t h w -> (b t h w) c')
        y = rearrange(y, 'b c t h w -> (b t h w) c')

        N = x.shape[0]

        # Shuffle rows to decorrelate neighborhoods, then chunk
        shuffle_idx = torch.randperm(N, device=x.device, generator=generator)
        x_shuffled = x[shuffle_idx]
        y_shuffled = y[shuffle_idx]

        n_chunks = max(1, int(self.n_chunks))
        x_chunks = x_shuffled.chunk(n_chunks, dim=0)
        y_chunks = y_shuffled.chunk(n_chunks, dim=0)

        # Return mean over chunks
        losses = defaultdict(list)
        for x_chunk, y_chunk in zip(x_chunks, y_chunks):
            out = self.feature_loss(x_chunk, y_chunk)
            (loss, repr_loss, std_loss, cov_loss,
             std_loss_x, std_loss_y, cov_loss_x, cov_loss_y) = out

            losses['loss'].append(loss)
            losses['repr_loss'].append(repr_loss)
            losses['std_loss'].append(std_loss)
            losses['cov_loss'].append(cov_loss)
            losses['std_loss_x'].append(std_loss_x)
            losses['std_loss_y'].append(std_loss_y)
            losses['cov_loss_x'].append(cov_loss_x)
            losses['cov_loss_y'].append(cov_loss_y)

        return {k: torch.stack(v).mean() for k, v in losses.items()}

    def feature_loss(self, x, y):
        """Compute the reference loss tuple for two unshuffled (N, C) matrices."""
        N, C = x.shape
        num_groups = self.num_groups
        assert C % num_groups == 0, f"C={C} must be divisible by num_groups={num_groups}"
        Cg = C // num_groups

        def off_diagonal(m):
            n, m_ = m.shape
            assert n == m_
            return m.flatten()[:-1].view(n - 1, n + 1)[:, 1:].flatten()

        # ---- representation loss (keep in original dtype) ----
        repr_loss = F.mse_loss(x, y)

        # For stats, optionally upcast to fp32 for stability
        xs = x.float() if self.fp32_stats else x
        ys = y.float() if self.fp32_stats else y

        # Center
        xs = xs - xs.mean(dim=0)
        ys = ys - ys.mean(dim=0)

        # Variance
        std_x = torch.sqrt(xs.var(dim=0, unbiased=False) + 1e-4)
        std_y = torch.sqrt(ys.var(dim=0, unbiased=False) + 1e-4)
        std_loss_x = torch.mean(F.relu(1.0 - std_x)) / 2.0
        std_loss_y = torch.mean(F.relu(1.0 - std_y)) / 2.0
        std_loss = std_loss_x + std_loss_y

        # ---- (optional) z-score before covariance so cov ~ correlations ----
        if self.zscore_for_cov:
            sx = std_x.detach().clamp_min(1e-3)
            sy = std_y.detach().clamp_min(1e-3)
            xs = xs / sx
            ys = ys / sy

        # ---- group-wise covariance ----
        cov_loss_x = xs.new_tensor(0.0)
        cov_loss_y = ys.new_tensor(0.0)

        # Optional: adapt cov weight when N is small relative to Cg
        # scale ~ 1 when N >= 8*Cg, smaller otherwise
        if self.adaptive_cov_scale:
            scale = min(1.0, float(N) / float(8 * Cg))
        else:
            scale = 1.0

        for g in range(num_groups):
            xg = xs[:, g*Cg:(g+1)*Cg]
            yg = ys[:, g*Cg:(g+1)*Cg]

            # covariance within group (unbiased=False to match above var)
            cov_xg = (xg.T @ xg) / max(1, (N - 1))
            cov_yg = (yg.T @ yg) / max(1, (N - 1))

            cov_loss_x = cov_loss_x + off_diagonal(cov_xg).pow_(2).sum().div(Cg)
            cov_loss_y = cov_loss_y + off_diagonal(cov_yg).pow_(2).sum().div(Cg)

        cov_loss_x = cov_loss_x / num_groups
        cov_loss_y = cov_loss_y / num_groups
        cov_loss = scale * (cov_loss_x + cov_loss_y)

        total_loss = (
            self.sim_coeff * repr_loss
            + self.std_coeff * std_loss
            + self.cov_coeff * cov_loss
        )

        return total_loss, repr_loss, std_loss, cov_loss, std_loss_x, std_loss_y, cov_loss_x, cov_loss_y
