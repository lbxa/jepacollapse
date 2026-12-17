"""Clip-level and run-level anti-collapse terms for the reference JEPA (E008).

The reference VICReg acts on every spatial position of the encoder map. The probe reads clip-level vectors, so these
terms act on clips instead:

* ``PooledQueueTerms``: VICReg's variance and covariance on the spatial mean of each predicted and target map
  (the batch-64 "pooled terms" recipe, ported unchanged from our earlier repository).
* ``RunLevelTerms``: an InfoNCE term and a persistence term on projected clip statistics. The two clips of one
  training item (a 16-frame context and the next 16 frames) come from the same trajectory and form the positive
  pair. Other clips, and a queue of recent clips, are the negatives.

With a micro-batch of 4 clips, variances and covariances over the micro-batch alone are noise, so the statistics
also use a queue of recent clip vectors stored without gradient (as MoCo does for negatives). The trainer divides
each micro-batch loss by the number of accumulation steps. A queue-based variance or covariance gives each live
clip about the gradient it would get in one large batch, so after that division it would be ``accum_steps`` times
weaker; those terms are multiplied by ``accum_steps`` to undo this. Per-clip averages (InfoNCE, the persistence
mismatch) are already averaged correctly by the division and are not rescaled.
"""

import torch
import torch.nn.functional as F


def spatial_stats(feature_map: torch.Tensor) -> torch.Tensor:
    """(B, C, ...) -> (B, 2C): each channel's mean and standard deviation over every axis after the channels."""
    flat = feature_map.float().flatten(2)
    return torch.cat([flat.mean(-1), flat.std(-1, unbiased=False)], dim=1)


def std_cov_terms(rows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """VICReg's formulas on (n, d) rows: mean hinge relu(1 - std) / 2 and squared off-diagonal covariances / d."""
    centered = rows - rows.mean(dim=0)
    std = torch.sqrt(centered.var(dim=0, unbiased=False) + 1e-4)
    cov = centered.T @ centered / max(1, centered.shape[0] - 1)
    off_diagonal = cov - torch.diag(torch.diagonal(cov))
    return F.relu(1.0 - std).mean() / 2.0, off_diagonal.pow(2).sum() / centered.shape[1]


class ClipQueue:
    """The most recent ``size`` clip vectors, newest first, stored without gradient."""

    def __init__(self, size: int):
        self.size = size
        self.values: torch.Tensor | None = None

    def with_live(self, live: torch.Tensor) -> torch.Tensor:
        """Live rows (with gradient) followed by the queued rows."""
        return live if self.values is None else torch.cat([live, self.values.to(live.device)], dim=0)

    def push(self, live: torch.Tensor) -> None:
        self.values = self.with_live(live.detach())[: self.size] if self.size > 0 else None


class PooledQueueTerms:
    """Variance and covariance on the spatial means of predicted and target maps, over live clips plus a queue."""

    def __init__(self, std_weight: float, cov_weight: float, queue_size: int, accum_steps: int):
        self.std_weight, self.cov_weight, self.accum_steps = std_weight, cov_weight, accum_steps
        self.queues = {"pred": ClipQueue(queue_size), "target": ClipQueue(queue_size)}

    def __call__(self, prediction: torch.Tensor, target: torch.Tensor) -> dict[str, torch.Tensor]:
        """Training (gradient enabled) also pushes the live clips into the queues; validation only reads them."""
        std_loss = cov_loss = prediction.new_zeros((), dtype=torch.float32)
        for name, feature_map in (("pred", prediction), ("target", target)):
            live = feature_map.float().flatten(2).mean(-1)
            samples = self.queues[name].with_live(live)
            if samples.shape[0] >= 2:
                std_term, cov_term = std_cov_terms(samples)
                std_loss, cov_loss = std_loss + std_term, cov_loss + cov_term
            if torch.is_grad_enabled():
                self.queues[name].push(live)
        total = self.accum_steps * (self.std_weight * std_loss + self.cov_weight * cov_loss)
        return {"total": total, "pooled_std_loss": std_loss.detach(), "pooled_cov_loss": cov_loss.detach()}


def info_nce(queries: torch.Tensor, keys: torch.Tensor, negatives: torch.Tensor | None,
             temperature: float) -> torch.Tensor:
    """Each query must pick its own key (same row) among all live keys and the queued negatives."""
    queries, keys = F.normalize(queries, dim=1), F.normalize(keys, dim=1)
    logits = queries @ keys.T
    if negatives is not None:
        logits = torch.cat([logits, queries @ F.normalize(negatives.to(queries.device), dim=1).T], dim=1)
    return F.cross_entropy(logits / temperature, torch.arange(len(queries), device=queries.device))


class RunLevelTerms:
    """InfoNCE between the projected statistics of a training item's two clips, plus a persistence term: VICReg's
    loss (mismatch 25, variance 25, covariance 1) on the same pair, as regularizers.vicreg.VICReg computes it. Each
    side's variance hinge is already halved by std_cov_terms, so the two sides are summed, not averaged."""

    def __init__(self, contrastive_weight: float, temperature: float, queue_size: int, persistence_weight: float,
                 accum_steps: int):
        self.contrastive_weight, self.temperature = contrastive_weight, temperature
        self.persistence_weight, self.accum_steps = persistence_weight, accum_steps
        self.queues = {"context": ClipQueue(queue_size), "target": ClipQueue(queue_size)}

    def __call__(self, context: torch.Tensor, target: torch.Tensor) -> dict[str, torch.Tensor]:
        """context, target: (B, d) projections of the two clips. Training also pushes them into the queues."""
        contrastive = info_nce(context, target, self.queues["target"].values, self.temperature)
        mismatch = F.mse_loss(context, target)
        std_c, cov_c = std_cov_terms(self.queues["context"].with_live(context))
        std_t, cov_t = std_cov_terms(self.queues["target"].with_live(target))
        spread = self.accum_steps * (25 * (std_c + std_t) + (cov_c + cov_t))
        persistence = 25 * mismatch + spread
        if torch.is_grad_enabled():
            self.queues["context"].push(context)
            self.queues["target"].push(target)
        total = self.contrastive_weight * contrastive + self.persistence_weight * persistence
        return {"total": total, "infonce_loss": contrastive.detach(), "persistence_loss": persistence.detach(),
                "persistence_mismatch": mismatch.detach()}
