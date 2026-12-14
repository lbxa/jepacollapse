"""Export frozen JEPA embeddings from a ConvEncoder checkpoint and its sibling config.yaml."""

from pathlib import Path

from omegaconf import OmegaConf
import torch
from torch.nn.modules.utils import consume_prefix_in_state_dict_if_present

from eval.embeddings import main, window_batches, write_embeddings
from .utils.model_utils import ConvEncoder


def encode(encoder, context, target=None, predictor=None):
    """Yield observed grids in B,T,C,H,W order and optional prediction comparisons."""
    states = encoder(context)
    forecast = None
    if target is not None and predictor is not None:
        forecast = predictor(states), encoder(target), states
    grids = states.unsqueeze(1) if states.ndim == 4 else states.transpose(1, 2)
    yield grids, forecast


def encode_batches(encoder, dataset, device, batch_size, forecasts, predictor=None):
    for context, target in window_batches(dataset, device, batch_size, forecasts):
        yield encode(encoder, context, target, predictor)


def export(checkpoint, device, *, output=None):
    checkpoint = Path(checkpoint)
    cfg = OmegaConf.load(checkpoint.with_name("config.yaml"))
    encoder = ConvEncoder(
        dims=cfg.model.dims,
        num_res_blocks=cfg.model.num_res_blocks,
        num_frames=cfg.dataset.num_frames,
        in_chans=len(cfg.train.fields) if "fields" in cfg.train else cfg.dataset.num_chans,
    )
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    consume_prefix_in_state_dict_if_present(weights, "module.")
    encoder.load_state_dict(weights)
    return write_embeddings(encoder, cfg, encode_batches, device, output or checkpoint.with_name("embeddings.npz"),
                            report_collapse=True)


if __name__ == "__main__":
    main(export, __doc__)
