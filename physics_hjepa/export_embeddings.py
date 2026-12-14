"""Export the flattened, learned top-level grid and measure collapse at every level."""

from itertools import groupby
from pathlib import Path

from omegaconf import OmegaConf
import torch

from eval.embeddings import main, window_batches, write_embeddings
from .hjepa import FrameEncoder, HierarchicalJEPA


def encode(model, context, target=None, predictor=None):
    """Yield observed grids and the same forecast pairs used during training."""
    video = context if target is None else torch.cat((context, target), dim=2)
    states = model.levels[0].encode(video.transpose(1, 2))
    yield from _readouts(model, states, context.size(2), target is not None)


def _readouts(model, states, frames, forecasts):
    observed = model.state_counts(frames)
    for i, (level, count) in enumerate(zip(model.levels, observed, strict=True)):
        # Only windows ending within the context contribute to embeddings.
        if i and level.dense_readout:
            # The pointwise MLP can encode both stride offsets in one pass.
            # Forecasts and higher levels still use the training timeline.
            dense = level.encode_frames(states)
            readout = dense[:, :observed[i - 1]]
            states = dense[:, ::level.stride]
        else:
            if i:
                states = level.encode(states)
            readout = states[:, :count]
        forecast = None
        if forecasts:
            prediction, truth = level.forecast(states)
            start = 0 if level.prediction_mode == "teacher_forced" else level.context - 1
            forecast = prediction, truth, states[:, start:start + truth.size(1)]
        yield readout, forecast


def encode_batches(model, dataset, device, batch_size, forecasts, predictor=None):
    """Cache only the frame CNN. Each window has its own temporal alignment."""
    first = model.levels[0]
    if not isinstance(first.encoder, FrameEncoder) or dataset.stride != 1:
        for context, target in window_batches(dataset, device, batch_size, forecasts):
            yield encode(model, context, target)
        return

    frames = dataset.num_frames
    width = 2 * frames if forecasts else frames
    row = 0
    for _, trajectory in groupby(dataset.index, key=lambda entry: entry[:2]):
        count = sum(1 for _ in trajectory)
        stop = count - 1 + width
        chunks = []
        # Read disjoint blocks. Only the last block may need an earlier valid start.
        for pos in range(0, stop, 2 * frames):
            start = min(pos, count - 1)
            sample = dataset[row + start]
            video = torch.cat((sample["context"], sample["target"]), dim=1)
            new = video[:, pos - start:stop - start].transpose(0, 1)
            chunks.append(first.encode_frames(new.unsqueeze(0).to(device))[0])
        row += count
        windows = torch.cat(chunks).unfold(0, width, 1).movedim(-1, 1)
        for block in windows.split(batch_size):
            states = first.frame_states(block.contiguous())
            yield _readouts(model, states, frames, forecasts)


def export(checkpoint, device, *, output=None):
    checkpoint = Path(checkpoint)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    cfg = OmegaConf.create(state["config"])
    model = HierarchicalJEPA(cfg)
    model.load_state_dict(state["model"])
    return write_embeddings(model, cfg, encode_batches, device, output or checkpoint.with_name("embeddings.npz"),
                            report_collapse=True)


if __name__ == "__main__":
    main(export, __doc__)
