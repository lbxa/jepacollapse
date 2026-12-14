from types import MethodType

import h5py
import numpy as np
from scipy import fft
import torch
from torch import nn
from torch.nn import functional as F

def _depthwise_fft(conv, inputs):
    """Evaluate zero-padded cross-correlation with one sample/channel of FFT scratch."""
    shape = inputs.shape[-3:]
    kernel = conv.kernel_size
    padded = tuple(fft.next_fast_len(n + k - 1, real=True) for n, k in zip(shape, kernel, strict=True))
    starts = [k - 1 - padding for k, padding in zip(kernel, conv.padding, strict=True)]
    crop = tuple(slice(start, start + n) for start, n in zip(starts, shape, strict=True))
    weights = conv.weight.detach().numpy()[:, 0, ::-1, ::-1, ::-1]
    bias = conv.bias.detach().numpy() if conv.bias is not None else None
    source = inputs.detach().numpy()
    output = torch.empty_like(inputs, memory_format=torch.contiguous_format)
    destination = output.numpy()
    for channel, weight in enumerate(weights):
        spectrum = fft.rfftn(weight, s=padded, workers=1)
        for sample in range(inputs.shape[0]):
            values = fft.rfftn(source[sample, channel], s=padded, workers=1)
            values *= spectrum
            destination[sample, channel] = fft.irfftn(values, s=padded, workers=1)[crop]
        if bias is not None:
            destination[:, channel] += bias[channel]
    return output


def _framewise_stem(conv, inputs):
    """Use the temporal-width-one stem on one spatial frame at a time."""
    return torch.stack([
        F.conv2d(frame, conv.weight[:, :, 0], conv.bias, padding="same")
        for frame in inputs.unbind(dim=2)
    ], dim=2)


def _bounded_cpu_convolutions(encoder):
    for module in encoder.modules():
        if not isinstance(module, nn.Conv3d):
            continue
        if module.kernel_size == (1, 4, 4) and module.padding == "same":
            module.forward = MethodType(_framewise_stem, module)
        elif (module.groups == module.in_channels == module.out_channels and module.kernel_size == (7, 7, 7)
              and module.padding == (3, 3, 3) and module.stride == module.dilation == (1, 1, 1)):
            module.forward = MethodType(_depthwise_fft, module)


def _read_frames(shard, trajectory, frames, cfg):
    """Read unnormalized fields in the same order and resolution as the training loader."""
    fields = [
        field
        for group in ("t0_fields", "t1_fields", "t2_fields") if group in shard
        for field in shard[group].values() if isinstance(field, h5py.Dataset)
    ]
    if not fields:
        raise ValueError(f"No Active Matter fields in {shard.filename}.")
    example = fields[0]
    if not 0 <= trajectory < example.shape[0] or frames[0] < 0 or frames[-1] >= example.shape[1]:
        raise ValueError(f"Trajectory {trajectory} or frames {frames[0]}–{frames[-1]} outside {shard.filename}.")
    height, width = example.shape[2:4]
    minimum = cfg.get("min_resolution")
    if minimum is not None and min(height, width) < minimum:
        raise ValueError(f"Native resolution {height}×{width} in {shard.filename} is below {minimum}.")

    indices = slice(frames[0], frames[-1] + 1) if len(frames) == frames[-1] - frames[0] + 1 else frames
    values = np.empty((len(frames), height, width, cfg.num_chans), dtype=example.dtype)
    start = 0
    for field in fields:
        channel = field[trajectory, indices].reshape(len(frames), height, width, -1)
        end = start + channel.shape[-1]
        if end > cfg.num_chans:
            raise ValueError(f"More than {cfg.num_chans} physical channels in {shard.filename}.")
        values[..., start:end] = channel
        start = end
    if start != cfg.num_chans:
        raise ValueError(f"Expected {cfg.num_chans} physical channels in {shard.filename}, got {start}.")
    video = torch.from_numpy(values).permute(0, 3, 1, 2).contiguous()
    resolution = cfg.get("resolution")
    if resolution is not None:
        size = (resolution, resolution) if isinstance(resolution, int) else tuple(resolution)
        if video.shape[-2:] != size:
            video = F.interpolate(video, size=size, mode="bilinear", align_corners=False)
    return video
