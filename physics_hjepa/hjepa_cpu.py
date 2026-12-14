"""CPU convolution paths for the padded hierarchical encoder."""

from functools import partial
from types import MethodType

import torch
from torch import nn
from torch.nn import functional as F


def _fold_temporal_conv(conv, inputs):
    """Evaluate the same 3D kernel using CPU-friendly spatial convolutions."""
    batch, channels, frames, height, width = inputs.shape
    time_kernel, kernel_height, kernel_width = conv.kernel_size
    stride = conv.stride[0]
    spatial_padding = conv.padding if isinstance(conv.padding, str) else conv.padding[1:]
    if time_kernel == 1 or (conv.padding[0] == 0 and stride == time_kernel):
        windows = inputs.unfold(2, time_kernel, stride).permute(0, 2, 1, 5, 3, 4)
        steps = windows.size(1)
        windows = windows.reshape(batch * steps, channels * time_kernel, height, width)
        result = F.conv2d(
            windows.contiguous(memory_format=torch.channels_last),
            conv.weight.flatten(1, 2),
            conv.bias,
            stride=conv.stride[1:],
            padding=spatial_padding,
            dilation=conv.dilation[1:],
            groups=conv.groups,
        )
        return result.unflatten(0, (batch, steps)).transpose(1, 2)

    time_padding = conv.padding[0]
    steps = (frames + 2 * time_padding - time_kernel) // stride + 1
    # Each output frame gets its own temporal slice of the spatial kernel.
    offsets = torch.arange(frames) - torch.arange(steps)[:, None] * stride + time_padding
    valid_offsets = (offsets >= 0) & (offsets < time_kernel)
    weight = conv.weight[:, :, offsets.clamp(0, time_kernel - 1)]
    weight = weight * valid_offsets[None, None, :, :, None, None]
    weight = weight.transpose(1, 2).reshape(conv.out_channels * steps, -1, kernel_height, kernel_width)
    bias = conv.bias.repeat_interleave(steps) if conv.bias is not None else None
    folded = inputs.reshape(batch, channels * frames, height, width)
    result = F.conv2d(
        folded.contiguous(memory_format=torch.channels_last),
        weight.contiguous(memory_format=torch.channels_last),
        bias,
        stride=conv.stride[1:],
        padding=spatial_padding,
        dilation=conv.dilation[1:],
        groups=conv.groups,
    )
    return result.unflatten(1, (conv.out_channels, steps))


def _first_depthwise_conv(conv, inputs, window):
    """Reuse the spatial response shared by the identical padded stem frames."""
    batch, channels, frames, height, width = inputs.shape
    time_kernel, kernel_height, kernel_width = conv.kernel_size
    first_active = frames - window
    weight = conv.weight.reshape(channels * time_kernel, 1, kernel_height, kernel_width)

    def spatial(signal):
        result = F.conv2d(
            signal.contiguous(memory_format=torch.channels_last),
            weight,
            groups=channels,
            padding=conv.padding[1:],
        )
        return result.unflatten(1, (channels, time_kernel))

    active = inputs[:, :, -window:].transpose(1, 2).reshape(batch * window, channels, height, width)
    active = spatial(active).unflatten(0, (batch, window))
    background = spatial(inputs[:1, :, 0])
    outputs = []
    for time in range(frames):
        start = time - conv.padding[0]
        valid_start, valid_end = max(0, start), min(frames, start + time_kernel)
        background_end = min(valid_end, first_active)
        value = 0
        if valid_start < background_end:
            value = background[:, :, valid_start - start:background_end - start].sum(2)
        active_start = max(valid_start, first_active)
        if active_start < valid_end:
            indices = torch.arange(active_start, valid_end)
            value = value + active[:, indices - first_active, :, indices - start].sum(0)
        outputs.append(value.expand(batch, -1, -1, -1))
    return torch.stack(outputs, dim=2) + conv.bias.reshape(1, -1, 1, 1, 1)


def enable_cpu_convolutions(model):
    """Use equivalent spatial convolutions for the padded H-JEPA CPU encoder."""
    for module in model.modules():
        if isinstance(module, nn.Conv3d):
            module.forward = MethodType(_fold_temporal_conv, module)
    for level in model.levels:
        if level.encoder_frames is None or level.window == level.encoder_frames:
            continue
        stem = level.encoder.downsample_layers[0]

        def encode_stem(inputs, original=stem.forward, window=level.window):
            batch, _, frames, _, _ = inputs.shape
            padded = original(inputs[:1, :, :1]).expand(batch, -1, frames - window, -1, -1)
            return torch.cat((padded, original(inputs[:, :, -window:])), dim=2)

        stem.forward = encode_stem
        first_conv = level.encoder.res_blocks[0][0].conv
        first_conv.forward = partial(_first_depthwise_conv, first_conv, window=level.window)
