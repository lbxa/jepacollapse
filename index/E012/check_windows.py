"""Compare cached inference with independent, direct calls to the H-JEPA exporter."""
from pathlib import Path
import sys

import numpy as np
import torch

from encode import snapshots
from physics_hjepa.export_embeddings import encode


@torch.inference_mode()
def check(root, device):
    torch.set_num_threads(4)
    jobs = list(snapshots(root))
    for suffix, step in [("seed4-l1-w2s2c11_l2-w1s2c3", 547),
                         ("seed3-l1-w2s2c3_l2-w1s2c3", 1094),
                         ("seed7-learned", 1641),
                         ("seed7-single", 547),
                         ("w6s2c3_l2-w1s4c3-78036", 2188)]:
        item, = [s for s in jobs if s.run.endswith(suffix) and s.step == step]
        _, model = item.load()
        frames = np.load(root / "val.npy", mmap_mode="c")
        rows = [0, 1, 49, 50, 603, 1199]
        video = torch.stack([torch.from_numpy(frames[r // 50, r % 50:r % 50+16]) for r in rows])
        original = root / "hf" / item.run / "embeddings.npz"
        ref = original if item.selected else item.output(root)
        with np.load(ref) as archive:
            stored = archive["X_val"][rows]
        _, cpu_model = item.load()
        cpu = list(encode(cpu_model, video.permute(0, 4, 1, 2, 3).contiguous()))[-1][0]
        model.levels[0].encoder.to(device, memory_format=torch.channels_last)
        # Compression and the upper encoder run on CPU in both paths.
        model.levels[0].encoder.register_forward_hook(lambda module, args, output: output.cpu())
        direct = list(encode(model, video.permute(0, 4, 1, 2, 3).to(device)))[-1][0]
        x = direct.flatten(1).numpy()
        print(item.run, item.step, "max abs. difference from source", np.abs(stored - x).max(),
              "CPU versus source", np.abs(cpu.flatten(1).numpy() - stored).max(), flush=True)
        with np.load(item.output(root)) as cached:
            delta = x - cached["X_val"][rows]
        print("direct versus cached", np.abs(delta).max(), flush=True)
        np.testing.assert_allclose(delta, 0, atol=1e-5)


if __name__ == "__main__":
    check(Path(sys.argv[1]), sys.argv[2])
