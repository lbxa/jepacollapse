"""Cache unique context frames in the dataset's original order for repeated inference."""
from pathlib import Path
import sys

import numpy as np
import torch

from eval.embeddings import _validation_labels
from physics_jepa.data import WellDatasetForJEPA


def cache_frames(data_root, cache):
    torch.set_num_threads(4)
    files = {}
    for split in ("train", "val"):
        raw = WellDatasetForJEPA(data_root, 16, split, resolution=(224, 224), stride=1)
        ids = np.asarray([f"{file}:{obj}:{start}" for file, obj, start in raw.index])
        labels = _validation_labels(raw)
        with np.load(next((cache / 'hf').glob("hjepa-e010-*/embeddings.npz"))) as reference:
            np.testing.assert_array_equal(ids, reference[f'ids_{split}'])
            np.testing.assert_array_equal(labels, reference[f'y_{split}'])
        files[f"ids_{split}"] = ids
        files[f"y_{split}"] = labels
        # Fifty overlapping clips of length 16 span 65 frames per trajectory.
        count = len(ids) // 50
        temp = cache / f"{split}.partial.npy"
        frames = np.lib.format.open_memmap(temp, mode="w+", shape=(count, 65, 224, 224, 11),
                                           dtype="float32")
        for i in range(count):
            start = 50 * i
            file, obj, _ = raw.index[start]
            if raw.index[start:start+50] != [(file, obj, j) for j in range(50)]:
                raise ValueError(f"Unexpected window order in {file}, trajectory {obj}")
            for offset, length in ((0, 32), (32, 32), (49, 1)):
                item = raw[start + offset]
                block = torch.cat((item["context"], item["target"]), dim=1).permute(1, 2, 3, 0)
                if length == 1:
                    np.testing.assert_array_equal(block[:15].numpy(), frames[i, 49:64])
                    frames[i, 64] = block[15].numpy()
                else:
                    frames[i, offset:offset+length] = block.numpy()
            if i % 25 == 0:
                print(split, i, count, flush=True)
        frames.flush()
        del frames
        temp.replace(cache / f"{split}.npy")
    np.savez(cache / "windows.npz", **files)


if __name__ == "__main__":
    cache_frames(Path(sys.argv[1]), Path(sys.argv[2]))
