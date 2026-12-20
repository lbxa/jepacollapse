"""Rebuild missing train and validation states. Keep the original exports intact."""
from collections import defaultdict
from dataclasses import dataclass
import hashlib
from pathlib import Path
import sys
import time

import numpy as np
from omegaconf import OmegaConf
import torch

from physics_hjepa.hjepa import HierarchicalJEPA


@dataclass(frozen=True)
class Snapshot:
    path: Path
    run: str
    step: int
    selected: bool
    reconstructed: bool = False

    def load(self):
        state = torch.load(self.path, map_location="cpu", weights_only=True)
        cfg = OmegaConf.create(state["config"])
        if cfg.run_id != self.run or cfg.model.loss != "vicreg" or cfg.dataset.num_frames != 16:
            raise ValueError(self.path)
        torch.manual_seed(cfg.train.seed)
        model = HierarchicalJEPA(cfg)
        if not self.reconstructed:
            model.load_state_dict(state["model"])
        return cfg, model.eval().requires_grad_(False)

    def output(self, root):
        return root / "grids" / f"{self.run}_{self.step}.npz"


def snapshots(root):
    for folder in sorted((root / "hf").glob("hjepa-*")):
        selected = folder / "model.pt"
        steps = {int(p.parent.name): p for p in folder.glob("checkpoints/*/model.pt")}
        if not steps:
            last = 306 if "rapid" in folder.name else 2188
            if "live-smoke" in folder.name:
                # No numbered snapshots for these small pipeline checks.
                last = -1
            steps[last] = selected
        matches = [n for n, file in steps.items() if file.read_bytes() == selected.read_bytes()]
        best, = matches
        for step, file in sorted(steps.items()):
            yield Snapshot(file, folder.name, step, step == best)
        if 0 not in steps and "smoke" not in folder.name:
            yield Snapshot(selected, folder.name, 0, False, True)


def encoder_id(module):
    h = hashlib.sha256()
    for name, weights in module.state_dict().items():
        h.update(name.encode())
        h.update(weights.numpy().tobytes())
    return h.digest()


def l1_states(cnn, first, frames, device, batch):
    # Evaluate each distinct frame once. The two offsets recover all stride-two
    # windows without ever forming windows across a trajectory boundary.
    outputs = []
    for i in range(0, len(frames), 4):
        video = torch.from_numpy(frames[i:i+4]).permute(0, 1, 4, 2, 3)
        x = video.flatten(0, 1)
        chunks = [cnn(part.to(device)) for part in x.split(batch)]
        feats = torch.cat(chunks).cpu().unflatten(0, (len(video), 65))
        aligned = []
        for shift in (0, 1):
            stream = first.frame_states(feats[:, shift:].contiguous())
            count = (16 - first.window) // 2 + 1
            aligned.append(stream.unfold(1, count, 1).movedim(-1, 2))
        outputs.append(torch.stack(aligned, dim=2).flatten(0, 2))
        if i == 0:
            print("first block", len(x), time.strftime("%H:%M:%S"), flush=True)
    return torch.cat(outputs)


def top_grid(model, states):
    if len(model.levels) == 1:
        return states
    second = model.levels[1]
    if not second.dense_readout or second.window != 1:
        raise ValueError("Unsupported top-level readout")
    return torch.cat([second.encode_frames(block) for block in states.split(128)])


@torch.inference_mode()
def run(root, device, batch):
    torch.set_num_threads(4)
    (root / "grids").mkdir(exist_ok=True)
    groups = defaultdict(list)
    for item in snapshots(root):
        if item.output(root).exists() or "live-smoke" in item.run:
            continue
        original = root / "hf" / item.run / "embeddings.npz"
        audit = item.run.endswith("seed4-l1-w2s2c11_l2-w1s2c3")
        if item.selected and original.exists() and not audit:
            continue
        _, model = item.load()
        first = model.levels[0]
        if first.stride != 2:
            raise ValueError(item)
        groups[encoder_id(first.encoder), encoder_id(first.compression)].append(item)
    def priority(items):
        s = items[0]
        if any(p.selected and "seed4" in p.run for p in items):
            return 0
        if s.step == 0:
            return 2
        if "_l2" in s.run or "learned" in s.run:
            return 1
        return 3
    print(len(groups), "distinct encoders to run", flush=True)
    for ix, items in enumerate(sorted(groups.values(), key=priority)):
        started = time.monotonic()
        print(ix, items[0].run, items[0].step, time.strftime("%H:%M:%S"), flush=True)
        _, model = items[0].load()
        first = model.levels[0]
        cnn = first.encoder.to(device, memory_format=torch.channels_last)
        base = {}
        for split in ("train", "val"):
            frames = np.load(root / f"{split}.npy", mmap_mode="c")
            base[split] = l1_states(cnn, first, frames, device, batch)
        for item in items:
            _, model = item.load()
            arrays = {f"X_{k}": top_grid(model, v).flatten(1).numpy() for k, v in base.items()}
            arrays["lower_val"] = base["val"].flatten(1).numpy()
            arrays["seconds"] = time.monotonic() - started
            path = item.output(root)
            temp = path.with_suffix(".partial.npz")
            np.savez(temp, **arrays)
            temp.replace(path)
        print(ix, "saved", len(items), "in", round(time.monotonic()-started, 2), flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]))
