"""Opt-in traces of H-JEPA batches, crop choices and reduced optimizer metrics."""

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import socket
from time import perf_counter

from omegaconf import OmegaConf
import torch
from torch.utils.data import get_worker_info

from eval.tracking import git_commit


# First observed drift was at update 14. Avoid hashing a full epoch of resized video.
HASH_UPDATES = 16


class ReplayComplete(Exception):
    """Stop the restart diagnostic before it overwrites the checkpoint under test."""


def hardware_info():
    gpu = torch.cuda.get_device_properties(0) if torch.cuda.is_available() else None
    return dict(git_commit=git_commit(), job=os.getenv("SLURM_JOB_ID"), node=socket.gethostname(),
                gpu=gpu.name if gpu else None, uuid=str(gpu.uuid) if gpu else None,
                torch=str(torch.__version__))


def save_report(path, report):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    temporary.replace(path)


@contextmanager
def record_training(cfg):
    """Keep the launch configuration and append updates across job requeues."""
    info = hardware_info()
    required = cfg.train.get("required_gpu")
    if required and (required not in (info["gpu"] or "") or torch.device(cfg.train.device).type != "cuda"):
        raise RuntimeError(f"This training configuration requires a {required} GPU.")
    output = Path(cfg.out_path)
    output.mkdir(parents=True, exist_ok=True)
    launch = output / "launch.json"
    config = OmegaConf.to_container(cfg, resolve=True)
    if launch.exists():
        previous = json.loads(launch.read_text())
        if previous["git_commit"] != info["git_commit"] or previous["config"] != config:
            raise ValueError(f"Revision or configuration changed since {launch}. Use a new output directory.")
    print(json.dumps(info), flush=True)
    save_report(launch, {**info, "config": config})
    with (output / "updates.jsonl").open("a") as stream:
        yield TrainingTrace(cfg.train, stream)


class TracedWindows:
    """Identify the sample and the reader process before DataLoader collation."""

    def __init__(self, dataset):
        self.dataset = dataset
        self.index = dataset.index

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        worker = get_worker_info()
        return self.dataset[index], index, worker.id if worker else -1, os.getpid()


class TrainingTrace:
    """Observe the trainer's normal loader and log exactly one row per optimizer update."""

    def __init__(self, settings, stream, stop=None):
        self.settings = settings
        self.stream = stream
        self.stop = stop
        self.resumed = False
        self.windows = []
        self.crops = []
        self.readers = []
        self.hashes = []
        self.wait = 0.

    def index_dataset(self, dataset):
        expected = self.settings.get("expected_windows")
        if expected is not None and len(dataset) != expected:
            raise ValueError(f"Expected {expected} training windows, got {len(dataset)}.")
        return TracedWindows(dataset)

    def batches(self, loader, *, resumed, completed_steps):
        workers = self.settings.get("num_workers", 0)
        prefetch = self.settings.get("prefetch_factor") or (2 if workers else None)
        if (loader.num_workers, loader.prefetch_factor) != (workers, prefetch):
            raise ValueError("Trainer loader settings differ from the configuration.")
        self.resumed |= resumed
        self.step = completed_steps
        start = perf_counter()
        for batch, ids, worker_ids, pids in loader:
            self.wait += perf_counter() - start
            # Count prefetched windows only once the trainer consumes them.
            self.windows.extend(loader.dataset.index[i] for i in ids.tolist())
            readers = set(zip(worker_ids.tolist(), pids.tolist(), strict=True))
            if len(readers) != 1:
                raise ValueError("Expected one reader per microbatch.")
            worker, pid = readers.pop()
            if workers:
                if not 0 <= worker < workers or pid == os.getpid():
                    raise ValueError("Expected a batch from a DataLoader worker.")
            elif worker != -1 or pid != os.getpid():
                raise ValueError("Expected a serial batch from the training process.")
            self.readers.append((worker, pid))
            if self.step < HASH_UPDATES:
                self.hashes.append({name: hashlib.sha256(batch[name].numpy()).hexdigest()
                                    for name in ("context", "target")})
            yield batch
            del batch
            start = perf_counter()

    def record_crops(self, starts):
        self.crops.append(starts)

    def update(self, metrics):
        self.step = metrics["train/step"]
        row = dict(step=self.step, windows=self.windows, crops=self.crops, wait_s=self.wait,
                   readers=self.readers, input_sha256=self.hashes, **metrics)
        print(json.dumps(row, allow_nan=False), file=self.stream, flush=True)
        self.windows.clear()
        self.crops.clear()
        self.readers.clear()
        self.hashes.clear()
        self.wait = 0.
        if self.step == self.stop:
            raise ReplayComplete


def matched_updates(control, trial):
    """Check paired training inputs and return the largest absolute loss difference."""
    if not control or len(control) != len(trial):
        raise ValueError("Different numbers of optimizer updates.")
    for left, right in zip(control, trial, strict=True):
        for key in ("step", "windows", "crops", "train/lr", "input_sha256"):
            if left[key] != right[key]:
                raise ValueError(f"Unmatched {key} at update {left['step']}")
        if not left["crops"] or len(left["windows"]) != 2 * len(left["crops"]):
            raise ValueError("Incomplete microbatch trace.")
        if left["step"] <= HASH_UPDATES and len(left["input_sha256"]) != len(left["crops"]):
            raise ValueError("Missing input hashes.")
    return max(abs(a["train/loss"] - b["train/loss"]) for a, b in zip(control, trial, strict=True))
