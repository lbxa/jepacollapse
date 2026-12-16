"""Time one short H-JEPA training trial. See PERFORMANCE.md for matched comparisons."""

import argparse
from collections import defaultdict
from contextlib import contextmanager, nullcontext, redirect_stdout
from copy import deepcopy
import hashlib
from io import StringIO
import json
import math
import os
from pathlib import Path
import socket
import sys
from threading import Event, Thread
from time import perf_counter
from typing import NamedTuple

import numpy as np
from omegaconf import OmegaConf
import psutil
import torch
from torch.utils.data import DataLoader

from eval.tracking import TrainingMetrics, _utilization
from physics_hjepa.hjepa import HierarchicalJEPA
from physics_hjepa.train_hjepa import probe_shape
from physics_jepa.data import get_dataset
from physics_jepa.utils.hydra import compose
from physics_jepa.utils.model_utils import CosineLRScheduler


CONFIGS = Path(__file__).resolve().parent / "configs"
LONG = "l1-w2s2c11_l2-w1s2c6"


class Case(NamedTuple):
    reference: str
    workers: int
    change: str = ""


# Each case has exactly one control. Compute changes never stack.
CASES = {
    "baseline": Case("baseline", 0),
    "resident": Case("baseline", 0, "resident"),
    "workers4": Case("baseline", 4),
    "prefetch1": Case("workers4", 4, "prefetch1"),
    "pin-loader": Case("workers4", 4, "pin-loader"),
    "pin-cat": Case("workers4", 4, "pin-cat"),
    **{f"workers{n}": Case("workers4", n) for n in (1, 2, 3, 6)},
    "no-checkpoint": Case("baseline", 0, "no-checkpoint"),
    "chunk32": Case("baseline", 0, "chunk32"),
    "bf16": Case("baseline", 0, "bf16"),
    "workers4-no-checkpoint": Case("workers4", 4, "no-checkpoint"),
    "workers4-chunk32": Case("workers4", 4, "chunk32"),
    "workers4-bf16": Case("workers4", 4, "bf16"),
}


class IndexedWindows:
    """Keep the actual shuffled window identities, including with worker prefetch."""

    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        return self.dataset[index], index


class ProbeModel(HierarchicalJEPA):
    def _training_crops(self, counts):
        crops, keep = super()._training_crops(counts)
        self.starts = [crop.start for crop in crops]
        return crops, keep


class FloatLoss(torch.nn.Module):
    """Keep even covariance matmuls in FP32 when the rest of the model uses AMP."""

    def __init__(self, loss):
        super().__init__()
        self.loss = loss

    def forward(self, x, y):
        with torch.autocast(x.device.type, enabled=False):
            return self.loss(x.float(), y.float())


class LocalLog:
    """Run the production loss reduction and gradient norm without a W&B session."""

    resumed = False

    def __init__(self):
        self.config = {}

    def define_metric(self, *args, **kwargs):
        pass

    def log(self, metrics):
        if not all(math.isfinite(value) for value in metrics.values()):
            raise FloatingPointError(f"Nonfinite training metrics at update {metrics['train/step']}")
        self.metrics = metrics


class Timings:
    """Sum microbatch intervals within an update. Read events only after synchronization."""

    def __init__(self, cuda):
        self.cuda = cuda
        self.ms = defaultdict(float)
        self.events = []

    @contextmanager
    def host(self, name):
        start = perf_counter()
        yield
        self.ms[name] += (perf_counter() - start) * 1000

    @contextmanager
    def stream(self, name):
        if not self.cuda:
            with self.host(name):
                yield
            return
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        yield
        end.record()
        self.events.append((name, start, end))

    def finish(self):
        for name, start, end in self.events:
            self.ms[name] += start.elapsed_time(end)
        return dict(self.ms)


@contextmanager
def sample_resources(device):
    """Sample independently of update boundaries so loader stalls are visible too."""
    samples, stop = [], Event()

    def sample():
        process = psutil.Process()
        while not stop.wait(1):
            usage = _utilization(device)
            try:
                rss = sum(p.memory_info().rss for p in [process, *process.children(recursive=True)])
            except psutil.Error:
                rss = None
            samples.append(dict(second=perf_counter() - start, utilization_pct=usage, rss_bytes=rss))

    start = perf_counter()
    thread = Thread(target=sample, daemon=True)
    thread.start()
    try:
        yield samples
    finally:
        stop.set()
        thread.join()


def benchmark(cfg, name, warmup, steps):
    setup = perf_counter()
    base_config = OmegaConf.to_container(cfg, resolve=True)
    cfg = deepcopy(cfg)
    data, train = cfg.dataset, cfg.train
    device = torch.device(train.device)
    cuda = device.type == "cuda"
    reference, workers, case = CASES[name]
    if case == "no-checkpoint":
        cfg.model.checkpoint_encoder = False
    if case == "chunk32":
        cfg.model.levels[0].encoder_batch_size = 32
    torch.manual_seed(train.seed)
    with redirect_stdout(StringIO()):  # The dataset prints its entire label index.
        dataset = get_dataset(data.name, data.num_frames, resolution=data.resolution, offset=data.offset)
    source = dict(shards=len(dataset.physical_params_idx), trajectories=len({w[:2] for w in dataset.index}),
                  spatial_shape=dataset._spatial_shape, dtype=str(dataset._dtype))
    loader = DataLoader(IndexedWindows(dataset), batch_size=train.batch_size, shuffle=True, drop_last=True,
                        generator=torch.Generator().manual_seed(train.seed), num_workers=workers,
                        prefetch_factor=1 if case == "prefetch1" else None, pin_memory=case == "pin-loader")
    if (warmup + steps) * train.accumulation > len(loader):
        raise ValueError("The trial needs more full updates than one epoch provides.")

    # Match train_hjepa.train, including the full schedule rather than a 40-step schedule.
    probe_shape(cfg, dataset.resolution or dataset._spatial_shape)
    model = ProbeModel(cfg).to(device).train()
    if case == "bf16":
        for level in model.levels:
            level.vicreg = FloatLoss(level.vicreg)
    chunks = []
    model.levels[0].encoder.register_forward_pre_hook(lambda module, args: chunks.append(len(args[0])))
    optimizer = torch.optim.AdamW(model.parameters(), lr=train.lr, weight_decay=train.weight_decay,
                                  betas=(0.9, 0.95))
    updates = math.ceil(len(loader) / train.accumulation)
    scheduler = CosineLRScheduler(optimizer, base_value=train.lr, final_value=train.min_lr,
                                  steps=updates * train.num_epochs, warmup_steps=updates * train.warmup_epochs,
                                  start_warmup_value=train.min_lr)
    log = LocalLog()
    tracker = TrainingMetrics(cfg, "hjepa", optimizer, log)
    tracker.begin_epoch(1)
    batches = iter(loader)
    resident = None
    if case == "resident":
        batch, fixed_ids = next(batches)
        resident = torch.cat((batch["context"], batch["target"]), dim=2).to(device)
        del batch

    def update(step):
        timer = Timings(cuda)
        windows, crops, frames, calls = [], [], [], []
        start = perf_counter()
        for i in range(train.accumulation):
            if resident is None:
                with timer.host("next"):
                    batch, ids = next(batches)
            else:
                ids = fixed_ids
            if i == 0:
                optimizer.zero_grad(set_to_none=True)
            if resident is None:
                with timer.host("cat"):
                    host = torch.cat((batch["context"], batch["target"]), dim=2)
                    if case == "pin-cat":
                        host = host.pin_memory()
                with timer.host("transfer_host"), timer.stream("transfer"):
                    video = host.to(device)
            else:
                video = resident
            windows.extend(dataset.index[j] for j in ids.tolist())
            chunks.clear()  # Exclude checkpoint recomputation during the previous backward.
            with timer.stream("forward"):
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=case == "bf16"):
                    _, metrics = model(video)
            crops.append(model.starts)
            frames.append(sum(chunks))
            calls.append(len(chunks))
            tracker.observe(metrics, len(video))
            with timer.stream("backward"):
                (metrics["loss"] / train.accumulation).backward()
        with timer.stream("optimizer"):
            scheduler.step()
            optimizer.step()
        with timer.host("metrics"):
            tracker.update(optimizer, step)
            metrics["loss"].item()  # Same scalar read as the progress bar.
        if cuda:
            torch.cuda.synchronize(device)
        timer.ms["update"] = (perf_counter() - start) * 1000
        return dict(ms=timer.finish(), windows=windows, crops=crops, frames=frames, cnn_calls=calls,
                    transfer_pinned=host.is_pinned() if resident is None else None, metrics=log.metrics)

    if cuda:
        torch.cuda.synchronize(device)
    setup_seconds = perf_counter() - setup
    start = perf_counter()
    warmup_rows = [update(step) for step in range(1, warmup + 1)]
    warmup_seconds = perf_counter() - start
    memory = {}
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
        memory["free_start"], memory["total"] = torch.cuda.mem_get_info(device)
    with sample_resources(tracker.device) if cuda else nullcontext([]) as samples:
        start = perf_counter()
        rows = [update(step) for step in range(warmup + 1, warmup + steps + 1)]
        seconds = perf_counter() - start
    if cuda:
        memory.update(allocated_peak=torch.cuda.max_memory_allocated(device),
                      reserved_peak=torch.cuda.max_memory_reserved(device),
                      free_end=torch.cuda.mem_get_info(device)[0])
    timings = {}
    for key in rows[0]["ms"]:
        values = [row["ms"][key] for row in rows]
        timings[key] = dict(mean=float(np.mean(values)), p50=float(np.median(values)),
                            p95=float(np.percentile(values, 95)))
    usage = [s["utilization_pct"] for s in samples if s["utilization_pct"] is not None]
    return dict(
        case=name, reference=reference, experiment=cfg.experiment, base_config=base_config, **log.config,
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        node=socket.gethostname(), slurm_job=os.getenv("SLURM_JOB_ID"), threads=torch.get_num_threads(),
        gpu_uuid=str(torch.cuda.get_device_properties(device).uuid) if cuda else None,
        torch=torch.__version__, cuda=torch.version.cuda, data_dir=str(dataset.data_dir), source=source,
        windows=len(dataset), offset=data.offset, updates_per_epoch=updates,
        batch_size=train.batch_size, accumulation=train.accumulation, workers=loader.num_workers,
        prefetch=loader.prefetch_factor, loader_pin=loader.pin_memory, amp=case == "bf16",
        checkpoint_encoder=cfg.model.checkpoint_encoder, chunk=cfg.model.levels[0].encoder_batch_size,
        setup_seconds=setup_seconds, warmup=warmup, warmup_seconds=warmup_seconds, steps=steps,
        seconds=seconds, seconds_per_update=seconds / steps, updates_per_second=steps / seconds,
        windows_per_second=steps * train.batch_size * train.accumulation / seconds,
        ms_per_update=timings, device_bytes=memory, utilization_pct=float(np.mean(usage)) if usage else None,
        samples=samples, warmup_updates=warmup_rows, updates=rows,
    )


def compare(control, trial):
    if control["case"] not in (trial["case"], CASES[trial["case"]].reference):
        raise ValueError(f"Use {trial['reference']} as the control for {trial['case']}.")
    for report in (control, trial):
        spec = CASES[report["case"]]
        model = report["base_config"]["model"]
        expected = dict(workers=spec.workers, loader_pin=spec.change == "pin-loader",
                        prefetch=1 if spec.change == "prefetch1" else (2 if spec.workers else None),
                        checkpoint_encoder=spec.change != "no-checkpoint" and model["checkpoint_encoder"],
                        chunk=32 if spec.change == "chunk32" else model["levels"][0]["encoder_batch_size"],
                        amp=spec.change == "bf16")
        for key, value in expected.items():
            if report[key] != value:
                raise ValueError(f"Unexpected {key} in {report['case']}.")
    for key in ("git_commit", "script_sha256", "base_config", "node", "gpu_uuid", "threads", "torch",
                "cuda", "data_dir", "source", "windows", "warmup", "steps"):
        if control[key] != trial[key]:
            raise ValueError(f"Unmatched {key} across trials.")
    replay = "resident" in (control["case"], trial["case"])
    differences = defaultdict(float)
    left = control["warmup_updates"] + control["updates"]
    right = trial["warmup_updates"] + trial["updates"]
    for a, b in zip(left, right, strict=True):
        if (a["crops"] != b["crops"] or a["frames"] != b["frames"]
                or a["metrics"]["train/lr"] != b["metrics"]["train/lr"]):
            raise ValueError("The crop sequence, frame count or learning rate changed.")
        if not replay:
            if a["windows"] != b["windows"]:
                raise ValueError("The shuffled window order changed.")
            for key, value in a["metrics"].items():
                differences[key] = max(differences[key], abs(value - b["metrics"][key]))
    before, after = control["seconds_per_update"], trial["seconds_per_update"]
    return dict(control=control["case"], trial=trial["case"], control_s=before, trial_s=after,
                speedup=before / after, time_saved_pct=100 * (1 - after / before),
                control_ms=control["ms_per_update"]["update"], trial_ms=trial["ms_per_update"]["update"],
                max_abs_metric_delta=None if replay else differences)


def self_test():
    """Exercise the real reader and update loop on a temporary, tiny CPU fixture."""
    from tempfile import TemporaryDirectory
    from unittest import TestCase
    from unittest.mock import patch
    import h5py

    torch.set_num_threads(2)
    with TemporaryDirectory() as root, patch.dict(os.environ, THE_WELL_DATA_DIR=root):
        folder = Path(root) / "active_matter/data/train"
        folder.mkdir(parents=True)
        with h5py.File(folder / "tiny.h5", "w") as shard:
            shard["t0_fields/x"] = np.random.default_rng(42).standard_normal((1, 63, 20, 20), dtype="f")
            shard["scalars/alpha"] = 1.0
            shard["scalars/zeta"] = 0.0
        cfg = compose(str(CONFIGS / "train_hjepa_screen.yaml"), [
            f"screen={LONG}", "train.device=cpu", "dataset.num_chans=1", "dataset.resolution=16",
            "model.dims=[2,4,4,8]", "model.num_res_blocks=[1,1,1,1]",
        ])
        baseline = benchmark(cfg, "baseline", 1, 2)
        json.dumps(baseline, allow_nan=False)
        first = baseline["warmup_updates"][0]
        assert baseline["updates_per_epoch"] == 4 and len(baseline["updates"]) == 2
        for row in baseline["updates"]:
            assert row["cnn_calls"] == [7] * 4 and len(row["windows"]) == 8
        workers = benchmark(cfg, "workers4", 1, 2)
        compare(baseline, workers)
        torch.testing.assert_close(first["metrics"], workers["warmup_updates"][0]["metrics"])
        for case in ("no-checkpoint", "chunk32"):
            trial = benchmark(cfg, case, 1, 2)
            compare(baseline, trial)
            torch.testing.assert_close(first["metrics"], trial["warmup_updates"][0]["metrics"])
            if case == "chunk32":
                assert trial["updates"][0]["cnn_calls"] == [2] * 4
        for case in ("workers2", "workers4-chunk32"):
            trial = benchmark(cfg, case, 1, 2)
            compare(workers, trial)
            if case == "workers4-chunk32":
                assert trial["updates"][0]["cnn_calls"] == [2] * 4
            with TestCase().assertRaisesRegex(ValueError, "Use workers4"):
                compare(baseline, trial)
        with TestCase().assertRaisesRegex(ValueError, "Unexpected workers"):
            compare(workers, dict(workers, workers=0))
        replay = benchmark(cfg, "resident", 1, 2)
        assert compare(baseline, replay)["max_abs_metric_delta"] is None
        for row in replay["updates"]:
            assert row["windows"] == first["windows"][:2] * 4
            assert "next" not in row["ms"] and "transfer" not in row["ms"]
        with TestCase().assertRaisesRegex(ValueError, "Use workers4"):
            compare(baseline, dict(baseline, case="pin-loader", reference="workers4"))
        with TestCase().assertRaisesRegex(ValueError, "Unmatched steps"):
            compare(baseline, dict(baseline, steps=3))
    print("CPU self-test passed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("case", nargs="?", choices=CASES)
    mode.add_argument("--self-test", action="store_true", help="Run a small offline CPU check")
    mode.add_argument("--compare", nargs=2, type=Path, metavar=("CONTROL", "TRIAL"),
                      help="Check matching inputs and compare two JSON reports")
    parser.add_argument("--schedule", choices=["screen", "rapid"], default="screen", help="Defaults to screen")
    parser.add_argument("--screen", choices=sorted(p.stem for p in (CONFIGS / "screen").glob("*.yaml")),
                        default=LONG, help=f"Defaults to {LONG}")
    parser.add_argument("--warmup", type=int, default=10, help="Warmup optimizer updates (default 10)")
    parser.add_argument("--steps", type=int, default=30, help="Timed optimizer updates (default 30)")
    args = parser.parse_args()
    if args.self_test:
        return self_test()
    if args.compare:
        try:
            print(json.dumps(compare(*(json.loads(p.read_text()) for p in args.compare)), indent=2))
        except (ValueError, OSError, KeyError) as error:
            parser.error(str(error))
        return
    if args.warmup < 0 or args.steps < 1:
        parser.error("Require --warmup >= 0 and --steps >= 1 (optimizer updates).")
    if not torch.cuda.is_available():
        parser.error("Use a CUDA allocation on Burst for timing.")
    if CASES[args.case].change == "bf16" and not torch.cuda.is_bf16_supported(including_emulation=False):
        parser.error("This GPU lacks native BF16 support.")
    cfg = compose(str(CONFIGS / f"train_hjepa_{args.schedule}.yaml"), [f"screen={args.screen}"])
    report = benchmark(cfg, args.case, args.warmup, args.steps)
    print(f"{args.case}: {report['seconds_per_update']:.3f} s/update, "
          f"{report['windows_per_second']:.2f} windows/s", file=sys.stderr)
    print(json.dumps(report, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
