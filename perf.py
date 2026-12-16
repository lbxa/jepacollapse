"""Time H-JEPA updates, plot E002 or run the controlled E003 full screens."""

import argparse
from collections import defaultdict
from contextlib import contextmanager, nullcontext, redirect_stdout
from copy import deepcopy
import csv
import hashlib
from io import StringIO
import json
import math
import os
from pathlib import Path
import shlex
import socket
import subprocess
import sys
from threading import Event, Thread
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import NamedTuple

import numpy as np
from omegaconf import OmegaConf
import psutil
import torch
from torch.utils.data import DataLoader

from eval.tracking import TrainingMetrics, _utilization
from eval import harness
from physics_hjepa import train_hjepa as trainer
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
        self.index = dataset.index

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        return self.dataset[index], index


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
    model = HierarchicalJEPA(cfg).to(device).train()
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
            crops.append(list(model.last_crop_starts))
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


SCREENS = ("baseline", "workers4", "workers4-chunk32", "workers4-no-checkpoint")


def screen_config(case, root, *, restart=False):
    """Use the same preset, evaluation and checkpoint cadence as the Burst screen."""
    _, workers, change = CASES[case]
    output = root / ("restart" if restart else case)
    options = [
        f"screen={LONG}", f"out_path={output}", f"+run_id=hjepa-e003-{root.name}-{output.name}",
        f"+train.num_workers={workers}", f"+train.prefetch_factor={2 if workers else 'null'}",
        f"+train.restart_every={3 if restart else 50}", f"results_path={output / 'results.tsv'}",
    ]
    if restart:
        options.extend(["train.wandb=false", "+embeddings_bucket=null"])
    cfg = compose(str(CONFIGS / "train_hjepa_screen.yaml"), options)
    if restart:
        cfg.results_path = None  # Stop before final evaluation. Keep the real restart writer.
    cfg.model.checkpoint_encoder = change != "no-checkpoint"
    cfg.model.levels[0].encoder_batch_size = 32 if change == "chunk32" else 8
    return cfg


class ReplayComplete(Exception):
    """Stop the disposable restart test before the next checkpoint overwrites step 3."""


class ScreenWindows(IndexedWindows):
    """Attach reader identity to each sample in the process that loaded it."""

    def __getitem__(self, index):
        sample, index = super().__getitem__(index)
        worker = torch.utils.data.get_worker_info()
        return sample, index, worker.id if worker else -1, os.getpid()


# The first loss difference in E003 occurred at update 14.
HASH_UPDATES = 16


class ScreenTrace:
    """Observe consumed batches, crop choices and the trainer's reduced metrics."""

    def __init__(self, settings, stream, stop):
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
        if self.settings.device == "cuda" and len(dataset) != 8750:
            raise ValueError("E003 requires all 8,750 training windows.")
        return ScreenWindows(dataset)

    def batches(self, loader, *, resumed, completed_steps):
        if (loader.num_workers, loader.prefetch_factor) != (
            self.settings.num_workers, self.settings.prefetch_factor
        ):
            raise ValueError("Trainer loader settings differ from the screen configuration.")
        self.resumed |= resumed
        self.step = completed_steps
        start = perf_counter()
        for batch, ids, workers, pids in loader:
            self.wait += perf_counter() - start
            # Only count prefetched windows once the trainer consumes them.
            self.windows.extend(loader.dataset.index[i] for i in ids.tolist())
            readers = set(zip(workers.tolist(), pids.tolist(), strict=True))
            if len(readers) != 1:
                raise ValueError("Expected one reader per microbatch.")
            worker, pid = readers.pop()
            if loader.num_workers:
                if not 0 <= worker < loader.num_workers or pid == os.getpid():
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


def screen_train(cfg, stream, *, stop=None):
    trace = ScreenTrace(cfg.train, stream, stop)
    try:
        trainer.train(cfg, trace=trace)
    except ReplayComplete:
        return trace.resumed
    if stop is not None:
        raise RuntimeError("Training ended before the restart check finished.")


def matched_updates(control, trial):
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


def restart_check(cfg):
    """Train through update 5, then rebuild the trainer from its saved update 3."""
    def leg(expect_resume):
        trace = StringIO()
        if screen_train(cfg, trace, stop=5) != expect_resume:
            raise RuntimeError("Unexpected resume loader path.")
        return [json.loads(line) for line in trace.getvalue().splitlines()]

    original = leg(False)
    saved = torch.load(Path(cfg.out_path) / "restart.pt", map_location="cpu", weights_only=True)
    if saved["evaluation"]["steps"] != 3 or saved["scheduler"]["idx"] != 3:
        raise ValueError("Expected a mid-epoch checkpoint at update 3.")
    replay = leg(True)
    delta = matched_updates(original[3:], replay)
    if [row["step"] for row in replay] != [4, 5] or sum(len(r["windows"]) for r in replay) != 16:
        raise ValueError("Expected the next 16 windows after update 3.")
    return dict(checkpoint_step=3, original=original, replay=replay, max_abs_loss_delta=delta)


def save_report(path, report):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    temporary.replace(path)


def screen_result(root, case):
    """Read the trainer's final attempt and the last observation of each step after requeues."""
    cfg = screen_config(case, root)
    output = Path(cfg.out_path)
    row = harness.previous_result(cfg.results_path, cfg.run_id)
    if not row or (row["status"], row["steps"], row["seed"]) != ("completed", "2188", "0"):
        raise ValueError(f"{case} has no completed 2,188-update screen at seed 0.")
    probes = output / "probes" / cfg.run_id
    event, = (probes / "evaluations.jsonl").read_text().splitlines()
    metrics = json.loads(event)
    if metrics["train/step"] != 2188 or not metrics["selection/eligible"]:
        raise ValueError(f"Ineligible final evaluation for {case}.")
    for level in (1, 2):
        if (metrics[f"selection/level_{level}_collapsed"]
                or metrics[f"collapse/level_{level}_num_windows"] != 1200):
            raise ValueError(f"Invalid validation at level {level} for {case}.")
    with np.load(probes / "collapse_2188.npz") as archive:
        validation = archive["ids_val"].tolist()
    for name in ("model.pt", "embeddings.npz"):
        if not (probes / name).stat().st_size:
            raise ValueError(f"Empty {name} for {case}.")
    with (output / "updates.jsonl").open() as stream:
        by_step = {update["step"]: update for update in map(json.loads, stream)}
    if set(by_step) != set(range(1, 2189)):
        raise ValueError(f"Incomplete update history for {case}.")
    updates = [by_step[i] for i in range(1, 2189)]
    for update in updates:
        size = 3 if update["step"] % 1094 == 0 else 4
        if (len(update["crops"]) != size or any(len(c) != 2 for c in update["crops"])
                or not all(math.isfinite(x) for k, x in update.items() if k.startswith("train/"))):
            raise ValueError(f"Invalid training trace for {case} at step {update['step']}.")
    for epoch in (updates[:1094], updates[1094:]):
        if len({tuple(w) for update in epoch for w in update["windows"]}) != 8750:
            raise ValueError(f"Incomplete training epoch for {case}.")
    linear, knn = metrics["val/linear_mse"], metrics["val/knn_mse"]
    seconds = float(row["wall_minutes"]) * 60 - metrics["compute/eval_seconds"]
    if not math.isfinite(seconds) or seconds <= 0 or not all(map(math.isfinite, (linear, knn))):
        raise ValueError(f"Invalid timing or probe scores for {case}.")
    summary = dict(case=case, run=cfg.run_id, training_s=seconds, wall_minutes=float(row["wall_minutes"]),
                   mean_mse=(linear + knn) / 2, linear_mse=linear, knn_mse=knn,
                   peak_gb=float(row["peak_vram_gb"]), wait_s=sum(u["wait_s"] for u in updates),
                   collapse={k: v for k, v in metrics.items() if k.startswith("collapse/")})
    return summary, updates, validation


def screen_comparison(root, case):
    control, left, ids = screen_result(root, CASES[case].reference)
    trial, right, other_ids = screen_result(root, case)
    if ids != other_ids or len(set(ids)) != 1200:
        raise ValueError("Validation windows differ or repeat.")
    delta = matched_updates(left, right)
    return dict(control=control, trial=trial, max_abs_loss_delta=delta,
                speedup=control["training_s"] / trial["training_s"],
                mse_delta=trial["mean_mse"] - control["mean_mse"])


def screen_jobs(root):
    """One independent A100 allocation per case, including the restart diagnostic."""
    for case in (*SCREENS, "restart"):
        command = [sys.executable, "-u", str(Path(__file__).resolve()), "--root", str(root), "--e003", case]
        limit = "00:15:00" if case == "restart" else "08:00:00"
        yield case, [
            "sbatch", "--parsable", "--partition=c12m85-a100-1", "--gres=gpu:1",
            "--nodes=1", "--ntasks=1", "--cpus-per-task=8", "--mem=32G",
            "--export=ALL", "--requeue", "--open-mode=append", f"--time={limit}",
            f"--job-name=e003-{case}", f"--output={root}/%x-%j.log", f"--wrap={shlex.join(command)}",
        ]


def submit_screens(root, revision):
    """Persist each job ID immediately and attempt every submission even if one fails."""
    if any(root.iterdir()):
        raise ValueError("Use an empty directory for a new submission.")
    env = dict(os.environ, OMP_NUM_THREADS="8", E003_COMMIT=revision["git_commit"])
    env.setdefault("SBATCH_ACCOUNT", "ds_ga_1008_002-2026fa")
    for key in ("SLURM_EXPORT_ENV", "SLURM_GET_USER_ENV", "SBATCH_DEPENDENCY"):
        env.pop(key, None)
    jobs, errors = {}, {}
    for case, command in screen_jobs(root):
        result = subprocess.run(command, env=env, capture_output=True, text=True)
        if result.returncode:
            errors[case] = result.stderr.strip()
            print(f"{case} submission failed: {errors[case]}", file=sys.stderr)
        else:
            jobs[case] = result.stdout.strip().split(";")[0]
            print(f"{case} submitted as {jobs[case]}", flush=True)
        save_report(root / "jobs.json", dict(**revision, jobs=jobs, errors=errors))
    if errors:
        raise SystemExit("Some submissions failed. See jobs.json for the jobs already submitted.")


def report_screens(root):
    """Compare each available pair independently, even while other jobs are running."""
    for case in SCREENS[1:]:
        control = CASES[case].reference
        try:
            launch = json.loads((root / case / "launch.json").read_text())
            revision = {key: launch[key] for key in ("git_commit", "script_sha256")}
            check_revision(root / control / "launch.json", revision)
            report = {**revision, **screen_comparison(root, case)}
        except (OSError, ValueError, KeyError) as error:
            print(f"{case} vs {control} unavailable: {error}")
            continue
        save_report(root / case / "comparison.json", report)
        print(f"{case} vs {control}: {report['speedup']:.3f}x, mean validation MSE "
              f"{report['trial']['mean_mse']:.6f} (change {report['mse_delta']:+.6f})")


def screen_revision():
    """Identify the checked-out training code shared by every E003 stage."""
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=CONFIGS.parent, text=True).strip()

    paths = ("perf.py", "physics_hjepa", "physics_jepa", "eval", "regularizers", "configs")
    if git("status", "--porcelain", "--", *paths):
        raise RuntimeError("E003 needs committed training code and configs. Check git status.")
    return dict(git_commit=git("rev-parse", "HEAD"),
                script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())


def check_revision(path, revision):
    report = json.loads(path.read_text())
    if any(report.get(key) != value for key, value in revision.items()):
        raise ValueError(f"{path} came from a different revision. Use a fresh E003 directory.")
    return report


def run_e003(case, root):
    """Submit, train or compare. A training job reads only its own run directory."""
    if case == "report":
        return report_screens(root)
    revision = screen_revision()
    root.mkdir(parents=True, exist_ok=True)
    if case == "submit":
        return submit_screens(root, revision)
    if os.getenv("E003_COMMIT", revision["git_commit"]) != revision["git_commit"]:
        raise RuntimeError("The training checkout changed after submission.")
    if not os.getenv("SLURM_JOB_ID") or not torch.cuda.is_available() or "A100" not in torch.cuda.get_device_name():
        raise RuntimeError("E003 training requires a Burst A100 allocation.")
    hardware = dict(**revision, job=os.environ["SLURM_JOB_ID"], node=socket.gethostname(),
                    gpu=torch.cuda.get_device_name(), uuid=str(torch.cuda.get_device_properties(0).uuid),
                    torch=str(torch.__version__))
    print(json.dumps(hardware))
    if case == "restart":
        with TemporaryDirectory(dir=root) as work:
            serial = restart_check(screen_config("baseline", Path(work) / "baseline", restart=True))
            report = restart_check(screen_config("workers4", Path(work) / "workers4", restart=True))
        delta = matched_updates(serial["original"], report["original"])
        save_report(root / "restart.json", {**hardware, **report, "serial": serial,
                                            "serial_workers_max_abs_loss_delta": delta})
        print("Serial and four-worker inputs matched for five updates. Both restarts matched updates 4 and 5.")
        print("Maximum absolute loss differences for serial replay, worker replay and cross-loader comparison:",
              serial["max_abs_loss_delta"], report["max_abs_loss_delta"], delta)
        return

    cfg = screen_config(case, root)
    output = Path(cfg.out_path)
    output.mkdir(exist_ok=True)
    if (output / "launch.json").exists():
        check_revision(output / "launch.json", revision)
    os.environ.update(WANDB_RUN_GROUP=f"hjepa-e003-{root.name}", WANDB_RUN_ID=cfg.run_id,
                      WANDB_NAME=cfg.run_id, WANDB_DIR=str(output), WANDB_RESUME="allow")
    os.environ.setdefault("WANDB_ENTITY", "noga-nyu")
    os.environ.setdefault("WANDB_PROJECT", "JEPA-anti-collapse")
    config = OmegaConf.to_container(cfg, resolve=True)
    save_report(output / "launch.json", dict(**hardware, config=config))
    print(f"{cfg.run_id}: workers={cfg.train.num_workers}, chunk={cfg.model.levels[0].encoder_batch_size}, "
          f"activation checkpointing={cfg.model.checkpoint_encoder}")
    with (output / "updates.jsonl").open("a") as stream:
        screen_train(cfg, stream)
    summary, _, _ = screen_result(root, case)
    save_report(output / "summary.json", {**hardware, **summary})


@contextmanager
def offline_fixture(root):
    """Keep the CPU test independent of the user's data and credentials."""
    values = dict(THE_WELL_DATA_DIR=root, HF_TOKEN="test", WANDB_API_KEY="test", HF_BUCKET="test/offline")
    previous = {key: os.getenv(key) for key in values}
    os.environ.update(values)
    try:
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def self_test():
    """Exercise the real reader and update loop on a temporary, tiny CPU fixture."""
    from shutil import copyfile
    from unittest import TestCase
    import h5py

    torch.set_num_threads(2)
    with TemporaryDirectory() as root, offline_fixture(root):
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
        for case, expected in zip(SCREENS, [(0, True, 8), (4, True, 8), (4, True, 32), (4, False, 8)], strict=True):
            screen = screen_config(case, Path(root))
            assert (screen.train.num_workers, screen.model.checkpoint_encoder,
                    screen.model.levels[0].encoder_batch_size) == expected
            assert screen.train.seed == 0 and screen.train.num_epochs == 2
            assert screen.train.restart_every == 50 and screen.train.wandb and screen.results_path
        # Keep the mid-epoch save and both replayed updates inside the first epoch.
        copyfile(folder / "tiny.h5", folder / "second.h5")
        originals = {}
        for case in ("baseline", "workers4"):
            check = screen_config(case, Path(root) / case, restart=True)
            check.dataset, check.model = cfg.dataset, cfg.model
            check.train.device = "cpu"
            report = restart_check(check)
            assert report["max_abs_loss_delta"] == 0
            originals[case] = report["original"]
            for leg in ("original", "replay"):
                readers = {tuple(reader) for row in report[leg] for reader in row["readers"]}
                if case == "baseline":
                    assert readers == {(-1, os.getpid())}
                else:
                    assert {worker for worker, pid in readers} == set(range(4))
                    assert len({pid for worker, pid in readers}) == 4
        assert matched_updates(originals["baseline"], originals["workers4"]) == 0
        for field in ("windows", "crops", "train/lr", "input_sha256"):
            wrong = deepcopy(report["replay"])
            wrong[0][field] = None
            with TestCase().assertRaisesRegex(ValueError, "Unmatched"):
                matched_updates(report["original"][3:], wrong)
        jobs = dict(screen_jobs(Path(root)))
        assert set(jobs) == {*SCREENS, "restart"}
        for case, command in jobs.items():
            assert not any("dependency" in arg for arg in command)
            assert shlex.split(command[-1].removeprefix("--wrap="))[-2:] == ["--e003", case]
        assert CASES["workers4"].reference == "baseline"
        assert all(CASES[case].reference == "workers4" for case in SCREENS[2:])
        launch = Path(root) / "launch.json"
        revision = dict(git_commit="a", script_sha256="b")
        save_report(launch, revision)
        assert check_revision(launch, revision) == revision
        with TestCase().assertRaisesRegex(ValueError, "different revision"):
            check_revision(launch, dict(revision, git_commit="c"))
    print("CPU self-test passed.")


def plot_e002():
    """Render the two E002 figures offline. No training data or CUDA allocation required."""
    import matplotlib as mpl
    from matplotlib.figure import Figure

    folder = CONFIGS.parent / "index" / "E002"
    with (folder / "results.tsv").open(newline="", encoding="utf-8") as source:
        ledger = list(csv.DictReader(source, delimiter="\t"))

    def group(job, case, count):
        rows = [r for r in ledger if (r["job_id"], r["case"]) == (job, case)]
        expected = {f"{case}.{i}.json" for i in range(1, count + 1)}
        if len(rows) != count or {r["report"] for r in rows} != expected:
            raise ValueError(f"Missing or duplicate E002 reports for {job}/{case}")
        for row in rows:
            if (row["gpu_model"] != "NVIDIA A100-SXM4-40GB" or row["comparison"] not in ("matched", "control")
                    or (row["seed"], row["warmup"], row["steps"]) != ("0", "10", "30")
                    or int(row["workers"]) != CASES[case].workers):
                raise ValueError(f"Unexpected E002 settings for {job}/{row['report']}")
        return rows

    def values(rows, field, divisor=1):
        data = np.array([float(row[field]) for row in rows]) / divisor
        if not np.isfinite(data).all() or (data < 0).any():
            raise ValueError(f"Invalid {field} in E002")
        return data

    serial = group("78958", "baseline", 5)
    parallel = group("78958", "workers4", 3)
    scaling = {n: group("79026", f"workers{n}", 5 if n == 4 else 1) for n in (1, 2, 3, 4, 6)}
    compute = [scaling[4]] + [group("79026", f"workers4-{c}", 3) for c in ("no-checkpoint", "chunk32", "bf16")]

    ink, blue, gray = "#191E23", "#006BA6", "#525B61"

    def panels(first, second, shared=False):
        fig = Figure(figsize=(180 / 25.4, 81 / 25.4))
        a, b = fig.subplots(1, 2, sharey=shared, width_ratios=(1.14, 1) if shared else (1, 1))
        fig.subplots_adjust(left=.193 if shared else .14, right=.977, bottom=.18, top=.767,
                            wspace=.16 if shared else .43)
        for x, letter, title in ((.018, "A", first), (.61 if shared else .516, "B", second)):
            fig.text(x, .935, letter, weight="bold", size=11, va="center")
            fig.text(x + .034, .935, title, weight="bold", size=9.5, va="center")
        for ax in (a, b):
            ax.set_axisbelow(True)
            ax.tick_params(axis="y", length=0, pad=6)
            ax.grid(axis="x", lw=.55, color="#DEE3E7")
        return fig, a, b

    def paired(ax, labels, series, limits, ticks):
        """Vertical offset separates the two estimates without changing their times."""
        ax.set(ylim=(len(labels) - .49, -.51), yticks=range(len(labels)), yticklabels=labels,
               xlim=limits, xticks=ticks, xlabel="Time per update (s)")
        for (name, samples), dy, marker, color, fill in zip(
                series, (-.18, .18), ("o", "s"), (ink, blue), ("white", blue), strict=True):
            for i, data in enumerate(samples):
                y = i + dy
                mid = np.median(data)
                ax.errorbar(mid, y, xerr=[[mid - data.min()], [data.max() - mid]], fmt="none",
                            ecolor=color, elinewidth=.85, capsize=2.1, capthick=.8)
                ax.plot(mid, y, marker, ms=4.3, mfc=fill, mec=color, mew=.9,
                        clip_on=False, label=name if i == 0 else None)
                ax.annotate(f"{mid:.3f}" if mid < .1 else f"{mid:.2f}", (data.max(), y),
                            xytext=(5, 0), textcoords="offset points", va="center", color=color,
                            size=7.5, bbox={"fc": "white", "ec": "none", "pad": .25})
        ax.legend(ncol=2, frameon=False, loc="lower left", bbox_to_anchor=(0, 1.05), borderaxespad=0,
                  borderpad=0, handlelength=1, handletextpad=.4, columnspacing=1.4)

    def bars(ax, samples, highlight=None):
        for i, data in enumerate(samples):
            mid = np.median(data)
            focus = i == highlight
            ax.barh(i, mid, height=.48, color=blue if focus else "#A0B2BF",
                    edgecolor=ink if focus else gray, linewidth=.45, hatch="///" if focus else None)
            if data.min() != data.max():
                ax.errorbar(mid, i, xerr=[[mid - data.min()], [data.max() - mid]],
                            fmt="none", color=ink, capsize=3, elinewidth=.9)
            ax.annotate(f"{mid:.2f}", (data.max(), i), xytext=(5, 0), textcoords="offset points",
                        va="center", size=8, weight="bold" if focus else "normal")

    def export(fig, name, title):
        fig.savefig(folder / f"{name}.pdf", metadata={"Title": title, "CreationDate": None})
        fig.savefig(folder / f"{name}.svg", metadata={"Title": title, "Date": None})
        fig.savefig(folder / f"{name}.png", dpi=600, metadata={"Title": title})

    with mpl.rc_context({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "font.size": 8, "text.color": ink, "axes.labelcolor": ink, "axes.labelsize": 9,
        "axes.labelpad": 5, "axes.spines.top": False, "axes.spines.right": False,
        "axes.spines.left": False, "axes.edgecolor": gray, "axes.linewidth": .65,
        "xtick.color": ink, "ytick.color": ink, "xtick.major.width": .6, "xtick.major.size": 3,
        "pdf.fonttype": 42, "svg.fonttype": "none", "svg.hashsalt": "E002", "hatch.linewidth": .55,
        "savefig.bbox": None, "savefig.facecolor": "white", "figure.facecolor": "white",
    }):
        fig, phases, workers = panels("Update and phase times", "Update time by worker count")
        fields = ("batch_wait_ms", "forward_ms", "backward_ms")
        phase_times = [(label, [values(rows, "seconds_per_update")] + [values(rows, k, 1000) for k in fields])
                       for label, rows in (("Serial (n = 5)", serial), ("4 workers (n = 3)", parallel))]
        paired(phases, ["Full update", "Batch wait", "Forward", "Backward"], phase_times, (0, 8.8), range(0, 9, 2))
        workers.set(ylim=(len(scaling) - .5, -.5), yticks=range(len(scaling)),
                    yticklabels=["1 worker" if n == 1 else f"{n} workers" for n in scaling],
                    xlim=(0, 8.8), xticks=range(0, 9, 2), xlabel="Time per update (s)")
        bars(workers, [values(rows, "seconds_per_update") for rows in scaling.values()],
             highlight=list(scaling).index(4))
        export(fig, "throughput", "E002. Data loading and H-JEPA update time on A100")

        fig, timings, memory = panels("Update time with four workers", "Peak GPU allocation", shared=True)
        paired(timings, ["FP32 control", "Checkpointing off", "Chunk size 32", "BF16"],
               [("Trial mean", [values(rows, "seconds_per_update") for rows in compute]),
                ("Trial p95", [values(rows, "p95_ms", 1000) for rows in compute])],
               (1.86, 2.6), np.arange(1.9, 2.6, .1))
        memory.set(xlim=(0, 20), xticks=range(0, 21, 5), xlabel="GPU memory (GB)")
        bars(memory, [values(rows, "allocated_peak_bytes", 1e9) for rows in compute])
        export(fig, "encoder", "E002. H-JEPA update time and peak GPU memory with four workers")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("case", nargs="?", choices=CASES)
    mode.add_argument("--self-test", action="store_true", help="Run a small offline CPU check")
    mode.add_argument("--plot", action="store_true", help="Regenerate the E002 figures from saved A100 trials")
    mode.add_argument("--e003", choices=("submit", "report", "restart", *SCREENS),
                      help="Submit independent Burst jobs, compare available pairs or run a single case")
    parser.add_argument("--root", type=Path, help="Shared E003 directory for this set of Slurm jobs")
    mode.add_argument("--compare", nargs=2, type=Path, metavar=("CONTROL", "TRIAL"),
                      help="Check matching inputs and compare two JSON reports")
    parser.add_argument("--schedule", choices=["screen", "rapid"], default="screen", help="Defaults to screen")
    parser.add_argument("--screen", choices=sorted(p.stem for p in (CONFIGS / "screen").glob("*.yaml")),
                        default=LONG, help=f"Defaults to {LONG}")
    parser.add_argument("--warmup", type=int, default=10, help="Warmup optimizer updates (default 10)")
    parser.add_argument("--steps", type=int, default=30, help="Timed optimizer updates (default 30)")
    args = parser.parse_args()
    if args.e003:
        if args.root is None or args.schedule != "screen" or args.screen != LONG:
            parser.error("E003 requires --root and the default long-context screen.")
        return run_e003(args.e003, args.root.resolve())
    if args.plot:
        return plot_e002()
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
