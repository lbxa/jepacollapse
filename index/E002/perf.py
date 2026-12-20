"""Time short H-JEPA trials and plot the E002 measurements."""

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
import socket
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
from physics_hjepa.hjepa import HierarchicalJEPA
from physics_hjepa.train_hjepa import probe_shape
from physics_jepa.data import get_dataset
from physics_jepa.utils.hydra import compose
from physics_jepa.utils.model_utils import CosineLRScheduler


HERE = Path(__file__).resolve().parent
CONFIGS = HERE.parents[1] / "configs"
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
    cfg = deepcopy(cfg)
    data, train = cfg.dataset, cfg.train
    # Preserve E002's serial, checkpointed control as production defaults change.
    train.num_workers = 0
    train.prefetch_factor = None
    cfg.model.checkpoint_encoder = True
    base_config = OmegaConf.to_container(cfg, resolve=True)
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
        cfg = compose(str(CONFIGS / "e001/standard" / f"{LONG}.yaml"), [
            "train.device=cpu", "dataset.num_chans=1", "dataset.resolution=16",
            "model.dims=[2,4,4,8]", "model.num_res_blocks=[1,1,1,1]",
        ])
        baseline = benchmark(cfg, "baseline", 1, 2)
        assert baseline["checkpoint_encoder"] and baseline["workers"] == 0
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
            assert trial["checkpoint_encoder"] == (case != "no-checkpoint")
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


def plot_e002():
    """Render the two E002 figures offline. No training data or CUDA allocation required."""
    import matplotlib as mpl
    from matplotlib.figure import Figure

    with (HERE / "results.tsv").open(newline="", encoding="utf-8") as source:
        ledger = list(csv.DictReader(source, delimiter="\t"))
    with (HERE / "untrained.tsv").open(newline="") as source:
        control, = (row for row in csv.DictReader(source, delimiter="\t") if row["chunk"] == "8")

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
        fig = Figure(figsize=(180 / 25.4, 89 / 25.4))
        a, b = fig.subplots(1, 2, sharey=shared, width_ratios=(1.14, 1) if shared else (1, 1))
        fig.subplots_adjust(left=.193 if shared else .14, right=.977, bottom=.25, top=.78,
                            wspace=.16 if shared else .43)
        for x, letter, title in ((.018, "A", first), (.61 if shared else .516, "B", second)):
            fig.text(x, .935, letter, weight="bold", size=11, va="center")
            fig.text(x + .034, .935, title, weight="bold", size=9.5, va="center")
        # Validation is a separate measurement, with no time or memory equivalent.
        fig.text(.5, .045, f"Untrained baseline  ·  FP32 control, seed 0 (reconstructed)  ·  "
                 f"Linear MSE {float(control['linear_mse']):.4f}  ·  kNN MSE {float(control['knn_mse']):.4f}",
                 ha="center", va="center", color=gray, size=8)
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
        fig.savefig(HERE / f"{name}.pdf", metadata={"Title": title, "CreationDate": None})
        svg = StringIO()
        fig.savefig(svg, format="svg", metadata={"Title": title, "Date": None})
        # Matplotlib emits trailing spaces on multiline path coordinates.
        with (HERE / f"{name}.svg").open("w", encoding="utf-8") as output:
            output.writelines(line.rstrip() + "\n" for line in svg.getvalue().splitlines())
        fig.savefig(HERE / f"{name}.png", dpi=600, metadata={"Title": title})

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
    mode.add_argument("--compare", nargs=2, type=Path, metavar=("CONTROL", "TRIAL"),
                      help="Check matching inputs and compare two JSON reports")
    parser.add_argument("--schedule", choices=["standard", "rapid", "screen"], default="standard")
    parser.add_argument("--experiment", "--screen", default=LONG,
                        choices=sorted(p.stem for p in (CONFIGS / "e001/standard").glob("*.yaml")),
                        help=f"Defaults to {LONG}")
    parser.add_argument("--warmup", type=int, default=10, help="Warmup optimizer updates (default 10)")
    parser.add_argument("--steps", type=int, default=30, help="Timed optimizer updates (default 30)")
    args = parser.parse_args()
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
    schedule = "standard" if args.schedule == "screen" else args.schedule
    cfg = compose(str(CONFIGS / "e001" / schedule / f"{args.experiment}.yaml"))
    report = benchmark(cfg, args.case, args.warmup, args.steps)
    print(f"{args.case}: {report['seconds_per_update']:.3f} s/update, "
          f"{report['windows_per_second']:.2f} windows/s", file=sys.stderr)
    print(json.dumps(report, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
