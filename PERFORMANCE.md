# H-JEPA training performance

**First decision.** How much of the five-hour run can we explain by the input
path? Time the long-context screen with real shuffled windows (A), repeat one
GPU-resident microbatch (B), then repeat A on the same GPU. If B saves much
more time than the two baselines differ, test loader workers first. If A and B
are close, test activation checkpointing first. Both costs may matter.

**Status.** No A100 probe results yet. [perf.py](perf.py) runs one isolated
trial. On synthetic CPU windows, all 16 logged training fields matched the
trainer exactly for the first three updates. That checks loop fidelity only.
No training defaults have changed. Review the measurements before approving
a production change, a cache allocation, a combination of changes or a longer run.

[Run on Burst](#first-burst-measurement) · [Compare cases](#one-change-per-comparison) · [Interpret the timings](#reading-the-results)

## What the runs establish

The supplied run revision is [2010df0b](https://github.com/lbxa/jepacollapse/tree/2010df0bd1363b8f0ddedd90e431f4caf57ae111).
Compared with that revision, `bdb766b` has the same H-JEPA update loop, model,
data reader, regularizer, tracking and presets. Environment checks and artifact
handling have since changed. The newer Hugging Face uploads cannot explain the
historical times.

All ten completed seed-0 rows in [results.tsv](results.tsv) are **standard
screens** from job 78036. Their mean was **242.82 min (4.05 h)**, median
238.81 min and range 199.15–297.52 min. The array consumed 40.47 GPU-hours.
Selected rows below divide elapsed time by 2,188 updates, including evaluation.

| Contexts (L1 / L2) | CNN frames per example | Minutes | Elapsed s/update | Peak allocated GB |
|---|---:|---:|---:|---:|
| 3 / absent | 8 | 199.15 | 5.46 | 2.54 |
| 11 / absent | 24 | 242.36 | 6.65 | 2.61 |
| 3 / 3 | 12–16 | 215.73 | 5.92 | 2.58 |
| 11 / 6 | 26–28 | 297.52 | 8.16 | 2.63 |

These rows all use window 2 and stride 2 at L1 and stride 2 where L2 is present.
Tripling the single-level frame count coincided with 21.7% more elapsed time. This
suggests substantial work outside the frame CNN. Context also changes predictor
and loss work. Cache state, concurrent readers and GPU placement are unknown.
The rows cannot identify the cause.

| [Schedule](README.md#burst-schedules) | Starts per trajectory | Windows/epoch | Updates/epoch | Two epochs |
|---|---:|---:|---:|---:|
| [Screen](configs/train_hjepa_screen.yaml), every frame | 50 | 8,750 | 1,094 | 2,188 |
| [Rapid](configs/train_hjepa_rapid.yaml), every eighth frame | 7 | 1,225 | 153 | 306 |

Both use two windows per microbatch and four microbatches per update.
Screen ends each epoch with three microbatches in its last update. Rapid
drops one unpaired window. The **7.15×** difference in updates changes the
research budget. The README reports 38–44 minutes on rapid and estimates
4 h 35 min on screen. Rapid job 77881 spent 37.5 minutes training and 6.7
evaluating the slowest case. That evaluation alone exceeds the five-minute
micro target. Any change to evaluation coverage needs its own decision.

The [30-epoch preset](configs/train_activematter_hjepa.yaml) implies 32,820
updates at full density. At an assumed 7.96 training seconds/update that is
72.6 hours before final evaluation. This is a long-context planning scenario.
The default 3/3 model was faster. Its two-epoch wall time scaled by 15 gives
53.9 hours and charges final evaluation 15 times. Use measured training
seconds/update × 32,820 plus periodic saves and **one** measured final pass
for a better forecast.

## Where time could go

1. **Main-process input.** The [trainer](physics_hjepa/train_hjepa.py#L46)
   builds its own [DataLoader](https://docs.pytorch.org/docs/2.14/data.html#torch.utils.data.DataLoader)
   with zero workers. The [reference loader](physics_jepa/data.py#L762) has
   worker options. Eight allocated CPUs can still run threaded tensor operations.
   [Each sample](physics_jepa/data.py#L174) reads every field for 32 frames,
   assembles context and target, makes contiguous tensors and resizes on CPU.
   Collation and [CPU concatenation followed by a blocking copy](physics_hjepa/train_hjepa.py#L138)
   move **134.75 MiB per microbatch, 539 MiB per full update** at 11 channels,
   224 × 224, FP32. The model selects frames after transfer.
2. **Repeated reads.** [Active Matter](https://polymathic-ai.org/the_well/datasets/active_matter/#about-the-data)
   has 81 frames at 256 × 256 per trajectory. With 175 training trajectories
   there are 14,175 unique frames. Adjacent starts share 31 of 32 frames, yet
   training shuffles windows globally. Two dense epochs request
   2 × 8,750 × 32 = 560,000 frames, **39.5 accesses per unique frame**.
   At 11 FP32 channels this is 1.615 TB of logical source data and 1.236 TB
   after resizing. HDF5 chunk layout, filesystem caches and contention determine
   physical I/O. Measure those separately if A/B points to input.
3. **Recomputation.** [Activation checkpointing](physics_hjepa/hjepa.py#L144)
   applies to both encoders in training. Backward can
   [recompute intermediates](https://docs.pytorch.org/docs/2.14/checkpoint.html).
   The observed 2.63 GB peak is about 6.6% of a nominal 40 GB card. Actual
   free memory, allocator reservations and the peak without checkpointing
   need measurement.
4. **Encoder calls.** [Teacher-forced crops](physics_hjepa/hjepa.py#L263)
   select the union of frames required across levels. The 11/6 model has
   2,090,544 parameters and a [21-block frame CNN](physics_hjepa/hjepa.py#L12).
   Its 52–56 frames per microbatch take seven calls at chunk 8, or **28 calls
   per update** before recomputation. Chunk 32 takes two calls per microbatch.
   This changes CNN batching while preserving the [five shuffled VICReg
   chunks per level](regularizers/vicreg.py#L28). Increasing the microbatch
   and reducing accumulation would change those statistics.
5. **Measurement and fixed costs.** [Tracking](eval/tracking.py#L166) samples
   device utilization once at epoch end. A reported 87% is a snapshot.
   [Step metrics](eval/tracking.py#L133) reduce losses and read gradient norms
   on the host. [Restart files](physics_hjepa/train_hjepa.py#L112) are separate
   from activation checkpointing. The [launcher](scripts/active_matter/run_hjepa.sh#L176)
   requests a save every 50 updates plus epoch boundaries, giving 45 restart
   writes and two model writes per screen. The [final evaluation](eval/harness.py#L211)
   shares encoding for probes and collapse checks and already [reuses frozen
   frame features](physics_hjepa/export_embeddings.py#L42). TSV elapsed time
   starts after setup, can include resumed attempts and ends before publication.

## First Burst measurement

Use the [repo setup](README.md#setup), the same code and the full training
split. The smoke job changes the shard set, stride and warmup schedule.
The optional `python perf.py --self-test` uses temporary
synthetic HDF5 on CPU. It checks the measurement loop, ordering, crop counts,
replay and first-update metrics. Its timings have no bearing on A100 performance.

After approval, request one [interactive Slurm allocation](https://slurm.schedmd.com/srun.html)
from the repo root on Burst. Use the account for your allocation. At 8.16 s
per update, 40 updates would take about 5.4 min per trial. This is a sizing
estimate. Allow extra time for imports, indexing and variable storage load.

```bash
unset SLURM_EXPORT_ENV SLURM_GET_USER_ENV
srun --account=ds_ga_1008_002-2026fa --partition=c12m85-a100-1 \
  --nodes=1 --ntasks=1 --cpus-per-task=8 --gres=gpu:1 --mem=32G \
  --time=00:30:00 --export=ALL --pty bash -i
```

In the allocated shell, run each command sequentially. Each process starts
fresh. Keep the output directory for comparisons. Use a new name on retries.

```bash
source scripts/env_setup.sh
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
out="/scratch/$USER/jepacollapse/perf/$SLURM_JOB_ID"
mkdir -p "$out"
python perf.py baseline > "$out/a1.json"
python perf.py resident > "$out/b.json"
python perf.py baseline > "$out/a2.json"
python perf.py --compare "$out/a1.json" "$out/a2.json"
python perf.py --compare "$out/a1.json" "$out/b.json"
python perf.py --compare "$out/a2.json" "$out/b.json"
```

Defaults match `screen=l1-w2s2c11_l2-w1s2c6`, seed 0, 224 × 224,
teacher forcing, AdamW and the full two-epoch LR schedule. Each process
performs **10 warmup + 30 timed optimizer updates** (120 timed microbatches,
240 window slots). The script reads only train data. It keeps local loss and
gradient reductions, drops progress rendering and skips service logging,
checkpoint files, evaluation, uploads and TSV writes. Redirect stdout to
scratch for JSON. The brief rate goes to stderr. Confirm that `source` shows
175 trajectories at 256 × 256 and `windows` is 8,750 for the standard screen.

For a wiring check only, use `--warmup 1 --steps 2`. To investigate a different
job, set the same `--schedule rapid` or `--screen l1-w2s2c3_l2-w1s2c3` on both
sides and collect a fresh control. Release the allocation with `exit` when done.

## One change per comparison

Run `python perf.py CASE` with the case and control from each row in separate
processes. The CLI accepts a single case and checks the reference when
comparing files.

| Case | Compare against | Only change | Evidence to inspect |
|---|---|---|---|
| A · `baseline` | `baseline` | Repeat unchanged | Noise, cache warming and drift |
| B · `resident` | `baseline` | Reuse the first real microbatch already on the GPU | Time saved bypassing reads, resizing, collation, concatenation and transfer together |
| C · `workers4` | `baseline` | 0 → 4 workers with their default prefetch of 2 each | Loader wait, p95, throughput, host memory |
| C · `prefetch1` | `workers4` | 2 → 1 queued batch per worker | Queue pressure versus stalls |
| C · `pin-loader` | `workers4` | Enable loader pinning only | Check `transfer_pinned` after concatenation |
| C · `pin-cat` | `workers4` | Pin the concatenated tensor instead | Count the extra host copy in `cat`. Transfer remains blocking |
| D · `no-checkpoint` | `baseline` | Disable activation checkpointing | Backward time and peak allocated/reserved memory |
| E · `chunk32` | `baseline` | Level 1 encoder chunk 8 → 32 | 28 → 8 forward calls/update, wall time, memory |
| F · `bf16` | `baseline` | [BF16 autocast](https://docs.pytorch.org/docs/2.14/amp.html) for the model, all VICReg operations in FP32 | Forward/backward, finite gradients, numerical drift and later validation |

B still draws crops and runs forward, backward and AdamW. It repeats two
windows, so its losses and effective data diversity change. **B is a diagnostic
only.** Its time gap estimates how much the whole input path could matter.
It cannot isolate disk latency or predict a deployable cache speedup.

For C, eight prefetched microbatches alone can occupy 1.05 GiB. Check
`/dev/shm` and the 32 GB host budget. Each worker has its own [file handles,
buffers and HDF5 caches](physics_jepa/data.py#L264). Stop on memory failures
and record the failed case. Keep microbatch and accumulation fixed.

## Reading the results

- **Primary metric** is `seconds_per_update` over the synchronized measured
  loop. Lower is better. `windows_per_second` counts processed slots. Report
  p50 and p95 in `ms_per_update.update` as well as the mean. Setup and warmup
  are separate. `--compare` computes control time / trial time and percentage
  time saved. A negative saving is a slowdown.
- **Phase measurements** sum the four microbatches per update. Host timers
  cover `next`, `cat`, `transfer_host` and `metrics`. [CUDA events](https://docs.pytorch.org/docs/2.14/notes/cuda.html#asynchronous-execution)
  cover `transfer`, `forward`, `backward` and `optimizer` on the current stream.
  Synchronization occurs at update boundaries. Host work can overlap prior
  kernels. Blocking copies and scalar reads can wait for earlier work, and
  stream intervals can include idle time. **Do not add these columns.**
- **Resource checks** include measured peak allocated/reserved bytes and
  free-memory snapshots. `samples` records roughly one driver utilization
  sample per second and process-tree RSS. Missing readings are null. RSS may
  count shared pages multiple times. Use the time series to locate stalls.
- **Correctness** starts with matching revision, probe hash, GPU, workload,
  thread count and budget. The comparator checks window IDs (except B),
  crops, frame counts and LR for every warmup and timed update. It reports
  maximum absolute metric differences. Check first-step loss, per-level
  terms and gradient norm against A/A variation. Investigate drift before
  accepting a speedup. A short run cannot establish scientific equivalence.

**Proposed decision rule.** Use A/A to estimate noise. For a promising change,
collect at least three matched pairs, alternating order on the same GPU with
no competing jobs. Record the order and any storage contention. Require
consistent improvement and median time saved above both 5% and the absolute
A/A drift. If the result is unclear, lengthen the timed window. Inspect p95,
memory and numerical differences before deciding. Keep each pair's JSON.

| Job and order | Control → trial | s/update | p95 ms | Saved % | Peak GB | Correctness and decision |
|---|---|---:|---:|---:|---:|---|
| Pending | A → A | — | — | — | — | Establish noise |
| Pending | A → B | — | — | — | — | Choose input or compute test |

## Decisions after the first probe

- **If input dominates**, try C. If waits persist, measure HDF5 read, field
  assembly and resize costs separately. A full cache of unique resized FP32
  inputs would require **31,294,771,200 bytes (31.3 GB, 29.15 GiB)** before
  staging, activations and allocator overhead. First measure device headroom.
  Seek approval for a bounded cache trial with identical shuffled windows,
  exact tensor checks and cold-fill time charged. Never reuse trainable
  encoder outputs across optimizer updates.
- **If compute dominates**, test D and E independently, then F. Keep the
  original prediction objective, data order and evaluation fixed. Before
  adopting a candidate, verify full gradients and restart behavior, then
  compare fixed-seed loss curves, per-level collapse, validation ridge and
  kNN scores at equal budgets. Leave test scoring for final selection.
- **If the short control is much faster than the historical run**, investigate
  sustained storage contention, restart writes, online logging and final
  evaluation separately. Use the actual job's `compute/eval_seconds` from
  `evaluations.jsonl` where available. Compare elapsed time over the same
  boundaries before extrapolating.
- **G requires approval.** Only combine independently verified improvements.
  Add one to the accepted control at a time and remeasure interactions and
  memory. There is no combined case in the probe.
