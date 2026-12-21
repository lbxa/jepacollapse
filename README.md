# JEPA collapse

We study representation collapse in hierarchical joint embedding predictive
architectures (H-JEPA). Our Active Matter experiments vary the temporal context
at each level and build on the reference JEPA from
[Representation Learning for Spatiotemporal Physical Systems](https://arxiv.org/abs/2603.13227).
We check every level for collapse and measure how well the frozen representation
predicts the physical parameters α and ζ.

**Submitted model.** The team's leaderboard entry is pooled VICReg (seed 1, test MSE 0.2189 linear and
0.2514 k-NN). Its criterion, runs, weights, scores and reproduction commands are in
[index/E008/pooled-vicreg.md](index/E008/pooled-vicreg.md). The environment is described in [ENV.md](ENV.md).

[Methodology](#experiment-methodology) · [Setup](#setup) · [Run experiments](#run-experiments) · [Evaluation](#evaluation) · [Metrics and artifacts](#metrics-and-artifacts) · [Model](#active-matter-model) · [Baselines](#baselines)

## Research Workflow

1. Design and register. Follow the experiment methodology below. Reserve an experiment ID and document the investigation in `index/EXYZ/EXYZ.mdx`.
2. Branch. Create a research branch from an up-to-date main using `git checkout -b research/EXYZ main`.
3. Implement.
   - Place implementation changes in their respective source modules.
   - Give each H-JEPA run a [standalone YAML file](#run-one-configuration) with its seed and all training settings. Link each file from the experiment matrix.
   - Place reproducible Slurm launch scripts under scripts/.
4. Validate. Run a fast smoke test covering configuration, data loading, training, checkpointing and evaluation.
5. Submit and monitor. Push the tested revision, verify it on the cluster and launch independent configurations in parallel. 
    a. Record commit hashes, seeds, Slurm job IDs and W&B run IDs.
6. Evaluate and document. Record run summaries in `results.tsv`. Store analyses, diagnostics, figures and conclusions in `index/EXYZ/` so it becomes self-contained.
7. Decide. Record whether to reject, repeat, scale up or adopt the change. Repeat promising findings across seeds before drawing conclusions. Reserve the test split for final selection

## Experiment methodology

We test many hypotheses at low cost, then spend more compute on effects
that survive validation and repeat across seeds. For each comparison, keep
the training budget, evaluation windows and evaluation intervals fixed.

### Experiment flow

```mermaid
flowchart TD
    A[Form a hypothesis] --> B[Configure a baseline and variants]
    B --> C[Train in parallel]
    C --> D[Run frozen probes and check each level for collapse]
    D --> E[Log scores, diagnostics and compute]
    E --> F{Eligible and promising?}
    F -->|No| G[Record the finding]
    F -->|Yes| H[Repeat across seeds]
    H --> I{Reproducible?}
    I -->|No| G
    I -->|Yes| J[Scale up and repeat validation]
    J --> K[Select the final checkpoint and score the test split once]
    G --> A
```

The [evaluation harness](eval/harness.py) scores checkpoints, checks eligibility
and records results automatically. We review the diagnostics and decide which
experiments to repeat or scale up.

### Experiment scale

| Stage | Target runtime per run | Purpose |
| --- | ---: | --- |
| Smoke | 10–30 seconds | Check implementation correctness |
| Micro | 2–5 minutes | Test hypotheses quickly |
| Small | 15–30 minutes | Validate promising results |
| Full | Hours | Establish final results |

These are planning targets. The [Burst schedules](#burst-schedules) have their
own training budgets and time limits. In particular, the Burst smoke job
exercises the entire training and evaluation pipeline on a subset.

### Experiment index

> Untracked experiments might as well not exist.

The experiment index found at `index/` tracks all of our experiments and decision making process around them.

This is essential information to colocate with the experimental code.

## Setup

Run the commands from the repository root in Bash. The project requires
Python 3.12+ and PyTorch 2.0+. The training presets use CUDA.

### Install and check the data

Install the dependencies from [uv.lock](uv.lock). Set `THE_WELL_DATA_DIR` to
the **parent** of `active_matter`. On Burst, omit the export to use
`/scratch/$USER`. The HDF5 shards belong under
`$THE_WELL_DATA_DIR/active_matter/data/{train,valid,test}`.

```bash
uv sync --locked
export THE_WELL_DATA_DIR=/path/to/the_well
source scripts/env_setup.sh
python -m physics_hjepa.run configs/e004_e005/5-11-6-seed1.yaml --check-config
```

Source [scripts/env_setup.sh](scripts/env_setup.sh) once per interactive
session to activate `.venv`. The launchers source it automatically.
`--check-config` reads the training index and prints the window count,
parameter count, probe grid and feature count without training or logging a run.
Run the CPU tests with `python -m unittest discover -s tests`.

### Configure experiment tracking

Both Active Matter trainers enable Weights & Biases (W&B) logging and Hugging
Face uploads by default. Set **all three variables** in the repository root's
gitignored `.env` file or export them in the shell. Use
[.env.example](.env.example) as a template.

| Variable | Required for |
| --- | --- |
| `WANDB_API_KEY` | Online W&B logging. A cached login alone does not satisfy the check. |
| `HF_TOKEN` | Write access to the destination bucket |
| `HF_BUCKET` | Hugging Face bucket ID in `owner/name` form. The project uses the private [`ds-ga-1008-fl26/jepacollapse`](https://huggingface.co/buckets/ds-ga-1008-fl26/jepacollapse) bucket. |

Shell values take precedence, including empty values. Keep credentials out of
training configs and command arguments. Check the environment before running
experiments without loading data or contacting either service.

```bash
python -m eval.environment
```

The check lists missing or blank variables and rejects malformed bucket IDs.
Both trainers check before dataset and GPU setup. The launchers also check
before `torchrun` or Slurm submission. The same requirements apply to smoke
jobs, offline runs, `--check-config`, `--test-only` and the harness's final test.
The services verify credentials and permissions when used.

Direct runs use your configured W&B entity and the project `JEPA-anti-collapse`.
The Burst launcher defaults to the shared workspace below. Set these variables
to choose a different destination.

```bash
export WANDB_ENTITY=noga-nyu
export WANDB_PROJECT=JEPA-anti-collapse
```

Use `WANDB_MODE=offline` to sync later or pass `train.wandb=false` to skip
W&B. These options control network activity. For local-only
training, pass `train.wandb=false +embeddings_bucket=null`. This keeps
evaluation and the TSV summary. The Burst smoke job uses these overrides.

### Store checkpoints and embeddings

At every probe or collapse check, the primary worker saves the weights and
configuration in `<out_path>/probes/<run_id>/checkpoints/<step>/` and uploads
them to `hf://buckets/<HF_BUCKET>/<run_id>/checkpoints/<step>/` before scoring.
The step counts optimizer updates. Step 0 holds the untrained model. Rejected
checkpoints and fully collapsed runs keep their snapshots too. H-JEPA stores
its predictors in `model.pt`. JEPA saves them separately when present.

After a successful run, the primary worker uploads the [selected checkpoint](#checkpoint-selection)
and its matching embeddings to `hf://buckets/<HF_BUCKET>/<run_id>/`.
Reusing a run ID replaces files with the same name.

| Model | File | Contents | W&B summary |
| --- | --- | --- | --- |
| Both | `embeddings.npz` | Frozen embeddings for all three splits | `val/embeddings_uri` |
| H-JEPA | `model.pt` | Selected weights and configuration | `val/checkpoint_uri` |
| JEPA | `ConvEncoder.pth` | Selected encoder weights | `val/checkpoint_uri` |
| JEPA | `ConvPredictor.pth` | Matching predictor weights | `val/predictor_uri` |
| JEPA | `config.yaml` | Configuration required beside the encoder weights | `val/config_uri` |

To [reproduce the embeddings](#manual-export-and-validation), download the
checkpoint files for that model into one directory. The bucket upload excludes
training restart state and collapse arrays.

Use `+embeddings_bucket=null` to disable uploads or `HF_HUB_OFFLINE=1` to
run Hugging Face offline. Use `+embeddings_bucket=owner/name`
to redirect all uploads. If a transfer fails, the harness warns and keeps the
local files and TSV result. It retries failed step uploads once when the run
ends. H-JEPA carries pending steps across restarts.

<details>
<summary>Back up existing checkpoints or repair a failed upload on Burst</summary>

The [backfill command](scripts/active_matter/backfill_checkpoints.py) previews
the files for `hf buckets sync`. Check the destination and run IDs first.
It uses the bucket and token from the environment or the project `.env`.

```bash
source scripts/env_setup.sh
root="/scratch/$USER/jepacollapse"
python -m dotenv run --no-override -- python scripts/active_matter/backfill_checkpoints.py "$root"
python -m dotenv run --no-override -- python scripts/active_matter/backfill_checkpoints.py "$root" \
  --apply --receipt "$root/checkpoint-backup-$(date +%s).tsv"
```

For a large archive, use the [CPU batch job](scripts/active_matter/backfill_checkpoints.slurm)
from the same checkout. Pass the same paths and options after the revision.

```bash
sbatch scripts/active_matter/backfill_checkpoints.slurm "$(git rev-parse HEAD)" "$root" \
  --apply --receipt "$root/checkpoint-backup-$(date +%s).tsv"
```

The command copies selected and per-step weights and their configurations.
It transfers files in batches of up to 96 MiB, sending larger files individually.
It skips existing objects and never deletes files. It downloads every target,
including skipped objects, and writes the receipt only if every SHA-256 hash
matches. A mismatch leaves the bucket unchanged at that key. Use a directory
with enough space for two copies of the files as `TMPDIR`.

For finished runs with one run ID per output directory, `--include-training`
also saves the last epoch and the model from restart state under
`<run_id>/last-epoch/` and `<run_id>/restart-weights/`. For older Active Matter
jobs, `--legacy-root "/scratch/$USER/checkpoints"` preserves job paths under
`legacy/`. Files ending in `.weights.pt` contain only `config` and `models`
from the original bundle. Neither option sends optimizer state.

</details>

<details>
<summary>Verify a bucket upload on CPU</summary>

These opt-in tests use `HF_BUCKET` and train both models on synthetic
windows and compare downloaded files byte for byte. They re-export embeddings
from each downloaded checkpoint, check every array and delete the test objects.
They require read, write and delete access.

```bash
JEPA_TEST_HF_UPLOAD=1 python -m unittest discover -s tests -p test_embeddings.py -k test_live_upload
```

</details>

## Run experiments

### Run one configuration

Each H-JEPA experiment has a complete YAML file for each run. Open the
file to see the dataset, encoder, prediction task, optimizer, evaluation
schedule and seed together.

| Experiment | Run files | What varies |
| --- | --- | --- |
| E001 | [Standard](configs/e001/standard) · [Rapid](configs/e001/rapid) | Model depth, temporal windows, strides and contexts. Rapid runs start training windows eight frames apart. |
| E002 | [Timing workload](configs/e001/standard/l1-w2s2c11_l2-w1s2c6.yaml) | The benchmark measures individual training operations on the E001 model. |
| E003 | [Four performance comparisons](configs/e003) | Data loading, frame batch size and encoder checkpointing |
| E004 and E005 | [Eight runs](configs/e004_e005) | Context length, depth and seed. Two seed-1 runs serve both experiments. |
| [E010](index/E010/E010.mdx#experiment-matrix) | [18 runs](configs/e010) | Compare L1 and L2 at five checkpoints for six configurations and seeds 3–5. |
| [E011](index/E011/E011.mdx#experiment-matrix) | [18 runs](configs/e011) | Isolate the effects of L2 gradients, the learned encoder, prediction and regularization on L1 across seeds 6–8. |

#### Run E004 or E005

For [E004](index/E004/E004.mdx#experiment-matrix) and
[E005](index/E005/E005.mdx#experiment-matrix), follow the link from
the experiment table to the file. The [11/6 run](configs/e004_e005/5-11-6-seed1.yaml) sets
`context: 11` in the first entry of `model.levels` and `context: 6` in
the second. Level 1 reads pairs of frames. Level 2 reads every other
Level 1 state. A single-level control contains only the first entry.
The `experiment` field labels the output. The trainer sets the random seed
from `train.seed` and builds the network from `model`.

Inspect the files locally without data, credentials, a GPU or Slurm.

```bash
bash scripts/active_matter/run_hjepa_e004_e005.sh --plan
```

After [setup](#setup), check the dataset and model. Omit `--check-config`
to train on the specified hardware.

```bash
python -m physics_hjepa.run configs/e004_e005/5-11-6-seed1.yaml --check-config
```

The [reader](physics_hjepa/run_config.py) parses one file into immutable
settings. The [runner](physics_hjepa/run.py) adds the run ID and output
paths and passes those settings to the [trainer](physics_hjepa/train_hjepa.py)
and [model](physics_hjepa/hjepa.py). Direct runs write to
`checkpoints/<group>/seed<seed>/<experiment>/` by default. Use `--root`
and `--group` to choose the location and run group. To try a different
seed or model, copy the file and edit the values in the copy. All
training settings come from that one file.

#### Reproduce earlier H-JEPA runs

Earlier runs use the original trainer and store `out_path` and
`results_path` in each file. For example, the [rapid two-level baseline](configs/e001/rapid/l1-w2s2c3_l2-w1s2c3.yaml)
and its [standard counterpart](configs/e001/standard/l1-w2s2c3_l2-w1s2c3.yaml)
both use three context states at each level. Choose the file for the
training schedule you want.

```bash
python -m physics_hjepa.train_hjepa configs/e001/rapid/l1-w2s2c3_l2-w1s2c3.yaml
```

Older commands and checkpoint directories use `screen` for the standard
E001 schedule. Those names remain available for reproducing past runs.

To repeat a comparison, copy both files and change `train.seed` in each.
Give each copy a unique `out_path` because the trainer replaces `model.pt` after
every epoch. The [selected checkpoint](#checkpoint-selection) lives separately
under `<out_path>/probes/<run_id>/`. Use the original training revision to
resume a historical run. The trainer checks the saved configuration before restoring it.

The 30-epoch [Active Matter preset](configs/train_activematter_hjepa.yaml)
trains the [default two-level model](#active-matter-model).

```bash
python -m physics_hjepa.train_hjepa configs/train_activematter_hjepa.yaml
```

### Submit jobs on NYU Burst

Submit from the repository root on Burst. The jobs request one A100, eight CPUs and
32 GB of host memory on `c12m85-a100-1` under `ds_ga_1008_002-2026fa`.
Set `SBATCH_ACCOUNT` if your allocation differs.

For [E004 and E005](index/E004/E004.mdx#run-the-shared-e004-and-e005-array),
the [array launcher](scripts/active_matter/run_hjepa_e004_e005.sh) parses
every selected file before requesting resources. A file's numeric prefix
is its array index. Tasks 0 and 1 serve both experiments. All eight tasks
can start independently, subject to GPU availability and account limits.

```bash
bash scripts/active_matter/run_hjepa_e004_e005.sh --test-only
bash scripts/active_matter/run_hjepa_e004_e005.sh --submit
```

Append task numbers to either command to select individual runs. If only
some tasks are ready, the launcher passes those indices to Slurm and
reports the skipped indices with exit status 3. **After a partial submission,
retry only the skipped indices.** Each submission creates a new array ID.

For E001, the [launcher](scripts/active_matter/run_hjepa.sh)
uses the checkout's `.venv` and clears `SLURM_EXPORT_ENV` and `SLURM_GET_USER_ENV`
inherited from Burst Jupyter terminals. Replace `--submit` with `--test-only`
to check scheduling without submitting.

#### Check training and evaluation

```bash
bash scripts/active_matter/run_hjepa.sh --submit smoke
```

The [smoke job](scripts/active_matter/hjepa_smoke.slurm) has a 20-minute limit. It runs
the [11/6 smoke test](configs/hjepa_smoke.yaml) at 224 × 224. It links the first and last HDF5 shards
from each split into a private directory, trains for one epoch with window
starts 32 frames apart, and checks for a checkpoint, frozen embeddings,
collapse diagnostics and a results file. It disables W&B. These subset scores
only verify execution. The source data and repository results stay untouched.
Look for `Finished l1-w2s2c11_l2-w1s2c6` in `/scratch/$USER/slurm-hjepa-smoke-<job_id>.out`.

#### Compare E001 configurations

Choose **one** submission below. Each experiment gets its own A100, time limit,
log and restart checkpoint in a [Slurm array](https://slurm.schedmd.com/job_array.html).
Slurm schedules all submitted experiments according to available resources
and account limits. The launcher sets no concurrency cap.

```bash
# Default rapid comparison of the four context combinations
bash scripts/active_matter/run_hjepa.sh --submit rapid

# All ten experiments at either training density
bash scripts/active_matter/run_hjepa.sh --submit rapid --all
bash scripts/active_matter/run_hjepa.sh --submit standard --all

# Selected experiments
bash scripts/active_matter/run_hjepa.sh --submit standard \
  l1-w2s2c3_l2-w1s2c3 l1-w2s2c11_l2-w1s2c6
```

#### Measure H-JEPA throughput

In [E003](index/E003/E003.mdx), the long-context run took 70.04 minutes
including validation on a 40 GB A100, down 72.3% from 253.09 minutes with
serial loading and checkpointing on. Peak GPU allocation rose from 2.63 to
16.46 GB. Mean validation MSE was 4.5% higher in this single-seed comparison.

The [E003 launcher](scripts/active_matter/run_hjepa_e003.sh) submits
independent jobs for serial loading, four workers, chunk size 32,
checkpointing off and restart replay. The [Slurm job](scripts/active_matter/hjepa_e003.slurm)
uses one [complete file for each variant](configs/e003). The
[`workers4-no-checkpoint` case](configs/e003/workers4-no-checkpoint.yaml) matches the
production loader and encoder settings. See the [reproduction instructions](index/E003/E003.mdx#reproduction-instructions)
for submission and comparison commands.
Use `--test-only` to check scheduling, or append case names to submit a subset.
Keep the checkout at the submitted revision for queued jobs and requeues.

### Burst schedules

Both E001 schedules use seed 0, two epochs, one warmup epoch, teacher forcing
and VICReg at every level. The final pass runs both probes and collapse
checks on the original windows, scoring validation only.
**Compare runs within a schedule.** The spacing of training window starts
changes the number of optimizer updates on the 175-trajectory training set.

| Schedule | Training starts | Updates | A100 time per run | Slurm limit |
| --- | --- | ---: | ---: | ---: |
| [Rapid](configs/e001/rapid) | Every 8 frames | 306 | 38–44 min with the old settings | 1 h 15 min |
| [Standard](configs/e001/standard) | Every frame | 2,188 | 70.04 min for E003 contexts 11/6 | 8 h |

<details>
<summary>Scope of the A100 timings</summary>

In [rapid job 77881](https://forge.coreweave.com/wandb/noga-nyu/JEPA-anti-collapse/runs/hjepa-rapid-l1-w2s2c11_l2-w1s2c6-77881),
the slowest run spent 37.5 minutes training and 6.7 minutes evaluating
before the production settings changed. We have no updated rapid timing.
The standard timing comes from [job 80591](index/E003/LQpiOzIC/workers4-no-checkpoint/summary.json)
with seed 0, four workers, chunk 8 and activation checkpointing off.
Those runs predate automatic step-zero probing. A separate train and
validation pass took a median of 6 minutes 32 seconds across the
[19 A100 baseline evaluations](index/E004/82998.tsv). Runs that already
check collapse at step zero reuse the same encoding pass.
Other context lengths and the 30-epoch preset may have different runtimes
and memory requirements. The limits above cover the two-epoch presets only.

</details>

### Find job outputs

For E001, the default job directory is `/scratch/$USER/jepacollapse/<mode>/<array_id>/`.
For smoke, use the job ID. Set `HJEPA_SCRATCH` to replace the scratch root
for job outputs independently of the dataset.

| Output | Location |
| --- | --- |
| Experiment weights and [evaluation files](#saved-files) | `<job_directory>/<experiment>/` |
| Array plan | `<job_directory>/experiments.txt` in zero-based task order |
| Array log | `/scratch/$USER/slurm-hjepa-<mode>-<array_id>_<task_index>.out` |
| [Run summary](#run-summary) | `<job_directory>/results.tsv` for smoke and rapid, repository [results.tsv](results.tsv) for standard runs |

### Recover an interrupted E001 run

Only the smoke job sets `--no-requeue`. Rapid and standard runs request
[`--requeue`](https://slurm.schedmd.com/sbatch.html#OPT_requeue). If Burst
requeues a task, that experiment restarts independently. Each task checks
`results.tsv` before training and skips `completed` and `collapsed` runs.

If a task times out or fails without being requeued, fix the cause and wait
for any other tasks in the array to finish. Resubmit with the original mode
and **original array ID**. For an older serial job, use the original job ID.
Choose the matching command below and replace `12345`. Only unfinished
indices request new GPUs.

```bash
bash scripts/active_matter/run_hjepa.sh --submit rapid --resume 12345
bash scripts/active_matter/run_hjepa.sh --submit standard --resume 12345
```

Keep the same scratch root, data and configuration. The launcher reads
`experiments.txt` from the original job directory and reuses its output paths
and W&B run IDs. Online W&B runs request resume. Offline logs stay separate.
Failed and stopped attempts remain in `results.tsv`.

Each run atomically replaces `restart.pt` every 50 optimizer updates and
at every epoch boundary, including just before final evaluation. It saves
model weights, AdamW, the learning-rate schedule, batch order, random
generator states and evaluation progress. A retry replays work since the
last save. Before the first save it starts that experiment from scratch.
If only final evaluation failed, it reruns the probes and collapse checks
without retraining. Older `model.pt` files lack optimizer state.

## Evaluation

Both Active Matter trainers use the same [harness](eval/harness.py).
By default, one pass at the end of training evaluates the frozen encoder.
**We check every level for collapse, rank eligible checkpoints by validation
error and reserve test scores for the final selection.**

### Frozen probes

1. **Encode every window.** The [exporter](eval/embeddings.py) freezes a copy
   of the model and uses only the observed frames, with no training noise.
   It evaluates every original window, even when training subsamples them.
   JEPA averages the encoder grid over space. H-JEPA flattens the final
   time × channel × height × width grid for both probes.
2. **Verify the archive.** The [scorer](eval/score.py) checks each split
   against the dataset for complete, unique window IDs and matching raw α
   and ζ labels. Each window must have a finite vector of the same width
   across splits, with at most 1,024 features.
3. **Fit on training data.** Standardize the embeddings and each target
   using training statistics. Fit ridge regression and k-nearest neighbors
   (kNN) regression over the respective settings below.
4. **Tune on validation data.** For each probe, compute mean squared error
   (MSE) separately for standardized α and ζ. Choose the setting with the
   lowest average of those two errors.
   The archive includes the test split, but training never scores it.

| Probe | Candidate settings | Validation error |
| --- | --- | --- |
| Linear (Ridge) | λ ∈ {0.001, 0.01, 0.1, 1, 10, 100} | `val/linear_mse` |
| kNN | k ∈ {5, 10, 20, 50} | `val/knn_mse` |

### Checkpoint selection

- **Reject collapse.** A checkpoint is ineligible if validation embeddings
  at **any level** have zero spread or vary along only one direction
  (effective covariance rank of one). The harness keeps the raw probe
  scores in the history even for rejected checkpoints.
- **Rank eligible checkpoints.** Minimize
  `selection/mean_mse = (val/linear_mse + val/knn_mse) / 2`.
  An exact tie keeps the earlier checkpoint. If all candidates fail, the
  run ends with status `collapsed` and no selected checkpoint.
- **Review before scaling.** The automatic checks catch clear collapse.
  Inspect [spread, spectrum and temporal variation](#collapse-diagnostics)
  at each level for partial collapse before repeating a result across seeds.

The harness saves the selected weights and `embeddings.npz` together in
`<out_path>/probes/<run_id>/`. Use that archive for final scoring. The
top-level `model.pt` contains the latest epoch, which can differ from the
selected checkpoint when probing throughout training.

### Evaluation schedule

**Untrained baseline** is the validation score of the frozen encoder before
the first optimizer update. The probes still fit on the training split.
Both JEPA and H-JEPA use the same windows, readout, standardization and
hyperparameter grids at initialization and after training. The initial pass
skips the test split. Only trained checkpoints enter selection and `results.tsv`.

Compare each checkpoint with its own model and seed. Report the change as
trained MSE minus untrained MSE for each probe. Negative values mean training
improved recovery. Plot the baseline on each figure and distinguish it from
the constant predictor that always returns the training mean. See the
[18-run comparison](index/E005/overview.pdf) and the
[per-seed probe histories](index/E005/probe_history.pdf).

The baseline charts show each run's change in validation MSE for the
[architecture screen](index/E001/untrained.pdf), [training optimizations](index/E003/untrained.pdf),
[context sweep](index/E004/untrained.pdf) and [three-seed depth comparison](index/E005/untrained.pdf).
The [timing study](index/E002/untrained.pdf) has only step-zero scores.
[Rebuild the five charts](index/E004/E004.mdx#reproduce-the-untrained-baselines)
from the archived A100 measurements.

Intervals count optimizer updates across epoch boundaries. One gradient
accumulation cycle counts as one update.

| Setting | Default | Other options |
| --- | --- | --- |
| `train.probe_every` | `null` scores initialization and the final update | A positive integer N also scores every N updates. The final update is scored once. |
| `train.probe_all_levels` | `false` scores the final H-JEPA level | `true` fits both probes independently at every level on each probe pass. |
| `train.collapse_every` | `probes` shares each probe pass, including initialization | A positive integer N checks at steps 0, N, 2N, … independently. `null` skips full diagnostics. |
| `results_path` | The preset or launcher sets the TSV path | Supply another path or use `null` to skip automatic evaluation and the TSV row while retaining training and compute logs. |

Every trained candidate checks the validation spectrum at every level, even with full
diagnostics disabled. Collapse-only checks use training windows for principal
component analysis (PCA) and validation windows for diagnostics. They skip
the test split. The reference JEPA trainer also computes its usual validation
loss each epoch separately.

For short runs, keep the defaults. For longer comparisons, set a common
`train.probe_every` and leave `train.collapse_every=probes`. To keep evaluation
near 10% of elapsed time, allow at least nine times the measured pass duration
in training between evaluations. Budget for both initial and final passes.

### Final test

After choosing the final checkpoint, score its archive **once**. Replace
the example path with the selected directory printed during training.

```bash
python -m eval.harness --test checkpoints/hjepa/probes/RUN_ID/embeddings.npz
```

This starts a separate W&B test run linked to the training run ID, logs the
[eight test fields](#probe-scores-and-selection) and prints the receipt saved
under `test/receipt`. For a local receipt only, use
`python -m eval.score --test path/to/embeddings.npz` instead.

### Manual export and validation

Set `THE_WELL_DATA_DIR` as above. For JEPA, use the saved `ConvEncoder*.pth`
and keep the training run's `config.yaml` beside it. H-JEPA stores its config
inside `model.pt`. Replace the JEPA path below with your checkpoint.

```bash
python -m physics_jepa.export_embeddings checkpoints/jepa/ConvEncoder_29.pth --output probes/jepa.npz --score
python -m physics_hjepa.export_embeddings checkpoints/hjepa/model.pt --output probes/hjepa.npz --score
```

Without `--output`, each exporter writes `embeddings.npz` beside its checkpoint.
Omit `--score` to export only. H-JEPA also reports the validation spectrum
for each level. To rerun both validation probes locally on saved files, use
`python -m eval.score probes/jepa.npz probes/hjepa.npz`.

## Metrics and artifacts

The [training logger](eval/tracking.py) and [evaluation harness](eval/harness.py)
use `train/step` to align W&B charts with local evaluation records. The run
summary stores the TSV row under `results` and the selected optimizer step
under `val/best_step`.

| Where to look | What it contains |
| --- | --- |
| [Training and compute](#training-and-compute) | Run configuration, optimizer steps, epoch costs and evaluation overhead |
| [Probe scores and selection](#probe-scores-and-selection) | Per-target errors, probe settings and checkpoint eligibility |
| [Collapse diagnostics](#collapse-diagnostics) | Up to 26 scalars per level per full check |
| [Saved files](#saved-files) | Selected weights, frozen embeddings, evaluation history and diagnostic arrays |
| [Run summary](#run-summary) | One 14-column TSV row per recorded attempt |

### Training and compute

- **Once per run**
  - Resolved YAML configuration, `git_commit`, `architecture` and `seed`
  - `parameter_count`, `precision`, `gpu_model` and `gpu_count`
  - `metrics_version` and `loss_reduction`
- **Every optimizer step**
  - `train/step` and `train/epoch` — training progress
  - `train/lr` — learning rate
  - `train/grad_norm` — gradient norm
  - `train/loss` — total loss
  - `train/repr_loss` — prediction MSE
  - `train/std_loss` and `train/cov_loss` — VICReg variance and covariance penalties
  - `train/sigreg_loss` — SIGReg Gaussian matching penalty
- **End of every epoch**
  - `compute/gpu_hours` — cumulative GPU allocation in hours
  - `compute/wall_minutes` — elapsed run time in minutes
  - `compute/peak_vram_gb` — peak memory on any one GPU in GB
  - `compute/gpu_utilization` — mean of the latest available GPU utilization samples, in percent. Omitted on CPU and when the driver cannot report it.
  - `compute/samples_per_second` — training windows per second across workers, excluding frozen evaluation
- **Every frozen evaluation**
  - `compute/eval_seconds` — duration of this pass
  - `compute/eval_fraction` — cumulative fraction of elapsed run time spent in frozen evaluation

Each optimizer update reports the learning rate used, the L2 norm of the
accumulated gradients and the sample-weighted mean of each loss across
contributing microbatches. Epochs start
at 1. H-JEPA sums the level losses and logs each level separately, including
`train/level_1_loss` and `train/level_2_repr_loss`. Only the active objective's
penalties appear. Run config records `metrics_version=2` and `loss_reduction`
to distinguish the summed H-JEPA objective from older runs.

### Probe scores and selection

The step-zero pass logs the eight fields below under `untrained/`, plus
`untrained/mean_mse` and the kNN errors at each k, such as `untrained/knn_mse_k5`.
Each later probe log repeats this reference for plotting in W&B and
`evaluations.jsonl`. Resuming a new run restores the scores. Older restarts
without them leave the baseline missing. The initial weights live in
`checkpoints/0/` alongside the other local snapshots.

Each trained probe pass logs eight validation fields. The [final test](#final-test)
uses the same fields under `test/` and records the training run ID and
embedding file fingerprint in the test run configuration.

| Measurement | Linear (Ridge) | kNN |
| --- | --- | --- |
| MSE for α | `val/linear_mse_alpha` | `val/knn_mse_alpha` |
| MSE for ζ | `val/linear_mse_zeta` | `val/knn_mse_zeta` |
| Mean MSE across α and ζ | `val/linear_mse` | `val/knn_mse` |
| Selected penalty or neighbor count | `val/linear_lambda` | `val/knn_k` |

With `train.probe_all_levels: true`, H-JEPA also logs the same fields for
each readout under `untrained/level_N_` and `val/level_N_`. For example,
`val/level_1_linear_mse_alpha` measures linear recovery of α at L1.
`val/level_2_knn_mse_k10_zeta` holds k fixed at 10 for ζ at L2.
`constant_mse` gives the error of predicting the training mean, with
`_alpha` and `_zeta` for the individual targets. Each level uses the same
windows and fits its own scalers and probes. The final level still supplies
the eight scores above and the exported embeddings.

Each trained probe event also records `selection/level_1_collapsed` (and the
corresponding flag for every higher level) and `selection/eligible`.
Only eligible checkpoints receive a `selection/mean_mse`. All eight raw
probe fields remain available for rejected checkpoints in the history.

### Collapse diagnostics

At every full check, [eval/collapse.py](eval/collapse.py) computes up to 26
scalars per level on the same validation windows across runs and checkpoints.
The keys below apply to JEPA and the first H-JEPA level.
For higher levels, replace `level_1` with `level_2`, `level_3`, and so on.
Use population variances and omit undefined values.

#### Window embedding scalars

Use one vector per validation window. For H-JEPA, flatten each level's
learned grid in time, channel, height and width order. For reference JEPA,
use the spatial mean of the encoder grid.

- **Sample size**
  - `collapse/level_1_num_windows` — number of validation vectors (N).
  - `collapse/level_1_embedding_dim` — number of features per vector (D).
- **Spread and direction**
  - `collapse/level_1_embedding_norm_mean` — mean L2 norm of the original vectors.
  - `collapse/level_1_embedding_norm_std` — standard deviation of those norms.
  - `collapse/level_1_rms_std` — square root of the mean of the D feature variances.
  - `collapse/level_1_zero_spread` — 1 if all vectors are identical, 0 otherwise.
  - `collapse/level_1_mean_pairwise_cosine` — mean cosine similarity over distinct pairs of nonzero, uncentered vectors.
- **Dimensional collapse**
  - `collapse/level_1_singular_rank` — exponential of the entropy of normalized singular values of the centered, unscaled embeddings.
  - `collapse/level_1_covariance_rank` — exponential of the entropy of normalized squared singular values.
  - `collapse/level_1_relative_covariance_rank` — `covariance_rank / min(N - 1, D)`.
  - `collapse/level_1_pc1_fraction` — fraction of variance explained by the first principal component.
  - `collapse/level_1_pc3_cumulative` — fraction of variance explained by the first three principal components combined.
  - `collapse/level_1_components_90` — fewest principal components explaining at least 90% of variance.
- **Feature redundancy**
  - `collapse/level_1_dead_dim_fraction` — fraction of the D features with zero variance across windows.
  - `collapse/level_1_mean_abs_offdiag_corr` — mean absolute Pearson correlation between distinct, nonconstant features.

When `zero_spread = 1`, record both effective ranks and `rms_std` as zero
and omit the PCA fractions and component count.

#### Grid scalars

Use the original grids at each level before flattening. For temporal metrics,
count each trajectory timestamp once and pair states one level stride apart
within the same trajectory. With the default dense readout, Level 2 grids
are two input frames apart and Level 2 deltas compare grids four frames apart.

- **Temporal variation**
  - `collapse/level_1_within_trajectory_variance` — mean squared difference between each state and its trajectory mean.
  - `collapse/level_1_between_trajectory_variance` — mean squared difference between trajectory means and the global mean, weighted by state count.
  - `collapse/level_1_temporal_variance_ratio` — `within_trajectory_variance / (within_trajectory_variance + between_trajectory_variance)`.
  - `collapse/level_1_temporal_delta_rms` — root mean square of elementwise changes over one level stride.
  - `collapse/level_1_temporal_effective_rank` — covariance rank of the matrix with one flattened state difference per such pair.
- **Spatial variation**
  - `collapse/level_1_spatial_variance` — variance across grid positions, averaged over windows, times and channels.
  - `collapse/level_1_sample_variance_per_position` — variance across windows at each fixed time, channel and position, averaged over all three axes.
  - `collapse/level_1_channel_effective_rank` — covariance rank of channel vectors after subtracting the across-window mean at each time and position.
- **Prediction against persistence**
  - `collapse/level_1_prediction_mse` — mean squared error between predicted and target states.
  - `collapse/level_1_persistence_mse` — mean squared error from copying the last observed state for the same targets.
  - `collapse/level_1_prediction_skill` — `1 - prediction_mse / persistence_mse`. Positive values beat persistence.

Omit ratios with zero denominators, averages without valid pairs and
predictor-dependent metrics when only the encoder is available.

### Saved files

The harness writes evaluation outputs to `<out_path>/probes/<run_id>/`,
including when `train.wandb=false`.

| File | Contents |
| --- | --- |
| `evaluations.jsonl` | One record per evaluation with optimizer step, timing and the scalars measured in that pass |
| `collapse_<step>.npz` | Arrays from one full collapse check, also logged as one W&B artifact when enabled |
| `checkpoints/<step>/` | [Weights and configuration](#store-checkpoints-and-embeddings) for each evaluation, saved locally and mirrored to Hugging Face when enabled |
| `model.pt` (H-JEPA) or `ConvEncoder.pth`, `ConvPredictor.pth` and `config.yaml` (JEPA) | Selected weights and configuration |
| [`embeddings.npz`](#store-checkpoints-and-embeddings) | Selected checkpoint's `num_frames` and, for each of `train`, `val` and `test`, embeddings `X_<split>`, raw labels `y_<split>` and window IDs `ids_<split>` |

#### Diagnostic arrays

Each `collapse_<step>.npz` includes `train/step`, window IDs (`ids_val`) and
labels (`y_val`) for alignment. The arrays below are grouped under `level_1/`,
`level_2/` and so on.

- **Embedding distribution**
  - `embedding_norm` — one L2 norm per window.
  - `pairwise_cosine` — one cosine per distinct pair of nonzero vectors.
  - `std_per_dimension` — D feature standard deviations.
  - `covariance_matrix` — D × D feature covariance matrix.
  - `correlation_matrix` — D × D Pearson correlation matrix with constant features masked.
- **Spectrum and PCA**
  - `singular_values` — singular values in descending order.
  - `explained_variance_ratio` — each squared singular value divided by the sum of all squared singular values.
  - `center` — training mean used to center vectors for projection.
  - `axes` — first three principal axes fitted on training embeddings.
  - `scores` — validation coordinates along those axes, indexed by window ID and paired with α and ζ.
- **Time and space**
  - `latent_states` — unpooled grids indexed by trajectory ID and timestamp for the fixed subset.
  - `temporal_similarity_by_lag` — mean within-trajectory cosine similarity at each lag in original frames.
  - `sample_variance_map` — variance across windows averaged over times and channels, retaining height and width.

Temporal measurements use each distinct trajectory and timestamp once.
Timestamps mark the last input frame of each state. `temporal_similarity_by_lag`
has columns for lag in frames and mean cosine. The archive keeps up to 64
evenly spaced states per level in sorted trajectory and timestamp order,
with `trajectory_ids` and `timestamps` identifying the saved grids. All
validation states contribute to the statistics.

### Run summary

The harness appends these 14 columns to [results.tsv](results.tsv) in order.
Both probe scores come from the selected checkpoint. Its
`covariance_rank` and `rms_std` come from the full validation embeddings
used for scoring (the flattened final grid for H-JEPA). If every probed checkpoint
fails the collapse check, record `collapsed`, leave the four checkpoint
fields blank and keep the evaluation history for analysis.

1. `run_id` — W&B run ID when available, otherwise the launcher's ID or a locally generated ID
2. `author` — quota owner supplied with `+author=...`, defaulting to the Slurm user or local login
3. `model` — model architecture
4. `regularizer` — anti-collapse criterion
5. `seed` — random seed
6. `status` — completed, collapsed, failed or stopped
7. `linear_mse` — mean validation MSE for the linear probe
8. `knn_mse` — mean validation MSE for the kNN probe
9. `covariance_rank` — effective rank of the validation embeddings
10. `rms_std` — spread of the validation embeddings
11. `steps` — total optimizer updates
12. `wall_minutes` — elapsed run time in minutes
13. `gpu_hours` — sum of GPU count × allocated hours across attempts
14. `peak_vram_gb` — peak memory on any one GPU in GB

The final compute totals include the last evaluation. When W&B resumes the
same run ID, the logger carries forward its recorded wall time, GPU hours and
peak VRAM. A new run ID starts fresh. Failed and stopped attempts stay in
the file with unavailable scores left blank.

## Active Matter model

The [H-JEPA preset](configs/train_activematter_hjepa.yaml) trains both
encoders by predicting latent states without using α or ζ. Each training
clip contains 32 frames. The frozen probes see only the first 16.

### Encoder and readout

For 16 observed frames at 224 × 224, grid shapes follow time × channels ×
height × width.

| Stage | Output | Operation |
| --- | --- | --- |
| Frame CNN | `16 × 128 × 14 × 14` | Encode each frame independently. |
| Level 1 | `8 × 64 × 7 × 7` → `8 × 8 × 4 × 4` | Combine consecutive frame pairs with a 3D convolution, then apply GELU and a second convolution. |
| Level 2 prediction | `4 × 8 × 4 × 4` | Encode states 0, 2, 4 and 6 with window 1 and stride 2. Each step spans four input frames. |
| Level 2 dense readout | `8 × 8 × 4 × 4` | Apply the same frozen MLP to all eight Level 1 states in order. Flatten to 1,024 features without pooling. |

Level 2 follows the [H-JEPA upper-level timing](https://arxiv.org/html/2610.06805v2#S2.SS1).
At each position the MLP normalizes eight channels, projects to 384 hidden
units, applies GELU and projects back to eight channels. The 1 × 1 convolutions
share weights across positions. The preset enables `dense_readout: true`.

Use an even number of observed frames so every pair is complete. The trainer
checks the exported width against the scorer's limit before training with
evaluation enabled. Train a new checkpoint for this preset. Earlier checkpoints
export with their saved configurations.

During [frozen evaluation](physics_hjepa/export_embeddings.py), H-JEPA reuses
frame CNN features within each trajectory. Temporal compression runs separately
on each original window. No features persist across checkpoints.

### Prediction modes

Both modes use observed latent states and a convolutional predictor. A separate
seeded shuffle keeps the training window order fixed across H-JEPA variants.

- **Teacher forcing** (`model.prediction_mode=teacher_forced`, default) follows
  the reference's [per-level crops](https://github.com/kevinghst/H-JEPA/blob/3cae9e340b2a9c8e00f2302ed1af8f9e9ab7f7c7/h_jepa/models/hjepa.py#L137-L172)
  and [one-step targets](https://github.com/kevinghst/H-JEPA/blob/3cae9e340b2a9c8e00f2302ed1af8f9e9ab7f7c7/h_jepa/hjepa_utils.py#L62-L80).
  Each level independently draws a contiguous crop of `context + 1` states
  with one start for the whole batch. For context 3, the predictor receives
  prefixes of length 1, 2 and 3 and predicts each successor. The frame CNN
  encodes only the union of frames needed across levels.
- **Sliding** (`model.prediction_mode=sliding`) is a local ablation. Every
  complete context predicts its immediate successor. With the default
  32-frame clip and context 3, this yields 13 predictions at Level 1 and
  5 at Level 2.

For repeatable prediction diagnostics, teacher forcing uses the initial prefix
of each evaluation window. Sliding uses all complete contexts. Compare prediction
skill within a mode because the modes score different targets.

### Regularizers

JEPA and H-JEPA share [VICReg](regularizers/vicreg.py). Each H-JEPA level
compares predicted and target grids shaped
`(batch, channels, time, height, width)`. Training sums the level losses.
For a pair of feature matrices, `feature_loss(x, y)` skips shuffling and chunking.

[SIGReg](regularizers/sigreg.py) follows the [reference Gaussian matching implementation](https://github.com/helenqu/physical-representation-learning/blob/bb77f7b5b506ba793ca7e746e1d0e3c12f70c0db/physics_jepa/model.py#L153-L211).
`SIGReg` computes a Gaussian penalty for two `(batch, features)` matrices.
`SIGRegLoss` combines it with prediction MSE on five-dimensional grids.
Reusing a `SIGReg` instance advances its projection seed. The grid loss
resets the seed on each call to match the reference.

## Baselines

### Reference JEPA and VideoMAE

The [Active Matter JEPA preset](configs/train_activematter_small.yaml) uses
the same frozen evaluation as H-JEPA. The fine-tuning scripts train models
for supervised physical parameter estimation.

| Dataset | JEPA pretraining | JEPA fine-tuning | [VideoMAE](https://github.com/MCG-NJU/VideoMAE) fine-tuning |
| --- | --- | --- | --- |
| Active Matter | [Train](scripts/active_matter/run_train_jepa.sh) | [Fine-tune](scripts/active_matter/run_finetune_jepa.sh) | [Fine-tune](scripts/active_matter/run_finetune_videomae.sh) |
| Shear flow | [Train](scripts/shear_flow/run_train_jepa.sh) | [Fine-tune](scripts/shear_flow/run_finetune_jepa.sh) | [Fine-tune](scripts/shear_flow/run_finetune_videomae.sh) |
| Rayleigh–Bénard | [Train](scripts/rayleigh_benard/run_train_jepa.sh) | [Fine-tune](scripts/rayleigh_benard/run_finetune_jepa.sh) | [Fine-tune](scripts/rayleigh_benard/run_finetune_videomae.sh) |

The pretraining scripts launch eight processes. Set hyperparameters in the
`train` and `ft` blocks of the corresponding [configs](configs). The fields
`out_path` and `cache_path` control checkpoint and dataset cache locations.
Pass the pretrained checkpoint as the first argument to either fine-tuning script.

```bash
bash scripts/active_matter/run_train_jepa.sh train.num_epochs=10 train.lr=5e-4
bash scripts/active_matter/run_finetune_jepa.sh /path/to/ConvEncoder.pth
bash scripts/active_matter/run_finetune_videomae.sh /path/to/videomae.pth
```

### DISCO

[DISCO](https://arxiv.org/abs/2401.09246) estimates parameters from precomputed
latent representations. Pass the directory of inference outputs. Its name must
match a [dataset key](physics_jepa/baselines/disco.py) such as
`disco_inference_active_matter`, `disco_inference_shear_flow` or
`disco_inference_rayleigh_benard`.

```bash
bash scripts/run_finetune_disco.sh /path/to/disco_inference_shear_flow
```

### Multiple Physics Pretraining

To fine-tune [MPP](https://github.com/PolymathicAI/multiple_physics_pretraining),
pass the dataset directory name under `THE_WELL_DATA_DIR` and the pretrained
checkpoint path. Set `CHECKPOINT_DIR` to change the default output directory
from `./checkpoints`.

```bash
bash scripts/run_mpp_param_estimation.sh shear_flow /path/to/MPP_AViT_Ti
```
