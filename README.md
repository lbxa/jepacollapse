# JEPA collapse

This project studies representation collapse in hierarchical JEPA using the reference model from [Representation Learning for Spatiotemporal Physical Systems](https://arxiv.org/abs/2603.13227).

## Flow

Experimentation follows a closed feedback loop shown below

```mermaid
flowchart TD
    A[Research hypothesis] --> B[Generate experiment configurations]
    B --> C[Parallel GPU experiments]
    C --> D[Automated evaluation]
    D --> E[W&B results]
    E --> F{Promising result?}
    F -->|No| G[Record finding]
    F -->|Yes| H[Repeat across seeds]
    H --> I{Reproducible?}
    I -->|Yes| J[Scale up training]
    I -->|No| G
    G --> A
    J --> A
```

## Installation

**Requirements** Python 3.12+ and PyTorch 2.0+. Full training presets use CUDA.

Install the project from the repository root.

```bash
uv add -r requirements.txt
uv sync
source .venv/bin/activate
```

### Environment setup

The launchers source [scripts/env_setup.sh](scripts/env_setup.sh). On Burst,
`THE_WELL_DATA_DIR` defaults to `/scratch/$USER`. For `lc6424` this resolves to
`/scratch/lc6424`, with shards in `/scratch/lc6424/active_matter/data/{train,valid,test}`.
To use another location, export `THE_WELL_DATA_DIR` as the parent directory of
`active_matter` before invoking a launcher or sourcing the script.

For interactive training, export and scoring, run this once per Bash session
from the checkout. The configuration check reads the training index without
starting training or logging a W&B run.

```bash
source scripts/env_setup.sh
python -m physics_hjepa.train_hjepa configs/train_hjepa_rapid.yaml --check-config
```

## Training

### Hierarchical JEPA

JEPA and H-JEPA share [VICReg](regularizers/vicreg.py). Each H-JEPA level
owns a `VICReg` module that compares predicted and target grids shaped
`(batch, channels, time, height, width)`. Training sums the level losses.
For a pair of feature matrices, call the module's `feature_loss(x, y)` method
to skip shuffling and chunking.

The [Active Matter preset](configs/train_activematter_hjepa.yaml) learns
spatial and temporal compression inside the encoder. For 16 observed frames
at 224 × 224, the shapes below use time, channels, height and width in order.

- The frame CNN produces `16 × 128 × 14 × 14`.
- Level 1 combines consecutive pairs of frames with a 3D convolution,
  producing `8 × 64 × 7 × 7`. GELU and a second convolution compress space and
  channels to `8 × 8 × 4 × 4`.
- Level 2 follows the [H-JEPA upper-level timing](https://arxiv.org/html/2610.06805v2#S2.SS1)
  with `window: 1` and `stride: 2`. It encodes states 0, 2, 4 and 6 for
  prediction. One Level 2 step spans four input frames.
- At each spatial position, the Level 2 MLP normalizes the eight channels,
  projects them to 384 hidden units, applies GELU and projects back to eight
  channels. Each 1 × 1 convolution shares its weights across grid positions.
- For scoring, `dense_readout: true` applies the same frozen MLP to all eight
  observed Level 1 states in time order. Flattening `8 × 8 × 4 × 4` gives
  [both probes](eval/score.py) 1,024 features with no mean pooling.

The prediction losses train both encoders without α or ζ. The frame pairs
and spatial MLP adapt the hierarchy to Active Matter. Use an even number of
observed frames so every pair is complete. The trainer checks the exported
width against the scorer's limit before training. Train a new checkpoint
for this preset. Earlier checkpoints export with their saved configuration.

Both prediction modes use observed latent states as inputs. They differ in
which one-step transitions contribute to training.

- `model.prediction_mode=teacher_forced` follows the reference's
  [per-level crops](https://github.com/kevinghst/H-JEPA/blob/3cae9e340b2a9c8e00f2302ed1af8f9e9ab7f7c7/h_jepa/models/hjepa.py#L137-L172)
  and [one-step targets](https://github.com/kevinghst/H-JEPA/blob/3cae9e340b2a9c8e00f2302ed1af8f9e9ab7f7c7/h_jepa/hjepa_utils.py#L62-L80).
  Each level independently draws one contiguous crop of `context + 1` states,
  using the same start for the whole batch. With context 3, the predictor
  receives prefixes of length 1, 2 and 3 and predicts their successors.
  The frame CNN encodes only the union of frames needed by all levels.
- `model.prediction_mode=sliding` is a local ablation. Every complete context
  predicts its immediate successor. With the default 32-frame training clip,
  this gives 13 predictions at Level 1 and 5 at Level 2.

The Active Matter adaptation keeps its convolutional predictor, VICReg and
32-frame input. A separate seeded shuffle keeps the training window order
fixed across H-JEPA variants. Frozen probes use only the observed context. For
repeatable prediction diagnostics, teacher forcing uses the initial prefix
of each evaluation window. Sliding uses all complete contexts. Compare
prediction skill within a mode because the two modes score different targets.

[SIGReg](regularizers/sigreg.py) follows the [upstream Gaussian matching implementation](https://github.com/helenqu/physical-representation-learning/blob/bb77f7b5b506ba793ca7e746e1d0e3c12f70c0db/physics_jepa/model.py#L153-L211).
`SIGReg` computes the Gaussian penalty for two `(batch, features)` matrices.
`SIGRegLoss` combines that penalty with prediction MSE on five-dimensional grids.
Reusing a `SIGReg` instance advances its projection seed. The grid loss resets
the seed on each call to match the reference.

Run from the repository root with Active Matter shards in
`$THE_WELL_DATA_DIR/active_matter/data/{train,valid,test}`.

```bash
python -m physics_hjepa.train_hjepa configs/train_activematter_hjepa.yaml
```

Training replaces `model.pt` after each epoch. Set `out_path=...` to keep runs separate.
See [Experiment tracking](#experiment-tracking) for the metrics and reporting schedule.
Run the CPU tests with `python -m unittest discover -s tests`.

### H-JEPA screening on NYU Burst

Submit from the repository root on Burst. The jobs request one A100, eight CPUs and
32 GB of host memory on `c12m85-a100-1` under `ds_ga_1008_002-2026fa`.
Set `SBATCH_ACCOUNT` if your allocation differs. The [launcher](scripts/active_matter/run_hjepa.sh)
uses the checkout's `.venv` and loads the dataset path automatically. It clears
the two Slurm environment settings inherited from a Burst Jupyter terminal
that caused the first submission to be held.

#### Check training and evaluation

```bash
bash scripts/active_matter/run_hjepa.sh --submit smoke
```

The [20-minute smoke job](scripts/active_matter/hjepa_smoke.slurm) runs
`l1-w2s2c11_l2-w1s2c6` at 224 × 224 with both long contexts. It links the first and last HDF5 shards
from each split into a private directory, trains for one epoch with window
starts 32 frames apart, and checks for a checkpoint, frozen embeddings,
collapse diagnostics and a results file. It disables W&B. These subset scores
only verify execution. The source data and repository results stay untouched.
Look for `Finished l1-w2s2c11_l2-w1s2c6` in `/scratch/$USER/slurm-hjepa-smoke-<job_id>.out`.

#### Screen the hypotheses

Use your existing W&B login or export `WANDB_API_KEY`. The default destination
is `noga-nyu/JEPA-anti-collapse`. Use `WANDB_MODE=offline` for a disconnected job.
Choose **one** submission below. Each experiment gets its own A100, time limit,
log and restart checkpoint in a [Slurm array](https://slurm.schedmd.com/job_array.html).
Up to five experiments can run concurrently, so ten can finish in two waves
if resources are available. Set `HJEPA_MAX_PARALLEL` to change this limit.
Replace `--submit` with `--test-only` to check scheduling without submitting.

```bash
# Default rapid comparison of the four context combinations
bash scripts/active_matter/run_hjepa.sh --submit rapid

# All ten experiments at either training density
bash scripts/active_matter/run_hjepa.sh --submit rapid --all
bash scripts/active_matter/run_hjepa.sh --submit screen --all

# Selected experiments, at most two at once
HJEPA_MAX_PARALLEL=2 bash scripts/active_matter/run_hjepa.sh --submit screen \
  l1-w2s2c3_l2-w1s2c3 l1-w2s2c11_l2-w1s2c6
```

Both schedules use seed 0, two epochs, one warmup epoch, teacher forcing,
VICReg at every level and one shared final probe and collapse pass.
[Rapid](configs/train_hjepa_rapid.yaml) spaces **training window starts** eight
frames apart. [Screen](configs/train_hjepa_screen.yaml) uses every start.
On the 175-trajectory training set these give 306 and 2,188 optimizer updates
respectively. Both evaluate every original window and score validation only.
Compare runs within a schedule.

| Schedule | A100 time per experiment | Slurm limit per experiment |
| --- | ---: | ---: |
| Rapid | 38–44 min measured | 1 h 15 min |
| Standard screen | About 4 h 35 min at the slowest measured training pace | 8 h |

In [rapid job 77881](https://forge.coreweave.com/wandb/noga-nyu/JEPA-anti-collapse/runs/hjepa-rapid-l1-w2s2c11_l2-w1s2c6-77881),
the slowest run spent 37.5 minutes training and 6.7 minutes evaluating.
The standard estimate scales training by 2,188 / 306 and adds one evaluation.
For the time limit, we budget eight times the training cost, one evaluation,
and a 50% slowdown for both, leaving about 20 minutes for startup, checkpoints
and W&B sync. The standard schedule and concurrent I/O are still unmeasured.
These limits cover the two-epoch presets only.

Each [experiment name](configs/screen) records window (`w`), stride (`s`) and
context (`c`) for each level. For example, `l1-w2s2c3_l2-w1s2c6` uses 2/2/3
at Level 1 and 1/2/6 at Level 2. Use the same name for the trainer's
`screen=` override. History is the longest predictor input span in raw frames,
including any gaps.

| Run | Question | L1 | L2 | L1 history | L2 history |
|---|---|---|---|---:|---:|
| `l1-w2s2c3_l2-w1s2c3` | Two-level baseline | 2/2/3 | 1/2/3 | 6 | 10 |
| `l1-w2s2c3_l2-w1s2c6` | Long upper context | 2/2/3 | 1/2/6 | 6 | 22 |
| `l1-w2s2c11_l2-w1s2c3` | Long lower context | 2/2/11 | 1/2/3 | 22 | 10 |
| `l1-w2s2c11_l2-w1s2c6` | Both contexts long | 2/2/11 | 1/2/6 | 22 | 22 |
| `l1-w2s2c3` | Single level | 2/2/3 | — | 6 | — |
| `l1-w2s2c11` | Single level, long context | 2/2/11 | — | 22 | — |
| `l1-w2s2c3_l2-w1s2c2` | Minimal upper context | 2/2/3 | 1/2/2 | 6 | 6 |
| `l1-w2s2c3_l2-w1s2c5` | Intermediate upper context | 2/2/3 | 1/2/5 | 6 | 18 |
| `l1-w2s2c3_l2-w1s4c3` | Longer prediction horizon | 2/2/3 | 1/4/3 | 6 | 18 |
| `l1-w6s2c3_l2-w1s4c3` | Wider lower window | 6/2/3 | 1/4/3 | 10 | 22 |

Check every level for collapse before comparing the two equally weighted
probe errors. The first four runs vary the upper and lower contexts independently.
Compare each single-level run with its two-level counterpart at upper context 3
to test depth. At lower context 3, upper contexts 2, 3, 5 and 6 span increasing
histories. Increasing upper stride from 2 to 4 doubles the forecast step.
The wider lower window adds four frames of overlap and exports 768 features
instead of 1,024, so treat that comparison as exploratory.

Each task writes to `/scratch/$USER/jepacollapse/<mode>/<array_id>/<experiment>/`.
Logs go to `/scratch/$USER/slurm-hjepa-<mode>-<array_id>_<task_index>.out`.
The zero-based task index selects a line in the array's `experiments.txt`.
Set `HJEPA_SCRATCH` to relocate job outputs independently of the dataset. Smoke and rapid jobs keep
`results.tsv` in their job directory. Standard screens append to the repository
[results.tsv](results.tsv). The Slurm log, W&B run ID and checkpoint paths
identify each experiment.

#### Recover an interrupted screen

Only the smoke job sets `--no-requeue`. Rapid and standard screens request
[`--requeue`](https://slurm.schedmd.com/sbatch.html#OPT_requeue). If Burst
requeues a task, that experiment restarts independently. Each task checks
`results.tsv` before training and skips `completed` and `collapsed` runs.

If a task times out or fails without being requeued, fix the cause and wait
for any other tasks in the array to finish. Resubmit with the original mode
and **original array ID**. For an older serial job, use the original job ID.
Replace `12345` below. Only unfinished indices request new GPUs.

```bash
bash scripts/active_matter/run_hjepa.sh --submit rapid --resume 12345
bash scripts/active_matter/run_hjepa.sh --submit screen --resume 12345
```

Keep the same scratch root, data and configuration. The launcher reads
`experiments.txt` from the original job directory and reuses its output paths
and W&B run IDs. Online W&B runs request resume. Offline logs stay separate.
Failed and stopped attempts remain in `results.tsv`.

Each screen atomically replaces `restart.pt` every 50 optimizer updates and
at every epoch boundary, including just before final evaluation. It saves
model weights, AdamW, the learning-rate schedule, batch order, random
generator states and evaluation progress. A retry replays work since the
last save. Before the first save it starts that experiment from scratch.
If only final evaluation failed, it reruns the probes and collapse checks
without retraining. Older `model.pt` files lack optimizer state.

### 1. JEPA pretraining

Pretrain a convolutional JEPA encoder on a physics dataset using the scripts in `scripts/<dataset>/`:

- **Shear flow** — `scripts/shear_flow/run_train_jepa.sh`
- **Rayleigh-Bénard** — `scripts/rayleigh_benard/run_train_jepa.sh`
- **Active matter** — `scripts/active_matter/run_train_jepa.sh`

Config fields `out_path` and `cache_path` control where checkpoints and dataset caches are written. Key training hyperparameters (learning rate, number of epochs, noise level, etc.) are set in the `train:` block of the corresponding config. Config fields can be overridden from the command line by passing `key=value` arguments to the script, e.g.:

```bash
scripts/shear_flow/run_train_jepa.sh train.num_epochs=10 train.lr=5e-4
```

### Frozen encoder probes for Active Matter

Both Active Matter trainers use the [evaluation harness](eval/harness.py).
By default a single final pass exports frozen embeddings, runs the linear
and kNN validation probes and measures collapse at every level.
Each run appends one row to [results.tsv](results.tsv).

The harness checks the validation embeddings at every level before
selecting a checkpoint. Zero spread or variation confined to one direction
(effective covariance rank of one) at any level disqualifies the checkpoint,
even with zero MSE on both probes. These checks cover clear cases of collapse.
Review the spread, spectrum and temporal diagnostics for partial collapse
before promoting a variant to longer runs.

Among eligible checkpoints, the harness minimizes
`(val/linear_mse + val/knn_mse) / 2`. Both probes have equal weight. An
exact tie keeps the earlier checkpoint. The selected weights and
`embeddings.npz` live together in `<out_path>/probes/<run_id>/`.
Both probe scores and the two collapse statistics in the TSV row come from
that checkpoint. Use
`results_path=/path/to/results.tsv` to select a different summary file or
`results_path=null` to skip automatic evaluation. The test split is included
in the archive for the supplied scorer. Training only requests validation scores.

#### Manual export

Set `THE_WELL_DATA_DIR` as above. For JEPA, use the saved `ConvEncoder*.pth`
and keep the training run's `config.yaml` beside it. H-JEPA stores its config
inside `model.pt`. Replace the JEPA path below with your checkpoint.

```bash
python -m physics_jepa.export_embeddings checkpoints/jepa/ConvEncoder_29.pth --output probes/jepa.npz --score
python -m physics_hjepa.export_embeddings checkpoints/hjepa/model.pt --output probes/hjepa.npz --score
```

Both commands freeze the encoder and use only the observed frames of every
window in the original splits. JEPA averages the encoder grid over space.
H-JEPA exports the flattened final grid and reports validation collapse
on each level's own flattened grid. Each file contains the embeddings, sample IDs, raw α and ζ
labels, and frame count expected by [eval/score.py](eval/score.py).

Without `--output`, each exporter writes `embeddings.npz` beside its checkpoint.
Omit `--score` to export only. To rerun both validation probes on saved files,
run `python -m eval.score probes/jepa.npz probes/hjepa.npz`. These manual
commands print results locally. Use the [final evaluation command](#wb-validation-and-test-scores)
to log the selected checkpoint's test scores and submission receipt.

### 2. VideoMAE finetuning (baseline)

Fine-tune a pretrained [VideoMAE](https://github.com/MCG-NJU/VideoMAE) backbone for physical parameter estimation. Set the `CHECKPOINT_PATH` environment variable to the pretrained VideoMAE checkpoint and run the appropriate script:

- **Shear flow** — `scripts/shear_flow/run_finetune_videomae.sh`
- **Rayleigh-Bénard** — `scripts/rayleigh_benard/run_finetune_videomae.sh`
- **Active matter** — `scripts/active_matter/run_finetune_videomae.sh`

### 3. JEPA finetuning (parameter estimation)

Fine-tune a pretrained JEPA encoder for physical parameter estimation. Set `CHECKPOINT_PATH` to a saved encoder checkpoint and run the appropriate script:

- **Shear flow** — `scripts/shear_flow/run_finetune_jepa.sh`
- **Rayleigh-Bénard** — `scripts/rayleigh_benard/run_finetune_jepa.sh`
- **Active matter** — `scripts/active_matter/run_finetune_jepa.sh`

The same configs used for pretraining are reused here; the `ft:` block controls finetuning hyperparameters. A multi-GPU variant is available at `scripts/shear_flow/run_finetune_jepa_ddp.sh`.

## Baselines

### 4. DISCO finetuning

[DISCO](https://arxiv.org/abs/2401.09246) is a latent-space parameter estimation baseline. It operates on precomputed DISCO latent representations rather than raw data. Pass the path to a directory of DISCO inference outputs as the first argument:

```bash
scripts/run_finetune_disco.sh /path/to/disco_inference_shear_flow
```

The data directory name must match one of the dataset keys in `physics_jepa/baselines/disco.py` (e.g. `disco_inference_shear_flow`, `disco_inference_rayleigh_benard`, `disco_inference_active_matter`).

### 5. MPP finetuning

Fine-tune a pretrained [MPP](https://github.com/PolymathicAI/multiple_physics_pretraining) (Multiple Physics Pretraining) model for physical parameter estimation. Pass the dataset name and path to a pretrained MPP checkpoint:

```bash
scripts/run_mpp_param_estimation.sh shear_flow /path/to/MPP_AViT_Ti
```

`--dataset_name` should match the corresponding dataset directory name in `THE_WELL_DATA_DIR`. The checkpoint save directory can be controlled via the `CHECKPOINT_DIR` environment variable (defaults to `./checkpoints`).

## Experiment tracking

Both Active Matter training presets log to Weights & Biases (W&B) by default.
Sign in with `wandb login` before training. The default project is
`JEPA-anti-collapse` in your configured entity. To use the shared workspace, set

```bash
export WANDB_ENTITY=noga-nyu
export WANDB_PROJECT=JEPA-anti-collapse
```

Use `WANDB_MODE=offline` to keep a syncable run locally or `train.wandb=false`
to skip W&B. Both options preserve the evaluation files and [results.tsv](results.tsv).
Setting `results_path=null` skips automatic evaluation and the TSV row while
training and compute metrics continue to log when W&B is enabled.

Use one slash in each W&B scalar name to group related charts.

- `train/` — optimizer progress, gradients and losses
- `val/` — validation scores and selected probe settings
- `test/` — final test scores and probe settings
- `collapse/` — representation diagnostics at each level
- `selection/` — checkpoint eligibility and equally weighted probe MSE
- `compute/` — GPU usage, elapsed time and throughput

The W&B run summary includes the flat `results.tsv` row under `results` and
the selected checkpoint's optimizer step under `val/best_step`.

### W&B training and compute

- **Once per run**
  - Resolved YAML configuration and Git commit
  - Parameter count and numerical precision
  - GPU model and count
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

Charts use `train/step` as the horizontal axis. Each optimizer update reports
the learning rate used, the L2 norm of the accumulated gradients and the
sample-weighted mean of each loss across contributing microbatches. Epochs start
at 1. H-JEPA sums the level losses and logs each level separately, including
`train/level_1_loss` and `train/level_2_repr_loss`. Only the active objective's
penalties appear. Run config records `metrics_version=2` and `loss_reduction`
to distinguish the summed H-JEPA objective from older runs.

### Evaluation schedule

The [harness](eval/harness.py) counts optimizer updates across epoch boundaries.
Gradient accumulation counts as one update. Use the same intervals for runs
being compared.

- `train.probe_every=null` runs the probes only at the end. A positive integer
  also runs them every N updates. The final update is scored exactly once.
- `train.collapse_every=probes` shares each probe pass, including the final
  pass. This default skips the initial evaluation. A positive integer such
  as `500` requests independent checks at steps 0, 500, 1000 and so on.
  Set `null` to skip full diagnostics. Every probe still checks the
  validation spectrum at every level in the same pass.

For short experiments, keep the defaults. For longer comparisons, set
`train.probe_every` to a common interval and leave `train.collapse_every=probes`.
Each event records `compute/eval_seconds` for that pass and
`compute/eval_fraction` for the cumulative share of elapsed run time spent
in frozen evaluation. Both are in W&B and `evaluations.jsonl`. For a 10%
budget, allow at least nine times the measured pass duration in training
between evaluations. Include the final pass in that budget. The reference
JEPA trainer also computes its usual validation loss each epoch, separately
from these frozen evaluations.

Collapse-only checks still need training windows for PCA and validation
windows for diagnostics. They skip the test split. During frozen evaluation,
H-JEPA reuses the frame CNN features within each trajectory and applies
temporal compression separately to each original window. No features persist across
checkpoints. Temporal encoders continue to process complete windows.

### W&B validation and test scores

At each probe evaluation, score frozen embeddings
with [eval/score.py](eval/score.py) and record all eight validation fields.
The scorer fits both probes on the training split and selects their settings
on validation. Each mean MSE averages the errors for standardized α and ζ.

- **Linear probe (Ridge)**
  - `val/linear_mse_alpha` — MSE for α
  - `val/linear_mse_zeta` — MSE for ζ
  - `val/linear_mse` — mean MSE across α and ζ
  - `val/linear_lambda` — selected Ridge penalty
- **kNN probe**
  - `val/knn_mse_alpha` — MSE for α
  - `val/knn_mse_zeta` — MSE for ζ
  - `val/knn_mse` — mean MSE across α and ζ
  - `val/knn_k` — selected number of neighbors

Each probe event also records `selection/level_1_collapsed` (and the
corresponding flag for every higher level) and `selection/eligible`.
Only eligible checkpoints receive a `selection/mean_mse`. All eight raw
probe fields remain available for rejected checkpoints in the history.

After selecting a checkpoint, run final evaluation once on its saved archive.
Replace the path below with the one printed during training.

```bash
python -m eval.harness --test checkpoints/hjepa/probes/RUN_ID/embeddings.npz
```

This creates a separate W&B test run with the training run ID in its config,
logs the same eight fields under `test/`, and prints and saves the scorer's
receipt in `test/receipt`. Training never computes test scores. For a local
receipt only, use `python -m eval.score --test path/to/embeddings.npz`.

### W&B collapse diagnostics

Log the 26 scalars below for each level at every scheduled collapse check.
Use the same validation windows across runs
and checkpoints. The keys below apply to JEPA and the first H-JEPA level.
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
  - `collapse/level_1_temporal_delta_rms` — root mean square of elementwise changes between consecutive states.
  - `collapse/level_1_temporal_effective_rank` — covariance rank of the matrix with one flattened state difference per consecutive pair.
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

#### Numerical arrays for W&B

Save one W&B artifact per collapse check. Group the arrays by level and
include `train/step`, window IDs (`ids_val`) and labels (`y_val`) for alignment.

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

The harness saves the [collapse diagnostics](eval/collapse.py) under
`<out_path>/probes/<run_id>/`. The file `evaluations.jsonl` records scalars
by optimizer step. Each `collapse_<step>.npz` contains the aligned arrays
under `level_1/`, `level_2/` and so on. With W&B enabled, each archive is
also logged as one artifact. The local files work with `train.wandb=false`.

Temporal measurements use each distinct trajectory and timestamp once.
Timestamps mark the last input frame of each state. `temporal_similarity_by_lag`
has columns for lag in frames and mean cosine. The archive keeps up to 64
evenly spaced states per level in sorted trajectory and timestamp order,
with `trajectory_ids` and `timestamps` identifying the saved grids. All
validation states contribute to the statistics.

### Run summary in `results.tsv`

At run end, write these 14 columns in order. Use the eligible checkpoint
with the lowest `selection/mean_mse` for both probe scores. Its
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
