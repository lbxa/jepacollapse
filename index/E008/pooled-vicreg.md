# Pooled VICReg: the submitted model

Pooled VICReg is the reference JEPA and its VICReg loss, plus VICReg's
variance and covariance terms on the spatial mean of each encoder map. The
team's leaderboard file is the seed-1 run below, read out as 16-frame spatial
means (128 features per clip). This page lists the criterion, the exact runs,
their scores, and the commands to train, export and score the model again.

## Criterion

The reference VICReg loss treats every spatial position of the 128 × 14 × 14
encoder map as a sample. The probes see one vector per clip: the spatial mean
of each channel. Pooled VICReg adds the variance and covariance terms of VICReg
on these clip means, separately for the predicted and the target maps:

```
L = L_VICReg(prediction, target)                      # reference: 2 · MSE + 40 · variance + 2 · covariance
  + 16 · Σ_{m ∈ {prediction, target}} [ 40 · v(mean_hw m) + 2 · c(mean_hw m) ]
```

`v` is VICReg's hinge `mean_j relu(1 − std_j) / 2` and `c` is the sum of
squared off-diagonal covariances divided by the dimension (128). A micro-batch
holds 4 clips, too few to estimate a 128 × 128 covariance, so each branch keeps
a queue of the 60 previous clip means without gradient (as MoCo does for
negatives). The statistics use 64 clips; gradients reach the 4 live ones. The
trainer divides each micro-batch loss by the 16 accumulation steps, so the
pooled terms are multiplied by 16 to give each live clip the gradient it would
get in one batch of 64.

| Setting | Value |
|---|---|
| Pooled variance and covariance weights | 40 and 2 |
| Queue | 60 previous clip means per branch (64 per estimate) |
| Reference VICReg weights (prediction, variance, covariance) | 2, 40, 2 |
| Micro-batch, effective batch | 4 clips, 64 clips (16 accumulation steps) |
| Learning rate | 5 × 10⁻⁴ (10⁻³ × √(64/256)), cosine to 10⁻⁶, weight decay 0.05 |
| Training | 5 epochs, 685 updates, 16-frame context and the next 16 frames, 224 × 224, input noise σ = 1 |
| Encoder and predictor | Reference CNN, unchanged (about 2.1 M and 0.8 M parameters) |

Code: [`regularizers/run_level.py`](../../regularizers/run_level.py)
(`PooledQueueTerms`) and the trainer
[`physics_jepa/train_contrastive.py`](../../physics_jepa/train_contrastive.py).
The submitted runs used the earlier implementation
`baselines/physics_jepa/pooled_queue.py` of `lbxa/anticollapse`. Both return
identical losses (see [E008, Evidence](E008.mdx#evidence)).

## Runs

| | Seed 1 (submitted) | Seed 2 |
|---|---|---|
| Slurm job | 69379 | 71143 |
| Code | `lbxa/anticollapse`, branch `batch-size-bench`, commit `7f9238a` | same |
| W&B run (entity `noga-nyu`, project `JEPA-anti-collapse`) | `active-vicreg-bs64-pstd40-pcov2-seed1-69379` | `active-vicreg-bs64-pstd40-pcov2-seed2-71143` |
| Weights, log and embeddings | `hf://buckets/ds-ga-1008-fl26/jepacollapse/pooled-vicreg/seed1-job-69379/` | `hf://buckets/ds-ga-1008-fl26/jepacollapse/pooled-vicreg/seed2-job-71143/` |
| Checkpoints on Burst | `/scratch/$USER/checkpoints/active_matter_vicreg_bs/bs64-pstd40-pcov2-seed1-job-69379/` | `.../bs64-pstd40-pcov2-seed2-job-71143/` |
| Hardware | one A100-SXM4-40GB, FP32, about 4.5 GPU-hours | same |

Both runs saved the encoder after every epoch from epoch 2 (`SAVE_EVERY=1`).
The submitted file reads the final state (epoch 5).

Each folder of the private team bucket holds:

| File | Contents |
|---|---|
| `restart.pt` | Final training state after epoch 5: encoder, predictor, optimizer and run configuration |
| `active_matter-16frames-cnn-jepa-vicreg-bs64-pstd40-pcov2-seed<N>_<date>/` | `ConvEncoder_1.pth` to `ConvEncoder_4.pth` and `ConvPredictor_1.pth` to `ConvPredictor_4.pth`, saved after epochs 2 to 5, and the run's `config.yaml`. `ConvEncoder_4.pth` is the final encoder. |
| `slurm-<job>.out` | Training log |
| `pooled-s<N>-f16-mean.npz` | 16-frame spatial-mean embeddings in the course scorer's format. For seed 1 the features equal the submitted file's. |

## Scores

Course scorer ([`eval/score.py`](../../eval/score.py)), 16-frame spatial
means, 128 features. α and ζ are standardized with their training mean and
standard deviation.

| Split | Seed | Linear (α / ζ) | k-NN (α / ζ) |
|---|---|---|---|
| Validation | 1 | 0.2433 (0.0392 / 0.4473) | 0.2263 (0.0462 / 0.4063) |
| Validation | 2 | 0.2560 (0.0465 / 0.4655) | 0.2295 (0.0561 / 0.4030) |
| Test (submitted) | 1 | 0.2189 (0.0527 / 0.3851) | 0.2514 (0.0424 / 0.4605) |

Seed 1 was chosen over seed 2 because its validation error was lower for both
probes. Receipt of the submitted file:
`receipt BaGoBu.npz  file 456bd69b2121  score.py da90da7af110  F 16  d 128  linear 0.2189  kNN 0.2514`.
Its features are identical, bit for bit, to the epoch-5 seed-1 embeddings
exported from job 69379.

## Reproduce

### Train in this repository

The run files set the run-level terms of E008 to zero, so the loss is the
reference VICReg plus the pooled terms. Every other setting equals the
five-epoch E008 run ([`tests/test_e008_pooled.py`](../../tests/test_e008_pooled.py)).

```bash
bash scripts/active_matter/run_e008.sh --check configs/e008/pooled-b64-seed1.yaml   # parse the run file
bash scripts/active_matter/run_e008.sh --smoke configs/e008/pooled-b64-seed1.yaml   # 40 training micro-batches, no tracking
bash scripts/active_matter/run_e008.sh --submit configs/e008/pooled-b64-seed1.yaml  # full run on one A100
```

Use `pooled-b64-seed2.yaml` for seed 2. The E008 trainer still builds the
run-level projector; it receives no gradient, but its initialization draws
from the random number generator, so a run here reproduces the recipe, not the
submitted weights bit for bit.

### Train exactly as submitted

From the root of `lbxa/anticollapse` at commit `7f9238a`, after the setup in
its `baselines/README.md`:

```bash
B_EFF=64 POOLED_STD=40 POOLED_COV=2 SAVE_EVERY=1 SEED=1 sbatch baselines/scripts/active_matter/run_vicreg_batch_sweep.slurm
B_EFF=64 POOLED_STD=40 POOLED_COV=2 SAVE_EVERY=1 SEED=2 sbatch baselines/scripts/active_matter/run_vicreg_batch_sweep.slurm
```

The launcher computes the learning rate and the queue size (B_EFF − 4) and
resumes from `restart.pt` after a preemption.

### Download

With `HF_TOKEN` set for a member of `ds-ga-1008-fl26`:

```bash
hf buckets sync hf://buckets/ds-ga-1008-fl26/jepacollapse/pooled-vicreg/seed1-job-69379 ./pooled-seed1
```

### Export and score

[`eval/readouts.py`](../../eval/readouts.py) accepts the earlier trainer's
`restart.pt`. The submitted readout is `<name>-f16-mean.npz`.

```bash
python -m eval.readouts ./pooled-seed1/restart.pt --out-dir <folder> --name pooled-seed1
python -m eval.score <folder>/pooled-seed1-f16-mean.npz           # validation
python -m eval.score --test <folder>/pooled-seed1-f16-mean.npz    # test, once
```

## Diff against the baseline

[`pooled-vicreg-vs-baseline.diff`](pooled-vicreg-vs-baseline.diff) compares
the baseline repository
([`helenqu/physical-representation-learning`](https://github.com/helenqu/physical-representation-learning),
commit `bb77f7b`) with `baselines/` of `lbxa/anticollapse` at `7f9238a`, the
code that trained the submitted model. The lockfile `uv.lock` is left out of
the diff. The criterion is `physics_jepa/pooled_queue.py` and its hook in
`physics_jepa/train_jepa.py`; the launcher above sets its weights. The other
changes add checkpoint and restart support, seeding, compute logging, a
micro-batch benchmark, Slurm scripts and setup notes. `physics_jepa/model.py`,
the data loader and the encoder and predictor are unchanged.

## Environment

This repository: see [Setup](../../README.md#setup) (`uv sync --locked`,
[`requirements.txt`](../../requirements.txt)). The submitted runs used the
`uv.lock` and `.python-version` of `lbxa/anticollapse` at `7f9238a`.
