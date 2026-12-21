# Team BaGoBu: submission archive

Lucas Barbosa, George Buck, Noga Gottlieb. DS-GA 1008, Fall 2026.

The submitted model is **pooled VICReg**: the reference JEPA and its VICReg
loss, plus VICReg's variance and covariance terms on the spatial mean of each
encoder map. The leaderboard file reads the seed-1 encoder after 5 epochs at
batch size 64 as 16-frame spatial means (128 features per clip).

| Split | Linear MSE (α / ζ) | k-NN MSE (α / ζ) |
|---|---|---|
| Validation | 0.2433 (0.0392 / 0.4473) | 0.2263 (0.0462 / 0.4063) |
| Test, from the receipt | 0.2189 (0.0527 / 0.3851) | 0.2514 (0.0424 / 0.4605) |

`receipt BaGoBu.npz  file 456bd69b2121  score.py da90da7af110  F 16  d 128  linear 0.2189  kNN 0.2514`

## Contents

| Path | Contents |
|---|---|
| `report/` | Final report (PDF) |
| `submission/` | `BaGoBu.npz` (submitted embeddings) and `BaGoBu_receipt.txt` |
| `weights/seed1-job-69379/` | Submitted model: `restart.pt` (final state after epoch 5), `ConvEncoder_1.pth` to `ConvEncoder_4.pth` and `ConvPredictor_1.pth` to `ConvPredictor_4.pth` (after epochs 2 to 5) and the resolved `config.yaml`. `ConvEncoder_4.pth` is the submitted encoder. |
| `weights/seed2-job-71143/` | The same files for seed 2 |
| `embeddings/` | 16-frame spatial-mean embeddings of both seeds, re-exported from the weights. Seed 1's features equal `submission/BaGoBu.npz` bit for bit. |
| `logs/` | Training logs (`slurm-69379.out`, `slurm-71143.out`), Slurm accounting (`sacct.txt`) and the validation scores of both seeds (`score-validation.txt`) |
| `code/anticollapse-7f9238a/` | The code that trained the submitted model (`lbxa/anticollapse`, commit `7f9238a`) |
| `code/jepacollapse/` | Team repository (`lbxa/jepacollapse`): embedding export, course scorer, the pooled VICReg port, and the other experiments in the report |
| `ENV.md`, `requirements.txt` | Environment |
| `pooled-vicreg-vs-baseline.diff` | Diff of `code/anticollapse-7f9238a/baselines` against the baseline repository (`helenqu/physical-representation-learning`, commit `bb77f7b`), lockfile excluded |

The criterion is `code/anticollapse-7f9238a/baselines/physics_jepa/pooled_queue.py`,
called from `physics_jepa/train_jepa.py`. The encoder and predictor are the
reference CNN in `physics_jepa/model.py`, unchanged (about 2.1 M and 0.8 M
parameters). The same terms are in `code/jepacollapse/regularizers/run_level.py`
and return identical losses. `code/jepacollapse/index/E008/pooled-vicreg.md`
documents the method in more detail.

## Loss and settings

```
L = 2 · MSE(prediction, target) + 40 · v(Z) + 2 · c(Z)                     # reference VICReg over every spatial position
  + 16 · Σ_{m ∈ {prediction, target}} [ 40 · v(mean_hw m) + 2 · c(mean_hw m) ]   # pooled terms on clip means
```

`v` is VICReg's hinge `mean_j relu(1 − std_j) / 2`, and `c` is the sum of
squared off-diagonal covariances divided by the dimension (128). The pooled
statistics use the 4 clips of each micro-batch and a queue of the 60 previous
clip means of each branch, stored without gradient. The factor 16 undoes the
trainer's division by the 16 accumulation steps.

| Setting | Value |
|---|---|
| Pooled variance, covariance weights and queue | 40, 2, 60 clips |
| Reference VICReg weights (prediction, variance, covariance) | 2, 40, 2 |
| Micro-batch, effective batch | 4, 64 (16 accumulation steps) |
| Optimizer | AdamW, learning rate 5 × 10⁻⁴ (10⁻³ × √(64/256)), cosine to 10⁻⁶, weight decay 0.05 |
| Training | 5 epochs (685 updates), 16-frame context and the next 16 frames, 224 × 224, input noise σ = 1 |
| Labels | α and ζ are not used in training |

## Seeds and determinism

Seeds 1 (submitted) and 2 are set with `train.seed`, which seeds Python,
NumPy, PyTorch and CUDA before the model and data loaders are built. Each
training log prints the seed and the full configuration. cuDNN runs with
PyTorch's defaults (non-deterministic algorithms allowed), so a rerun matches
the recipe but not the weights bit for bit.

## Compute

| | |
|---|---|
| GPU | One NVIDIA A100-SXM4-40GB per run (NYU HPC Cloud Bursting, partition `c12m85-a100-1`) |
| Precision | FP32, no mixed precision |
| Time | About 4.5 GPU-hours per run. `logs/sacct.txt` has the exact elapsed times. |
| Peak GPU memory | About 24.5 GB, measured in a benchmark of the same model at micro-batch 4 |

The report's compute section accounts for the whole project.

## Reproduce

### Environment

Python 3.12 with [uv](https://docs.astral.sh/uv/). Set `THE_WELL_DATA_DIR`
to the parent of `active_matter/`, which holds the Active Matter HDF5 files under
`active_matter/data/{train,valid,test}` (`polymathic-ai/active_matter` on
Hugging Face). `ENV.md` lists the pinned versions.

### Train

From `code/anticollapse-7f9238a/`, after `(cd baselines && uv sync --locked)`.
On Slurm, exactly as the submitted runs were launched:

```bash
B_EFF=64 POOLED_STD=40 POOLED_COV=2 SAVE_EVERY=1 SEED=1 sbatch baselines/scripts/active_matter/run_vicreg_batch_sweep.slurm
```

Without Slurm, the same run:

```bash
cd baselines && source scripts/env_setup.sh
WANDB_MODE=offline python -m physics_jepa.train_jepa configs/train_activematter_small.yaml \
  train.batch_size=4 +train.target_global_batch_size=64 train.lr=0.0005 train.num_epochs=5 \
  train.report_every=10 train.cov_coeff=2 train.save_every=1 train.run_name=vicreg-bs64-pstd40-pcov2-seed1 \
  +train.seed=1 +train.pooled_std_coeff=40 +train.pooled_cov_coeff=2 \
  out_path=runs/pooled-seed1 +train.restart_path=runs/pooled-seed1/restart.pt
```

Use `SEED=2` (or `+train.seed=2`) for seed 2. Leave out `POOLED_STD` and
`POOLED_COV` for the VICReg baseline at the same batch size, and use
`B_EFF=256` for the default batch size. The no-regularizer and SIGReg runs
of the report are documented in the report and `code/jepacollapse`.

### Export and score

From `code/jepacollapse/`, after `uv sync --locked`. The probes are a ridge
regression and k-NN regression on standardized features, with the penalty and
the number of neighbours chosen on validation (`eval/score.py`, the course
scorer).

```bash
source scripts/env_setup.sh
python -m eval.readouts ../../weights/seed1-job-69379/restart.pt --out-dir ../../embeddings/rerun --name pooled-seed1
python -m eval.score ../../embeddings/rerun/pooled-seed1-f16-mean.npz   # validation
python -m eval.score ../../submission/BaGoBu.npz                        # validation scores of the submitted file
python -m eval.score --test ../../submission/BaGoBu.npz                 # reproduces the receipt
```

`pooled-seed1-f16-mean.npz` is the submitted readout. `eval.readouts` also
writes the 32-frame and mean + standard deviation readouts compared in the
report's appendix.
