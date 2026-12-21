# Environment

The Python dependencies are pinned in [`uv.lock`](uv.lock).
[`requirements.txt`](requirements.txt) lists the same direct dependencies
without pins, for installs without uv. [Setup](README.md#setup) in the README
gives the full install and data steps.

## Software

| Component | Version |
|---|---|
| Python | 3.12 ([`.python-version`](.python-version)) |
| PyTorch | 2.15.0 |
| NumPy | 2.5.5 |
| scikit-learn | 1.10.0 (probes) |
| the-well | 1.2.0 (Active Matter loader) |
| Hydra, OmegaConf | 1.3.8, 2.3.1 |
| Weights & Biases | 0.31.3 |
| huggingface-hub | 2.7.0 |

```bash
uv sync --locked                 # creates .venv from uv.lock
source scripts/env_setup.sh      # activates .venv and sets THE_WELL_DATA_DIR
python -m eval.environment       # checks the tracking and upload variables
python -m unittest discover -s tests
```

Without uv: `python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt`.
This resolves the newest versions allowed, not the pinned ones.

## Hardware

Training ran on NYU HPC Cloud Bursting, one NVIDIA A100-SXM4-40GB per job
(partition `c12m85-a100-1`). The submitted pooled VICReg runs were allocated
12 CPUs and 85 GB of host memory (Slurm accounting, jobs 69379 and 71143); the
later E008 jobs request 8 CPUs and 32 GB. The
reference JEPA with VICReg uses about 24.5 GB of GPU memory at a micro-batch
of 4 clips in FP32. Probes and the course scorer run on CPU. Compute
totals are in the report's compute section.

## Data

The Active Matter dataset of The Well (`polymathic-ai/active_matter` on
Hugging Face), with the official train, validation and test splits.
`THE_WELL_DATA_DIR` is the parent of `active_matter/`. The HDF5 files belong
under `$THE_WELL_DATA_DIR/active_matter/data/{train,valid,test}`. On Burst
the default is `/scratch/$USER`.

```bash
hf download polymathic-ai/active_matter --repo-type dataset --local-dir /scratch/$USER/active_matter
```

No pretrained weights or other datasets are loaded.

## Variables

Copy [`.env.example`](.env.example) to `.env` in the repository root. Never
commit `.env`.

| Variable | Purpose |
|---|---|
| `THE_WELL_DATA_DIR` | Parent directory of `active_matter/` |
| `WANDB_API_KEY` | Weights & Biases logging (entity `noga-nyu`, project `JEPA-anti-collapse`) |
| `HF_TOKEN` | Write access to the checkpoint bucket |
| `HF_BUCKET` | Bucket for checkpoints and embeddings, `owner/name` |

## Submitted model

The submitted pooled VICReg runs used the earlier repository `lbxa/anticollapse`
at commit `7f9238a` (`baselines/uv.lock`): Python 3.12, PyTorch 2.15.0, NumPy
2.5.5, scikit-learn 1.9.1, the-well 1.2.0. See
[`index/E008/pooled-vicreg.md`](index/E008/pooled-vicreg.md).
