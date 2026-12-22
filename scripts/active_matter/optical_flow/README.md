# Continuous optical flow · epoch 4

[W&B run 0117267a0518637c](https://forge.coreweave.com/wandb/noga-nyu/JEPA-anti-collapse/runs/0117267a0518637c)
trained for eight epochs. This archive covers epoch 4, the zero-indexed
`vicreg-continuous16-seed1-8ep-56780/ConvEncoder_3.pth` checkpoint.
The model used four input frames and applied the motion loss to 16 of 128 channels.

## Verify the saved results

Run `python3 verify_epoch4.py` here with Python 3.10+ and NumPy.
It checks the trajectory metrics and PCA variance fractions, then recomputes
both spectra from the original validation subset. No GPU or training data is required.

| File under results/ | Contents |
| --- | --- |
| spectrum_embeddings.npz | Original spectrum extraction with plain SVReg and continuous VICReg |
| epoch4_pca_subset_spectrum.json and .png | Per-channel spread, singular values, effective ranks and spectrum plot |
| embeddings.npz | Separate video extraction with VICReg control, continuous VICReg and plain SVReg |
| motion_pca_with_control_4k.json and .mp4 | Trajectory statistics and rendered PCA comparison |
| shared32_spectrum.json and train32_spectrum.json | Separate diagnostics using 32-frame observation windows |

Both NPZ files contain the motion model in `latent_1` (222 validation windows
across three trajectories, 128 channels). Use `labels`, `checkpoints` and
`lengths` to identify the other models and trajectory boundaries. The two
extractions differ slightly in floating-point values. Use the matching file
for each analysis. Raw concentration frames are omitted. Rendering a new video
requires running the extraction in analyze_motion_pca.py with the original data
and checkpoints. These subsets cannot be scored by score.py. No model weights,
full split export or official epoch 4 test receipt were available for this archive.

## Original training environment

The archived launcher targets the course physical-representation-learning
checkout. Set JEPA_REPO_DIR to that checkout, install the included YAML in
its configs directory and apply vicreg-epoch-restart.patch there if needed.
Check the Python environment paths and W&B destination in the launcher and
trainer before submitting. From this directory use

```bash
MOTION_EPOCHS=8 sbatch run_motion_subspace.sbatch vicreg-continuous16
```

The launcher builds the Farnebäck flow cache before training. The saved
probe script uses its own validation protocol. check_latent_spread.py
supports the separate shared-window analysis with --shared-frames 32.
