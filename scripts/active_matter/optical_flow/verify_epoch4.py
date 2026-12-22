"""Recompute the archived validation subset diagnostics with NumPy."""
import json
from pathlib import Path
import numpy as np
from analyze_motion_pca import project
from check_latent_spread import spread_metrics

root = Path(__file__).parent / "results"
models = json.loads((root / "motion_pca_with_control_4k.json").read_text())["models"]
spectra = json.loads((root / "epoch4_pca_subset_spectrum.json").read_text())
with np.load(root / "embeddings.npz", allow_pickle=False) as data:
    bounds = np.r_[0, np.cumsum(data["lengths"])]
    for i, model in enumerate(models):
        np.testing.assert_equal(model["checkpoint"], str(data["checkpoints"][i]))
        features = data[f"latent_{i}"]
        np.testing.assert_equal(features.shape, (bounds[-1], 128))
        _, fractions, tracks = project(features, bounds)
        np.testing.assert_allclose(fractions, model["top3_explained_variance"], atol=1e-6)
        for track, saved in zip(tracks, model["trajectories"], strict=True):
            for key, value in track.items():
                np.testing.assert_allclose(value, saved[key], atol=1e-6)
    np.testing.assert_equal(Path(models[1]["checkpoint"]).parts[-2:],
                            ("vicreg-continuous16-seed1-8ep-56780", "ConvEncoder_3.pth"))
with np.load(root / "spectrum_embeddings.npz", allow_pickle=False) as data:
    np.testing.assert_equal(str(data["checkpoints"][1]), models[1]["checkpoint"])
    for i, saved in enumerate(spectra):
        metrics = spread_metrics(data[f"latent_{i}"])
        for key, value in metrics.items():
            np.testing.assert_allclose(value, saved[key], atol=1e-8)
        print(saved["label"], {k: v for k, v in metrics.items() if np.isscalar(v)})
