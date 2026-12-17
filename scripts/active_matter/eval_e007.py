"""Evaluate a saved E007 epoch-20 pair and trace earlier validation spectra."""
import argparse
import json
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf
import torch
import wandb

from eval import collapse
from eval.artifacts import RunArtifacts
from eval.embeddings import validation_scores, write_embeddings
from eval.environment import require_environment
from eval.harness import MODEL_FORMATS, ProbeResult
from eval.tracking import project
from physics_jepa.data import get_dataset
from physics_jepa.model import get_model_and_loss_cnn


def restore(module, path):
    module.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return module.eval().requires_grad_(False)


@torch.inference_mode()
def evaluate(source, device):
    checkpoint, = source.glob("*/ConvEncoder_19.pth")
    folder = checkpoint.parent
    cfg = OmegaConf.load(folder / "config.yaml")
    if cfg.train.run_name != source.name:
        raise ValueError("The saved run name must match the checkpoint directory")
    torch.manual_seed(cfg.seed)
    encoder, predictor, _ = get_model_and_loss_cnn(
        cfg.model.dims, cfg.model.num_res_blocks, cfg.dataset.num_frames,
        in_chans=cfg.dataset.num_chans)
    restore(encoder, checkpoint).to(device)
    restore(predictor, folder / "ConvPredictor_19.pth").to(device)
    encode, fmt = MODEL_FORMATS["jepa"]
    require_environment()
    with wandb.init(project=project(), group="E007", job_type="evaluation",
                    name=f"{source.name}-eval20",
                    config={"source_run": source.name, "epoch": 20, "seed": cfg.seed,
                            "training_batch_size": cfg.train.batch_size}) as run:
        print("Evaluation", run.url)
        artifacts = RunArtifacts(cfg, f"{source.name}-eval20-{run.id}", run, fmt)
        out = artifacts.output
        out.mkdir(parents=True, exist_ok=False)
        print("Saving to", out)
        levels = {}
        check = collapse.CollapseCheck(cfg, 20)
        path = write_embeddings(encoder, cfg, encode, device, out / "embeddings.npz",
                                check=check, predictor=predictor, validation_stats=levels)
        diagnostics, arrays = check.finish()
        arrays["epoch"] = arrays.pop("train/step")
        np.savez(out / "collapse_20.npz", **arrays)
        result = ProbeResult(validation_scores(path), levels)
        metrics = {**diagnostics, **result.metrics()}
        (out / "validation.json").write_text(json.dumps(metrics, indent=2))
        print("Epoch 20", result.summary(), "eligible", result.eligible)
        run.summary.update(metrics)
        if result.eligible:
            fmt.save(out, encoder, cfg, predictor)
            artifacts._publish_selected()

        data = cfg.dataset
        val = get_dataset(data.name, data.num_frames, split="val", resolution=data.resolution, offset=1)
        with np.load(path) as archive:
            ids = [f"{name}:{obj}:{t}" for name, obj, t in val.index]
            np.testing.assert_array_equal(ids, archive["ids_val"])
        run.define_metric("curve/*", step_metric="epoch")
        with (out / "curve.jsonl").open("w") as history:
            for epoch in range(2, 21, 2):
                weights = folder / f"ConvEncoder_{epoch - 1}.pth"
                if not weights.exists():
                    print("Missing", weights)
                    continue
                stats = levels[1]
                if epoch < 20:
                    restore(encoder, weights)
                    batches = encode(encoder, val, device, cfg.train.batch_size, False)
                    rows = [next(batch)[0].mean(dim=(1, 3, 4)).cpu().numpy() for batch in batches]
                    stats, _ = collapse.spectrum(np.concatenate(rows))
                row = {f"curve/{k}": stats[k] for k in ("covariance_rank", "rms_std", "singular_rank")}
                row.update({"epoch": epoch, "curve/collapsed": collapse.is_collapsed(stats)})
                print(json.dumps(row), file=history, flush=True)
                print(row)
                run.log(row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    evaluate(parser.parse_args().source, torch.device("cuda:0"))
