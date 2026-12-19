"""Trace E007 validation spectra and probe selected frozen checkpoints."""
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
    weights = torch.load(path, map_location="cpu", weights_only=True)
    torch.nn.modules.utils.consume_prefix_in_state_dict_if_present(weights, "module.")
    module.load_state_dict(weights)
    return module.eval().requires_grad_(False)


def probe_epochs(name):
    if name.startswith("E007-sigreg-b8-"):
        return (4, 8)
    if name.startswith("E007-sigreg-"):
        return (4, 8, 10, 16, 20)
    return (4, 10, 16, 20)


MOTION_RUNS = {
    "vicreg-motion-seed1-55179": (5, "vicreg_motion_margin"),
    "vicreg-continuous16-seed1-8ep-56780": (8, "vicreg_continuous_motion_16"),
}


def motion_config(source):
    epoch, loss = MOTION_RUNS[source.name]
    cfg = OmegaConf.load(source / "config.yaml")
    actual = (cfg.dataset.num_frames, cfg.train.seed, cfg.train.num_epochs, cfg.model.loss)
    print("Saved motion settings (frames, seed, epochs, objective)", actual)
    if actual != (4, 1, epoch, loss):
        raise ValueError(f"Unexpected motion configuration in {source}")
    if epoch == 8 and (cfg.train.motion_channels, cfg.train.motion_min_percentile_gap) != (16, 0.25):
        raise ValueError("Expected the last-16-channel percentile objective")
    weights = source / f"ConvEncoder_{epoch - 1}.pth"
    if not weights.is_file():
        raise FileNotFoundError(weights)
    OmegaConf.set_struct(cfg, False)
    cfg.seed = cfg.train.seed
    cfg.out_path = str(Path("checkpoints").resolve() / source.name)
    return cfg, epoch, weights


@torch.inference_mode()
def evaluate(source, device, *, ablation=False, motion=False):
    if motion:
        cfg, epoch, weights = motion_config(source)
        folder = source
        epochs = (epoch,)
        available = {epoch: weights}
        label = f"motion-eval-ep{epoch}"
    else:
        configs = list(source.glob("*/config.yaml"))
        if not configs:
            print("Skipping run without a saved config:", source)
            return
        config, = configs
        folder = config.parent
        epochs = (2, 4, 6, 8) if ablation else probe_epochs(source.name)
        label = "batch-ablation" if ablation else "eval"
        available = {}
        for epoch in range(2, max(epochs) + 1, 2):
            weights = folder / f"ConvEncoder_{epoch - 1}.pth"
            if weights.is_file():
                available[epoch] = weights
            else:
                print(f"Skipping missing epoch {epoch}: {weights}")
        if not available:
            return
        cfg = OmegaConf.load(folder / "config.yaml")
        if cfg.train.run_name != source.name:
            raise ValueError("The saved run name must match the checkpoint directory")
    training_batch = cfg.train.batch_size
    if motion:
        cfg.train.batch_size = 2
    torch.manual_seed(cfg.seed)
    encoder, predictor, _ = get_model_and_loss_cnn(
        cfg.model.dims, cfg.model.num_res_blocks, cfg.dataset.num_frames,
        in_chans=cfg.dataset.num_chans)
    encoder.to(device)
    encode, fmt = MODEL_FORMATS["jepa"]
    require_environment()
    with wandb.init(project=project(), group="E007", job_type="evaluation",
                    name=f"{source.name}-{label}",
                    config={"source_run": source.name, "probe_epochs": epochs, "seed": cfg.seed,
                            "training_batch_size": training_batch, "objective": getattr(cfg.model, "loss", None)}) as run:
        print("Evaluation", run.url)
        artifacts = RunArtifacts(cfg, f"{source.name}-{label}-{run.id}", run, fmt)
        out = artifacts.output
        out.mkdir(parents=True, exist_ok=False)
        print("Saving to", out)
        data = cfg.dataset
        val = get_dataset(data.name, data.num_frames, split="val", resolution=data.resolution, offset=1)
        ids = [f"{name}:{obj}:{t}" for name, obj, t in val.index]
        for group in ("val", "curve", "selection", "collapse"):
            run.define_metric(group + "/*", step_metric="epoch")

        # Prioritize the comparison endpoint within the Slurm wall time.
        endpoint = max(epochs)
        order = sorted(available, key=lambda e: (e != endpoint, e))
        with (out / "curve.jsonl").open("w") as history:
            for epoch in order:
                restore(encoder, available[epoch])
                row = {"epoch": epoch}
                if epoch in epochs:
                    final = epoch == endpoint
                    directory = out if final else out / f"epoch-{epoch}"
                    check = collapse.CollapseCheck(cfg, epoch) if final else None
                    head = None
                    if final:
                        weights = folder / f"ConvPredictor_{epoch - 1}.pth"
                        if weights.is_file():
                            head = restore(predictor, weights).to(device)
                        else:
                            print("Missing predictor, skipping forecasts and upload:", weights)
                    path = directory / "embeddings.npz"
                    cached = None
                    if ablation and not final:
                        for archive in sorted(out.parent.glob(f"{source.name}-*/epoch-{epoch}/embeddings.npz")):
                            if archive.with_name("validation.json").exists() and archive.stat().st_mtime >= available[epoch].stat().st_mtime:
                                cached = archive
                                break
                    levels = {}
                    if cached is None:
                        write_embeddings(encoder, cfg, encode, device, path, check=check,
                                         predictor=head, validation_stats=levels)
                    else:
                        directory.mkdir(exist_ok=True)
                        print("Reusing", cached)
                        path = cached
                    with np.load(path) as archive:
                        np.testing.assert_array_equal(ids, archive["ids_val"])
                        if cached is not None:
                            levels[1], _ = collapse.spectrum(archive["X_val"])
                    stats = levels[1]
                    result = ProbeResult(validation_scores(path), levels)
                    row.update(result.metrics())
                    if check is not None:
                        diagnostics, arrays = check.finish()
                        arrays["epoch"] = arrays.pop("train/step")
                        np.savez(out / f"collapse_{epoch}.npz", **arrays)
                        row.update(diagnostics)
                    (directory / "validation.json").write_text(json.dumps(row, indent=2))
                    if final:
                        run.summary.update({f"epoch{epoch}/{k}": v for k, v in result.metrics().items()})
                        if result.eligible and head is not None:
                            cfg.train.batch_size = training_batch
                            fmt.save(out, encoder, cfg, head)
                            if not motion:
                                artifacts._publish_selected()
                else:
                    batches = encode(encoder, val, device, cfg.train.batch_size, False)
                    rows = [next(batch)[0].mean(dim=(1, 3, 4)).cpu().numpy() for batch in batches]
                    stats, _ = collapse.spectrum(np.concatenate(rows))
                row.update({f"curve/{k}": stats[k] for k in ("covariance_rank", "rms_std", "singular_rank")})
                row["curve/collapsed"] = collapse.is_collapsed(stats)
                print(json.dumps(row), file=history, flush=True)
                print(row)
                run.log(row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--batch-ablation", action="store_true")
    modes.add_argument("--motion", action="store_true")
    args = parser.parse_args()
    evaluate(args.source, torch.device("cuda:0"), ablation=args.batch_ablation, motion=args.motion)
