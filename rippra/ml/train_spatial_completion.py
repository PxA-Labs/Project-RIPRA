"""Kaggle-GPU-only training of normalized corrections to spatial interpolation."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import numpy as np
import torch
from torch.utils.data import DataLoader
from train_sequence import SHSequenceDataset
from completion_models import SpatialResidualCompletion, INFERENCE_PRECISION
from slope_contract import SLOPE_HISTORY


def masked_metrics(model, loader, device):
    model.eval()
    squared = spatial_squared = count = 0.0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            n = model.nspots
            missing = 1.0 - y[:, 2*n:]
            clean = y[:, :2*n]
            squared += (((model(x) - clean).double().square()) * missing).sum().item()
            spatial_squared += (((model.spatial_prior(x) - clean).double().square()) * missing).sum().item()
            count += missing.sum().item()
    if not count:
        raise ValueError("No missing validation entries")
    return {"model_rmse_px": (squared/count)**0.5, "spatial_rmse_px": (spatial_squared/count)**0.5,
            "missing_entries": int(count)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--source_manifest", required=True)
    parser.add_argument("--training_generator_seed", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split_seed", type=int, default=42)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()
    if not Path("/kaggle/working").is_dir() or not os.environ.get("KAGGLE_KERNEL_RUN_TYPE"):
        raise RuntimeError("Kaggle-only training; refusing to train on a local PC")
    if not torch.cuda.is_available():
        raise RuntimeError("A Kaggle CUDA GPU is required; CPU training is disabled")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    manifest_path = Path(args.source_manifest).resolve()
    manifest = json.loads(manifest_path.read_text())
    for relative, expected in manifest["files"].items():
        if hashlib.sha256((manifest_path.parent/relative).read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"Training source changed: {relative}")
    dataset = SHSequenceDataset(args.dataset, lookback=SLOPE_HISTORY, task="complete_slopes")
    train, validation, original_test = dataset.split_by_sequence(dataset, seed=args.split_seed)
    if not all(len(part) for part in (train, validation, original_test)):
        raise ValueError("Three disjoint nonempty sequence splits are required")
    train_sequences = sorted({dataset.sequence_ids[i] for i in train.indices})
    validation_sequences = sorted({dataset.sequence_ids[i] for i in validation.indices})
    excluded_sequences = sorted({dataset.sequence_ids[i] for i in original_test.indices})
    with np.load(args.dataset) as source:
        centroids = source["centroids"]
        # Only training target frames fit the normalization. Validation/test never do.
        frame_indices = np.concatenate([np.arange(s*dataset.seq_len+SLOPE_HISTORY,
                                                    (s+1)*dataset.seq_len) for s in train_sequences])
        scale = max(float(np.sqrt(np.mean(np.square(source["displacements"][frame_indices])))), 1e-3)
    model = SpatialResidualCompletion(centroids, scale, hidden_dim=args.hidden_dim).cuda()
    train_loader = DataLoader(train, batch_size=args.batch_size, shuffle=True, pin_memory=True)
    val_loader = DataLoader(validation, batch_size=args.batch_size, shuffle=False, pin_memory=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    dataset_digest = hashlib.sha256(Path(args.dataset).read_bytes()).hexdigest()
    print(json.dumps({"seed":args.seed,"device":torch.cuda.get_device_name(0),"training_scale_px":scale,
                      "train_sequences":train_sequences,"validation_sequences":validation_sequences,
                      "excluded_original_test_sequences":excluded_sequences}), flush=True)
    initial = masked_metrics(model, val_loader, "cuda")
    print("Initial validation:", json.dumps(initial), flush=True)
    best = float("inf")
    history = []
    for epoch in range(args.epochs):
        model.train()
        squared = count = 0.0
        for x, y in train_loader:
            x, y = x.cuda(non_blocking=True), y.cuda(non_blocking=True)
            n = model.nspots
            missing = 1.0 - y[:, 2*n:]
            normalized_error = (model(x) - y[:, :2*n]) / scale
            loss = (normalized_error.square()*missing).sum() / missing.sum().clamp_min(1)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            squared += loss.item()*missing.sum().item()
            count += missing.sum().item()
        schedule.step()
        metrics = masked_metrics(model, val_loader, "cuda")
        if not np.isfinite(metrics["model_rmse_px"]) or not np.isfinite(squared):
            raise FloatingPointError("Nonfinite training/validation result")
        row={"epoch":epoch+1,"train_rmse_px":scale*(squared/max(count,1))**0.5,**metrics}
        history.append(row)
        (out/"training_history.json").write_text(json.dumps(history,indent=2)+'\n')
        print(f"Epoch {epoch+1:02d}/{args.epochs} train={row['train_rmse_px']:.6f} "
              f"val={metrics['model_rmse_px']:.6f} spatial={metrics['spatial_rmse_px']:.6f} px", flush=True)
        if metrics["model_rmse_px"] < best:
            best = metrics["model_rmse_px"]
            checkpoint={"architecture":"spatial_residual_mlp","nspots":model.nspots,
                        "hidden_dim":args.hidden_dim,"lookback":SLOPE_HISTORY,
                        "centroids":centroids.tolist(),"slope_scale":scale,
                        "model_state_dict":model.state_dict(),"seed":args.seed,"split_seed":args.split_seed,
                        "epoch":epoch,"epochs_requested":args.epochs,"val_loss":best**2,
                        "validation_metrics":metrics,"dataset_sha256":dataset_digest,
                        "training_generator_seed":args.training_generator_seed,"inference_precision":INFERENCE_PRECISION,
                        "training_script":"rippra/ml/train_spatial_completion.py",
                        "train_sequence_ids":train_sequences,"validation_sequence_ids":validation_sequences,
                        "excluded_original_test_sequence_ids":excluded_sequences,
                        "normalization_fit_sequence_ids":train_sequences,
                        "source_commit":manifest["source_commit"],
                        "source_manifest_sha256":hashlib.sha256(manifest_path.read_bytes()).hexdigest()}
            torch.save(checkpoint,out/"best_sequence_complete_slopes.pt")
    best_checkpoint=torch.load(out/"best_sequence_complete_slopes.pt",map_location="cpu",weights_only=True)
    (out/"validation.json").write_text(json.dumps(best_checkpoint["validation_metrics"],indent=2)+'\n')
    # No original or new test sequence is evaluated by training.
    print("Best validation checkpoint:",json.dumps(best_checkpoint["validation_metrics"]),flush=True)


if __name__ == "__main__":
    main()
