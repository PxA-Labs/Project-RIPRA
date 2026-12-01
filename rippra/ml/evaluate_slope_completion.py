"""Evaluate reproducible checkpoints on disjoint physical test sequences.

RMSE is measured only where the current observation is missing. Baselines
receive observations and masks, never clean targets.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from train_sequence import SHSequenceDataset
from completion_models import load_completion_model, deployment_reference, INFERENCE_PRECISION

# A physical absolute bound avoids over-weighting relative error near zero.
# Restore the original strict pixel bound; stable inference fixes the math path.
# Shape, finite values, provenance, and independent runtime scoring remain strict.
ONNX_PARITY_ATOL_PX = 1e-4


def compare_runtime_predictions(exported, reference, strict=True):
    if exported.shape != reference.shape:
        raise ValueError("ONNX/PyTorch output shape mismatch")
    if not np.isfinite(exported).all() or not np.isfinite(reference).all():
        raise ValueError("Nonfinite ONNX/PyTorch predictions")
    difference = exported.astype(np.float64) - reference.astype(np.float64)
    max_abs = float(np.max(np.abs(difference))) if difference.size else 0.0
    if strict and max_abs > ONNX_PARITY_ATOL_PX:
        raise ValueError(f"ONNX/PyTorch mismatch: {max_abs:.8g} px exceeds "
                         f"the {ONNX_PARITY_ATOL_PX} px absolute bound")
    return {"max_abs_px": max_abs, "sum_squared_px": float(np.square(difference).sum()),
            "checked_values": int(difference.size), "passed": max_abs <= ONNX_PARITY_ATOL_PX}


def baselines(inputs, centroids):
    x = np.asarray(inputs)
    n = x.shape[-1] // 4
    observed = x[..., :2*n]
    masks = x[..., 2*n:] > 0.5
    spatial = observed[:, -1].copy()
    temporal = np.zeros_like(spatial)
    distance = ((centroids[:, None] - centroids[None, :]) ** 2).sum(-1)
    for b in range(len(x)):
        for axis in range(2):
            offset = axis*n
            valid = np.flatnonzero(masks[b, -1, offset:offset+n])
            missing = np.flatnonzero(~masks[b, -1, offset:offset+n])
            for k in missing:
                if len(valid):
                    nearest = valid[np.argmin(distance[k, valid])]
                    spatial[b, offset+k] = observed[b, -1, offset+nearest]
            for k in range(n):
                history = np.flatnonzero(masks[b, :, offset+k])
                if len(history):
                    temporal[b, offset+k] = observed[b, history[-1], offset+k]
    return {"spatial": spatial, "temporal_hold": temporal,
            "zero": np.zeros_like(spatial)}


def evaluate_checkpoint(path, dataset_path, centroids, batch_size=128, onnx_path=None, evaluation_dataset=None):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    digest = hashlib.sha256(Path(dataset_path).read_bytes()).hexdigest()
    if checkpoint["dataset_sha256"] != digest:
        raise ValueError("Evaluation dataset differs from the training split source")
    evaluation_path = evaluation_dataset or dataset_path
    evaluation_digest = hashlib.sha256(Path(evaluation_path).read_bytes()).hexdigest()
    with np.load(evaluation_path) as data:
        if "centroids" in data and not np.array_equal(data["centroids"], centroids):
            raise ValueError("Centroid coordinates differ from the physical dataset")
        if evaluation_dataset:
            if evaluation_digest == digest or "generator_seed" not in data:
                raise ValueError("External evaluation requires independently generated, identified sequences")
            if int(data["generator_seed"]) == checkpoint.get("training_generator_seed"):
                raise ValueError("Evaluation and training generator seeds must differ")
    n = checkpoint["nspots"]
    if centroids.shape != (n, 2) or not np.isfinite(centroids).all():
        raise ValueError("Finite centroid coordinates must match checkpoint geometry")
    dataset = SHSequenceDataset(evaluation_path, lookback=checkpoint["lookback"], task="complete_slopes")
    if evaluation_dataset:
        test_set = dataset
        if not len(test_set) or len(set(dataset.sequence_ids)) < 3:
            raise ValueError("External evaluation requires at least three nonempty fresh sequences")
    else:
        parts = dataset.split_by_sequence(dataset, seed=checkpoint["split_seed"])
        if not all(len(part) for part in parts):
            raise ValueError("Three nonempty disjoint sequence splits are required")
        test_set = parts[2]
    model = load_completion_model(checkpoint)
    precision = checkpoint.get("inference_precision", "float32_native")
    session = None
    if onnx_path:
        import onnxruntime as ort
        from slope_contract import SLOPE_CONTRACT_VERSION, SLOPE_LAYOUT
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        session = ort.InferenceSession(str(onnx_path), sess_options=options,
                                      providers=["CPUExecutionProvider"])
        expected_contract = f"{SLOPE_CONTRACT_VERSION}:{checkpoint['lookback']}:{n}:{SLOPE_LAYOUT}"
        metadata = session.get_modelmeta().custom_metadata_map
        expected = {"rippra.slope_contract": expected_contract,
                    "rippra.seed": str(checkpoint["seed"]),
                    "rippra.dataset_sha256": digest,
                    "rippra.source_commit": checkpoint["source_commit"]}
        if any(metadata.get(key) != value for key, value in expected.items()):
            raise ValueError("Exported model metadata differs from the checkpoint provenance or contract")
        precision = metadata.get("rippra.inference_precision", "float32_native")
    if precision == INFERENCE_PRECISION:
        model = deployment_reference(model)
    elif precision != "float32_native":
        raise ValueError(f"Unknown inference precision contract: {precision}")
    errors = dict.fromkeys(("model", "spatial", "temporal_hold", "zero"), 0.0)
    if session:
        errors["onnx_model"] = 0.0
    parity = {"max_abs_px": 0.0, "sum_squared_px": 0.0, "checked_values": 0}
    count = 0
    with torch.no_grad():
        for inputs, targets in DataLoader(test_set, batch_size=batch_size):
            target = targets[:, :2*n].numpy()
            missing = targets[:, 2*n:].numpy() < 0.5
            predictions = baselines(inputs.numpy(), centroids)
            predictions["model"] = model(inputs).numpy()
            if session:
                predictions["onnx_model"] = session.run(None, {"input": inputs.numpy()})[0]
                # Complete both independent scores before deciding whether parity passes.
                # Even a failed parity check must retain diagnostics and the evaluation report.
                difference = compare_runtime_predictions(predictions["onnx_model"], predictions["model"], strict=False)
                parity["max_abs_px"] = max(parity["max_abs_px"], difference["max_abs_px"])
                parity["sum_squared_px"] += difference["sum_squared_px"]
                parity["checked_values"] += difference["checked_values"]
            for name, prediction in predictions.items():
                if prediction.shape != target.shape:
                    raise ValueError(f"Incorrect {name} output shape")
                if not np.isfinite(prediction).all():
                    raise ValueError(f"Nonfinite {name} predictions")
                errors[name] += float(np.square(prediction.astype(np.float64) - target)[missing].sum())
            count += int(missing.sum())
    if not count:
        raise ValueError("No missing test entries; completion metrics are undefined")
    return {"seed": checkpoint["seed"], "split_seed": checkpoint["split_seed"],
            "dataset_sha256": digest, "source_commit": checkpoint["source_commit"],
            "evaluation_dataset_sha256": evaluation_digest,
            "evaluation_kind": "fresh_generated_sequences" if evaluation_dataset else "original_sequence_test_split",
            "source_manifest_sha256": checkpoint.get("source_manifest_sha256"),
            "selected_epoch": checkpoint.get("epoch", -1) + 1,
            "inference_precision": precision,
            "onnx_parity": ({"max_abs_px": parity["max_abs_px"],
                             "rmse_px": (parity["sum_squared_px"] / parity["checked_values"])**0.5,
                             "checked_values": parity["checked_values"],
                             "passed": parity["max_abs_px"] <= ONNX_PARITY_ATOL_PX,
                             "absolute_tolerance_px": ONNX_PARITY_ATOL_PX} if session else None),
            "rmse_px": {name: (error/count)**0.5 for name, error in errors.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--evaluation_dataset", help="Fresh independently generated physical sequences; all windows are test-only")
    parser.add_argument("--centroids", required=True, help="CSV with ref_cx,ref_cy in dataset order")
    parser.add_argument("--checkpoints", nargs="+", required=True)
    parser.add_argument("--onnx_models", nargs="+", help="One export per checkpoint; verify and score both runtimes")
    parser.add_argument("--output", required=True)
    parser.add_argument("--report_only", action="store_true",
                        help="Finish a diagnostic report while retaining failed parity flags; never approves deployment")
    args = parser.parse_args()
    centroids = pd.read_csv(args.centroids)[["ref_cx", "ref_cy"]].to_numpy()
    if args.onnx_models and len(args.onnx_models) != len(args.checkpoints):
        parser.error("Provide one ONNX model for each checkpoint, in the same order")
    onnx_paths = args.onnx_models or [None] * len(args.checkpoints)
    runs = [evaluate_checkpoint(p, args.dataset, centroids, onnx_path=exported, evaluation_dataset=args.evaluation_dataset)
            for p, exported in zip(args.checkpoints, onnx_paths)]
    if len(runs) < 3 or len({r["seed"] for r in runs}) != len(runs):
        raise ValueError("Report at least three independently trained seeds")
    if len({(r["dataset_sha256"], r["split_seed"]) for r in runs}) != 1:
        raise ValueError("All runs must use the same held-out sequences")
    if len({(r["source_commit"], r["source_manifest_sha256"]) for r in runs}) != 1:
        raise ValueError("All seeds must use the same training source")
    if len({r.get("evaluation_dataset_sha256") for r in runs}) != 1:
        raise ValueError("All seeds must use the same evaluation sequences")
    summary = {}
    for name in runs[0]["rmse_px"]:
        values = [r["rmse_px"][name] for r in runs]
        summary[name] = {"mean": float(np.mean(values)), "std": float(np.std(values, ddof=1))}
    parity_passed = all(run["onnx_parity"] is None or run["onnx_parity"]["passed"] for run in runs)
    baseline_comparisons = {name: summary["model"]["mean"] < summary[name]["mean"]
                            for name in ("spatial", "temporal_hold", "zero")}
    report = {"runs": runs, "masked_rmse_px": summary,
              "validation": {"onnx_parity_passed": parity_passed,
                             "model_beats_baseline_mean": baseline_comparisons,
                             "report_only": args.report_only,
                             "deployment_approved": False},
              "evaluation_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    if not parity_passed:
        message = "ONNX parity failed; complete metrics and measured differences were preserved in the report."
        if args.report_only:
            print("VALIDATION FAILED (diagnostic report only): " + message)
        else:
            raise SystemExit(message)


if __name__ == "__main__":
    main()
