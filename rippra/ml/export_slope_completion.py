"""Export only a reproducible slope-completion checkpoint, with C metadata."""
import argparse
from pathlib import Path
import onnx
import torch
from completion_models import load_completion_model, deployment_reference, INFERENCE_PRECISION
from slope_contract import SLOPE_HISTORY, SLOPE_LAYOUT, SLOPE_CONTRACT_VERSION


def export_checkpoint(checkpoint_path, output_path):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint["lookback"] != SLOPE_HISTORY:
        raise ValueError("Checkpoint history differs from the C deployment contract")
    n = checkpoint["nspots"]
    if not 0 < n <= 512:
        raise ValueError("Unsupported spot count")
    model = deployment_reference(load_completion_model(checkpoint))
    torch.onnx.export(model, torch.zeros(1, SLOPE_HISTORY+1, 4*n), output_path,
                      input_names=["input"], output_names=["output"],
                      dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
                      opset_version=17, dynamo=False)
    artifact = onnx.load(output_path)
    onnx.helper.set_model_props(artifact, {
        "rippra.slope_contract": f"{SLOPE_CONTRACT_VERSION}:{SLOPE_HISTORY}:{n}:{SLOPE_LAYOUT}",
        "rippra.seed": str(checkpoint["seed"]),
        "rippra.dataset_sha256": checkpoint["dataset_sha256"],
        "rippra.split_seed": str(checkpoint["split_seed"]),
        "rippra.source_commit": checkpoint["source_commit"],
        "rippra.source_manifest_sha256": checkpoint.get("source_manifest_sha256") or "unavailable",
        "rippra.script": checkpoint.get("training_script", "rippra/ml/train_sequence.py"),
        "rippra.architecture": checkpoint.get("architecture", "slope_lstm"),
        "rippra.inference_precision": INFERENCE_PRECISION,
    })
    onnx.checker.check_model(artifact)
    onnx.save(artifact, output_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    export_checkpoint(args.checkpoint, args.output)
