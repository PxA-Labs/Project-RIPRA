"""Build an uploadable Kaggle notebook from an explicit, credential-free source snapshot.

This command packages files only. Training is guarded inside the notebook and
cannot run outside a Kaggle session with a CUDA GPU. Generated jobs stay ignored.
"""
import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
import subprocess
import textwrap
import zipfile


ROOT = Path(__file__).resolve().parents[1]
SOURCE_FILES = [
    "LICENSE", "rippra/config/system.conf",
    "rippra/ml/synthetic_shwfs.py", "rippra/tools/generate_dataset.py",
    "rippra/ml/train_sequence.py", "rippra/ml/sequence_models.py",
    "rippra/ml/completion_models.py",
    "rippra/ml/train_spatial_completion.py",
    "rippra/ml/slope_contract.py", "rippra/ml/evaluate_slope_completion.py",
    "rippra/ml/export_slope_completion.py", "rippra/ml/test_slope_completion.py",
    "rippra/tests/test_split_leakage.py", "rippra/tests/test_centroid.c",
    "rippra/src/centroid.c", "rippra/src/io.c", "rippra/src/la.c",
    "rippra/src/simd.c", "rippra/src/simd_avx2.c",
]


def code_cell(source):
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": textwrap.dedent(source).strip() + "\n"}


def build_notebook(output_dir, samples=100000, epochs=50, seeds=(42, 43, 44), experiment_overrides=None):
    if samples < 10000 or samples % 1000:
        raise ValueError("Use at least ten complete 1000-frame physical sequences")
    if epochs < 1 or len(seeds) < 3 or len(set(seeds)) != len(seeds):
        raise ValueError("Positive epochs and at least three distinct seeds are required")
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    names = sorted(set(SOURCE_FILES + [str(p.relative_to(ROOT)).replace("\\", "/")
                                     for p in (ROOT / "rippra/include/rippra").glob("*.h")]))
    files = {name: (ROOT / name).read_bytes() for name in names}
    manifest = {
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "includes_working_tree_changes": bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT)),
        "files": {name: hashlib.sha256(data).hexdigest() for name, data in files.items()},
        "experiment": {"samples": samples, "epochs": epochs, "seeds": list(seeds),
                       "split_seed": 42, "generator_seed": 42, "masking": "mixed", "mask_hold_frames": 10},
    }
    manifest["experiment"].update(experiment_overrides or {})
    files["source_manifest.json"] = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, data in files.items():
            info = zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, data)
    payload = buffer.getvalue()
    digest = hashlib.sha256(payload).hexdigest()
    encoded = base64.b64encode(payload).decode()
    setup = f'''
import base64, hashlib, importlib.util, io, json, os, platform, subprocess, sys, zipfile
from pathlib import Path
import torch
if not Path("/kaggle/working").is_dir() or not os.environ.get("KAGGLE_KERNEL_RUN_TYPE"):
    raise RuntimeError("Kaggle-only experiment: refusing to run on a local PC.")
if not torch.cuda.is_available():
    raise RuntimeError("Enable a Kaggle GPU accelerator before running this notebook. CPU training is disabled.")
os.environ["PYTHONUNBUFFERED"] = "1"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
torch.set_num_threads(2)
for module in ("numpy", "pandas", "scipy", "onnx", "onnxruntime"):
    if importlib.util.find_spec(module) is None:
        subprocess.run([sys.executable, "-m", "pip", "install", module], check=True)
WORK = Path("/kaggle/working/ripra-review")
SOURCE = WORK / "source"
ARTIFACTS = WORK / "artifacts"
SOURCE.mkdir(parents=True, exist_ok=True)
ARTIFACTS.mkdir(parents=True, exist_ok=True)
payload = base64.b64decode({encoded!r})
assert hashlib.sha256(payload).hexdigest() == {digest!r}, "Source bundle integrity failure"
with zipfile.ZipFile(io.BytesIO(payload)) as archive:
    for member in archive.infolist():
        destination = (SOURCE / member.filename).resolve()
        if not destination.is_relative_to(SOURCE.resolve()):
            raise RuntimeError("Unsafe archive path")
    archive.extractall(SOURCE)
manifest = json.loads((SOURCE / "source_manifest.json").read_text())
for name, expected in manifest["files"].items():
    assert hashlib.sha256((SOURCE / name).read_bytes()).hexdigest() == expected, name
(ARTIFACTS / "source_manifest.json").write_bytes((SOURCE / "source_manifest.json").read_bytes())
(ARTIFACTS / "source_snapshot.zip").write_bytes(payload)
runtime = {{"python": sys.version, "platform": platform.platform(), "torch": torch.__version__,
           "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0),
           "experiment": manifest["experiment"], "bundle_sha256": {digest!r}}}
(ARTIFACTS / "runtime.json").write_text(json.dumps(runtime, indent=2) + "\\n")
(ARTIFACTS / "requirements-resolved.txt").write_text(subprocess.check_output(
    [sys.executable, "-m", "pip", "freeze"], text=True))
print(json.dumps(runtime, indent=2))
def run(arguments, cwd=None, log=None):
    command = [str(value) for value in arguments]
    print("RUN:", " ".join(command), flush=True)
    process = subprocess.Popen(command, cwd=cwd, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, bufsize=1)
    stream = open(log, "w", encoding="utf-8") if log else None
    try:
        for line in process.stdout:
            print(line, end="", flush=True)
            if stream:
                stream.write(line)
                stream.flush()
        if process.wait():
            raise RuntimeError(f"Command failed: {{command}}")
    finally:
        if stream:
            stream.close()
'''
    cells = [
        {"cell_type": "markdown", "metadata": {}, "source":
         "# RIPRA physical-sequence completion review experiment\n\n"
         "Keep this notebook private. Select a Kaggle GPU accelerator, then Run All. "
         "If a package is missing, enable internet for its installation. "
         "No API token, private dataset, remote clone, or local training is used.\n\n"
         "The source is embedded and hashed. Production C calibration supplies centroid coordinates. "
         "Train/validation/test use disjoint sequences with the same split for every seed. "
         "Checkpoints are selected by validation loss. Test data never selects a checkpoint or seed. "
         "The final JSON reports masked RMSE mean and sample standard deviation for the model, "
         "centroid-distance spatial interpolation, temporal hold, and zero predictor. "
         "A 50-epoch limit is an experiment setting, not a claim of accuracy.\n"},
        code_cell(setup),
        code_cell('''
            # Calibrate the physical spot geometry using the production C implementation.
            RIPPRA = SOURCE / "rippra"
            (RIPPRA / "results").mkdir(exist_ok=True)
            (RIPPRA / "build").mkdir(exist_ok=True)
            run([sys.executable, "ml/synthetic_shwfs.py"], cwd=RIPPRA,
                log=ARTIFACTS / "synthetic-frames.log")
            run(["gcc", "-std=gnu11", "-O2", "-mavx2", "-mfma", "-Iinclude", "-c",
                 "src/simd_avx2.c", "-o", "build/simd_avx2.o"], cwd=RIPPRA)
            run(["gcc", "-std=gnu11", "-O2", "-fopenmp", "-Iinclude", "src/centroid.c",
                 "src/io.c", "src/la.c", "src/simd.c", "build/simd_avx2.o",
                 "tests/test_centroid.c", "-lm", "-o", "build/test_centroid"], cwd=RIPPRA)
            run([RIPPRA / "build/test_centroid"], cwd=RIPPRA, log=ARTIFACTS / "calibration.log")
            import pandas as pd
            centroid_path = RIPPRA / "results/reference_centroids_c.csv"
            centroids = pd.read_csv(centroid_path)
            assert {"ref_cx", "ref_cy"}.issubset(centroids.columns)
            assert len(centroids) > 0
            (ARTIFACTS / "reference_centroids_c.csv").write_bytes(centroid_path.read_bytes())
            run([sys.executable, "ml/test_slope_completion.py"], cwd=RIPPRA,
                log=ARTIFACTS / "regression-tests.log")
            run([sys.executable, "tests/test_split_leakage.py"], cwd=RIPPRA,
                log=ARTIFACTS / "leakage-tests.log")
        '''),
        code_cell('''
            # Generate physical data once; all seeds use these identical held-out sequences.
            experiment = manifest["experiment"]
            dataset_path = ARTIFACTS / "physical-masked.npz"
            run([sys.executable, "tools/generate_dataset.py", "--samples", experiment["samples"],
                 "--seed", experiment["generator_seed"], "--masking", experiment["masking"],
                 "--mask_hold_frames", experiment["mask_hold_frames"], "--out", dataset_path],
                cwd=RIPPRA, log=ARTIFACTS / "dataset-generation.log")
            import numpy as np
            with np.load(dataset_path) as dataset:
                assert dataset["displacements"].shape[0] == experiment["samples"]
                assert (dataset["masks"] == 0).any()
            print("Physical dataset SHA-256:", hashlib.sha256(dataset_path.read_bytes()).hexdigest())
        '''),
        code_cell('''
            # GPU training runs sequentially so each seed has a clean process and checkpoint directory.
            checkpoints = []
            for seed in experiment["seeds"]:
                directory = ARTIFACTS / f"seed-{seed}"
                directory.mkdir(exist_ok=True)
                run([sys.executable, "ml/train_sequence.py", "--task", "complete_slopes",
                     "--epochs", experiment["epochs"], "--batch_size", 128,
                     "--seed", seed, "--split_seed", experiment["split_seed"],
                     "--require_cuda", "--source_manifest", SOURCE / "source_manifest.json",
                     "--dataset", dataset_path, "--out_dir", directory],
                    cwd=RIPPRA, log=directory / "training.log")
                checkpoints.append(directory / "best_sequence_complete_slopes.pt")
            # Select the deployment seed using validation alone, before inspecting test metrics.
            selection = min(checkpoints, key=lambda path: torch.load(
                path, map_location="cpu", weights_only=True)["val_loss"])
            (ARTIFACTS / "validation-selected-checkpoint.txt").write_text(str(selection) + "\\n")
        '''),
        code_cell('''
            for checkpoint in checkpoints:
                run([sys.executable, "ml/export_slope_completion.py", "--checkpoint", checkpoint,
                     "--output", checkpoint.parent / "slope_completion_lstm.onnx"], cwd=RIPPRA,
                    log=checkpoint.parent / "onnx-export.log")
            exports = [checkpoint.parent / "slope_completion_lstm.onnx" for checkpoint in checkpoints]
            run([sys.executable, "ml/evaluate_slope_completion.py", "--dataset", dataset_path,
                 "--centroids", centroid_path, "--checkpoints", *checkpoints,
                 "--onnx_models", *exports, "--output", ARTIFACTS / "evaluation.json"],
                cwd=RIPPRA, log=ARTIFACTS / "evaluation.log")
            report = json.loads((ARTIFACTS / "evaluation.json").read_text())
            print("Held-out masked RMSE in pixels, mean +/- sample standard deviation:")
            for name, score in report["masked_rmse_px"].items():
                print(f"{name}: {score['mean']:.6f} +/- {score['std']:.6f}")
            print("Validation-selected model:", selection.parent.name)
            print("Preserve the entire artifacts directory with the notebook version as a review artifact.")
        '''),
    ]
    for index, cell in enumerate(cells):
        cell["id"] = hashlib.sha256(f"{index}:{cell['source']}".encode()).hexdigest()[:12]
    notebook = {"cells": cells, "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    output = output_dir / "ripra_review_training.ipynb"
    output.write_text(json.dumps(notebook, indent=2) + "\n", encoding="utf-8")
    (output_dir / "source_snapshot.zip").write_bytes(payload)
    (output_dir / "source_manifest.json").write_bytes(files["source_manifest.json"])
    for cell in cells:
        if cell["cell_type"] == "code":
            compile(cell["source"], str(output), "exec")
    print(f"Prepared {output}\nBundle SHA-256: {digest}\nNo training was executed.")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output_dir", type=Path, default=ROOT / "build-review/kaggle-training")
    parser.add_argument("--samples", type=int, default=100000)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    args = parser.parse_args()
    build_notebook(args.output_dir, args.samples, args.epochs, args.seeds)
