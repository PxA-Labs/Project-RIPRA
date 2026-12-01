"""Prepare a Kaggle-only evaluation recovery notebook using existing kernel outputs.

The original training kernel and its version remain intact. This job contains
no training invocation and requests CPU inference on Kaggle, not on the PC.
"""
import argparse
import hashlib
import json
from pathlib import Path
import textwrap

from prepare_kaggle_training import ROOT, build_notebook, code_cell


def build_evaluation(output_dir, kernel_source, training_bundle_sha256=None, training_manifest_sha256=None):
    output_dir = Path(output_dir).resolve()
    training = json.loads(build_notebook(output_dir).read_text(encoding="utf-8"))
    setup = training["cells"][1]["source"]
    gpu_guard = ('if not torch.cuda.is_available():\n'
                 '    raise RuntimeError("Enable a Kaggle GPU accelerator before running this notebook. CPU training is disabled.")\n')
    if gpu_guard not in setup:
        raise ValueError("Unexpected notebook setup; GPU guard must be explicitly identified")
    setup = setup.replace(gpu_guard, "# Evaluation only: GPU and training are not requested.\n")
    setup = setup.replace('"gpu": torch.cuda.get_device_name(0)',
                          '"gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None')
    setup = setup.replace('/kaggle/working/ripra-review', '/kaggle/working/ripra-review-evaluation')
    recovery = '''
        INPUT = Path("/kaggle/input")
        candidates = list(INPUT.rglob("physical-masked.npz"))
        if not candidates:
            archives = list(INPUT.rglob("training-artifacts.zip"))
            if len(archives) == 1:
                restored = WORK / "preserved-training"
                restored.mkdir(exist_ok=True)
                with zipfile.ZipFile(archives[0]) as archive:
                    for member in archive.infolist():
                        if not (restored / member.filename).resolve().is_relative_to(restored.resolve()):
                            raise RuntimeError("Unsafe preserved artifact archive path")
                    archive.extractall(restored)
                candidates = list(restored.rglob("physical-masked.npz"))
        if len(candidates) != 1:
            raise RuntimeError(f"Expected one pinned training dataset; found {len(candidates)}")
        previous = candidates[0].parent
        manifest_path = previous / "source_manifest.json"
        if EXPECTED_TRAINING_MANIFEST and hashlib.sha256(manifest_path.read_bytes()).hexdigest() != EXPECTED_TRAINING_MANIFEST:
            raise RuntimeError("Training source manifest differs from the pinned original")
        if (previous / "artifact_hashes.json").is_file():
            for name, expected in json.loads((previous / "artifact_hashes.json").read_text()).items():
                path = previous / name
                if name == "source_snapshot.zip" and not path.is_file() and EXPECTED_TRAINING_MANIFEST:
                    # Kaggle recursively expands ZIP dataset uploads. Verify the
                    # original source contents against the pinned manifest instead.
                    source_files = json.loads(manifest_path.read_text())["files"]
                    for relative, digest in source_files.items():
                        expanded = previous / "source_snapshot" / relative
                        if not expanded.is_file() or hashlib.sha256(expanded.read_bytes()).hexdigest() != digest:
                            raise RuntimeError(f"Expanded training source changed: {relative}")
                    continue
                if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                    raise RuntimeError(f"Preserved training artifact changed: {name}")
        if EXPECTED_TRAINING_BUNDLE:
            archive = previous / "source_snapshot.zip"
            if archive.is_file():
                if hashlib.sha256(archive.read_bytes()).hexdigest() != EXPECTED_TRAINING_BUNDLE:
                    raise RuntimeError("Mounted training outputs differ from the pinned source snapshot")
            elif not EXPECTED_TRAINING_MANIFEST:
                raise RuntimeError("Expanded source archives require a pinned manifest hash")
        dataset_path = previous / "physical-masked.npz"
        centroid_path = previous / "reference_centroids_c.csv"
        checkpoints = [previous / f"seed-{seed}" / "best_sequence_complete_slopes.pt" for seed in (42, 43, 44)]
        exports = [path.parent / "slope_completion_lstm.onnx" for path in checkpoints]
        for path in [centroid_path, *checkpoints, *exports, previous / "source_manifest.json"]:
            if not path.is_file():
                raise FileNotFoundError(f"Training artifact is missing: {path}")
        original_manifest = json.loads((previous / "source_manifest.json").read_text())
        original_manifest_sha256 = hashlib.sha256((previous / "source_manifest.json").read_bytes()).hexdigest()
        for relative in ("rippra/ml/train_sequence.py", "rippra/ml/sequence_models.py",
                         "rippra/ml/slope_contract.py", "rippra/include/rippra/slope_contract.h",
                         "rippra/tools/generate_dataset.py"):
            if hashlib.sha256((SOURCE / relative).read_bytes()).hexdigest() != original_manifest["files"][relative]:
                raise RuntimeError(f"Training-critical source changed during evaluation recovery: {relative}")
        for seed, path in zip((42, 43, 44), checkpoints):
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            assert checkpoint["seed"] == seed
            assert checkpoint["epochs_requested"] == 50
            assert checkpoint["source_manifest_sha256"] == original_manifest_sha256
        origin = {"training_kernel": KERNEL_SOURCE, "training_manifest_sha256": original_manifest_sha256,
                  "training_executed": False, "evaluation_device": "Kaggle CPU",
                  "checkpoint_sha256": {path.parent.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in checkpoints}}
        (ARTIFACTS / "input-origin.json").write_text(json.dumps(origin, indent=2) + "\\n")
        RIPPRA = SOURCE / "rippra"
        run([sys.executable, "ml/test_slope_completion.py"], cwd=RIPPRA,
            log=ARTIFACTS / "regression-tests.log")
        run([sys.executable, "ml/evaluate_slope_completion.py", "--dataset", dataset_path,
             "--centroids", centroid_path, "--checkpoints", *checkpoints,
             "--onnx_models", *exports, "--output", ARTIFACTS / "evaluation.json", "--report_only"],
            cwd=RIPPRA, log=ARTIFACTS / "evaluation.log")
        report = json.loads((ARTIFACTS / "evaluation.json").read_text())
        print("Held-out masked RMSE in pixels, mean +/- sample standard deviation:")
        for name, score in report["masked_rmse_px"].items():
            print(f"{name}: {score['mean']:.6f} +/- {score['std']:.6f}")
        for result in report["runs"]:
            print("Seed", result["seed"], "ONNX parity:", result["onnx_parity"])
        print("Validation outcome:", json.dumps(report["validation"], indent=2))
        print("Recovered evaluation completed without retraining any model.")
    '''
    cells = [
        {"cell_type": "markdown", "metadata": {}, "source":
         "# RIPRA evaluation recovery\n\nReuses the pinned original training run's "
         "three completed 50-epoch checkpoints, exports, and held-out physical dataset. "
         "No model is retrained. All inference runs on Kaggle CPU. "
         "The original training outputs remain unchanged. Numerical validation failures "
         "are recorded explicitly; completion of this diagnostic notebook is not model validation or deployment approval.\n"},
        code_cell(setup),
        code_cell(f"KERNEL_SOURCE = {kernel_source!r}\nEXPECTED_TRAINING_BUNDLE = {training_bundle_sha256!r}\nEXPECTED_TRAINING_MANIFEST = {training_manifest_sha256!r}\n" + textwrap.dedent(recovery)),
    ]
    for index, cell in enumerate(cells):
        cell["id"] = hashlib.sha256(f"{index}:{cell['source']}".encode()).hexdigest()[:12]
        if cell["cell_type"] == "code":
            compile(cell["source"], f"recovery-cell-{index}", "exec")
    training["cells"] = cells
    notebook = output_dir / "ripra_evaluation_recovery.ipynb"
    notebook.write_text(json.dumps(training, indent=2) + "\n", encoding="utf-8")
    (output_dir / "required-kernel-source.json").write_text(json.dumps({"kernel_sources": [kernel_source]}, indent=2) + "\n")
    print(f"Prepared {notebook}\nNo training or evaluation was executed.")
    return notebook


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kernel_source", required=True, help="Pinned owner/kernel/version")
    parser.add_argument("--training_bundle_sha256", help="Content pin when Kaggle input metadata requires an unversioned kernel slug")
    parser.add_argument("--training_manifest_sha256", help="Content pin for Kaggle's recursively expanded source ZIPs")
    parser.add_argument("--output_dir", type=Path, default=ROOT / "build-review/kaggle-evaluation")
    args = parser.parse_args()
    build_evaluation(args.output_dir, args.kernel_source, args.training_bundle_sha256, args.training_manifest_sha256)
