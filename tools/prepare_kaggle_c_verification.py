"""Package Kaggle CPU checks of trained completion artifacts through the C API.

This notebook never trains or selects a model. It verifies the pinned training
snapshot and locked checkpoints before comparing C ring-buffer inference with
the precision-defined PyTorch deployment reference.
"""
import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
import zipfile

from prepare_kaggle_training import ROOT, code_cell


def prepare(output_dir, training_dir):
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    training_dir = Path(training_dir)
    receipt = json.loads((training_dir / "submission-receipt.json").read_text())
    manifest_sha = hashlib.sha256((training_dir / "source_manifest.json").read_bytes()).hexdigest()
    names = ["rippra/src/predictive_ao.c", "rippra/tests/test_completion_artifact.c",
             "rippra/include/rippra/predictive_ao.h", "rippra/include/rippra/slope_contract.h"]
    payload = io.BytesIO()
    with zipfile.ZipFile(payload, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name in names:
            archive.writestr(name, (ROOT / name).read_bytes())
    encoded = base64.b64encode(payload.getvalue()).decode()
    source = f'''
import base64, hashlib, io, json, os, subprocess, sys, urllib.request, zipfile
from pathlib import Path
import numpy as np
import torch
if not Path("/kaggle/working").is_dir() or not os.environ.get("KAGGLE_KERNEL_RUN_TYPE"):
    raise RuntimeError("Kaggle-only artifact verification")
torch.set_num_threads(2)
WORK = Path("/kaggle/working/ripra-c-verification")
WORK.mkdir(exist_ok=True)
matches = list(Path("/kaggle/input").rglob("locked-checkpoints-before-test.json"))
if len(matches) != 1:
    raise RuntimeError("Expected exactly one completed, locked training run")
previous = matches[0].parent
manifest_path = previous / "source_manifest.json"
assert hashlib.sha256(manifest_path.read_bytes()).hexdigest() == {manifest_sha!r}
manifest = json.loads(manifest_path.read_text())
SOURCE = WORK / "training-source"
SOURCE.mkdir(exist_ok=True)
bundle = previous / "source_snapshot.zip"
if bundle.is_file():
    assert hashlib.sha256(bundle.read_bytes()).hexdigest() == {receipt['source_bundle_sha256']!r}
    with zipfile.ZipFile(bundle) as archive:
        assert all((SOURCE / name).resolve().is_relative_to(SOURCE.resolve()) for name in archive.namelist())
        archive.extractall(SOURCE)
else:
    SOURCE = previous / "source_snapshot"
for name, digest in manifest["files"].items():
    assert hashlib.sha256((SOURCE/name).read_bytes()).hexdigest() == digest, name
report = json.loads((previous/"evaluation.json").read_text())
assert report["validation"]["onnx_parity_passed"]
for run in report["runs"]:
    assert run["rmse_px"]["onnx_model"] < run["rmse_px"]["spatial"]
sys.path.insert(0, str(SOURCE/"rippra/ml"))
from completion_models import load_completion_model, deployment_reference
C_SOURCE = WORK / "c-source"
C_SOURCE.mkdir(exist_ok=True)
with zipfile.ZipFile(io.BytesIO(base64.b64decode({encoded!r}))) as archive:
    archive.extractall(C_SOURCE)
sdk = WORK / "ort"
sdk.mkdir(exist_ok=True)
package = WORK / "onnxruntime.nupkg"
urllib.request.urlretrieve("https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime/1.22.0/microsoft.ml.onnxruntime.1.22.0.nupkg", package)
with zipfile.ZipFile(package) as archive:
    archive.extractall(sdk)
native = sdk / "runtimes/linux-x64/native"
library = native / "libonnxruntime.so"
for name in ("libonnxruntime.so.1", "libonnxruntime.so.1.22.0"):
    alias = native/name
    if not alias.exists():
        alias.symlink_to(library.name)
executable = WORK/"test_completion_artifact"
subprocess.run(["gcc", "-std=c11", "-O2", "-DRIPRA_ONNXRT",
    "-I"+str(C_SOURCE/"rippra/include"), "-I"+str(sdk/"build/native/include"),
    str(C_SOURCE/"rippra/src/predictive_ao.c"), str(C_SOURCE/"rippra/tests/test_completion_artifact.c"),
    "-L"+str(native), "-Wl,-rpath,"+str(native), "-lonnxruntime", "-lm", "-o", str(executable)], check=True)
data = np.load(previous/"fresh-test-physical.npz")
displacements, masks = data["displacements"], data["masks"]
results = []
for locked in json.loads(matches[0].read_text()):
    seed = locked["seed"]
    checkpoint_path = previous/f"seed-{{seed}}/best_sequence_complete_slopes.pt"
    assert hashlib.sha256(checkpoint_path.read_bytes()).hexdigest() == locked["checkpoint_sha256"]
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model = deployment_reference(load_completion_model(checkpoint))
    n, lookback = checkpoint["nspots"], checkpoint["lookback"]
    onnx_path = previous/f"seed-{{seed}}/slope_completion.onnx"
    for frame in (lookback, len(displacements)//2+lookback, len(displacements)-1):
        observed = displacements[frame-lookback:frame+1]*masks[frame-lookback:frame+1]
        inputs = np.concatenate((observed, masks[frame-lookback:frame+1]), axis=1).astype(np.float32)
        with torch.no_grad():
            expected = model(torch.from_numpy(inputs[None])).numpy().astype(np.float32)
        input_path = WORK/f"seed-{{seed}}-frame-{{frame}}-input.bin"
        expected_path = WORK/f"seed-{{seed}}-frame-{{frame}}-expected.bin"
        inputs.tofile(input_path)
        expected.tofile(expected_path)
        completed = subprocess.run([str(executable), str(onnx_path), str(input_path), str(expected_path), str(n)],
                                   text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        print(completed.stdout, flush=True)
        if completed.returncode:
            raise RuntimeError(f"C artifact validation failed: seed {{seed}}, frame {{frame}}")
        results.append({{"seed":seed,"frame":frame,"result":completed.stdout.strip(),
                        "model_sha256":hashlib.sha256(onnx_path.read_bytes()).hexdigest()}})
(WORK/"c-verification.json").write_text(json.dumps({{"training_ref":{receipt['ref']!r},
    "training_version":{receipt['version']!r},"training_manifest_sha256":{manifest_sha!r},
    "onnxruntime_version":"1.22.0","absolute_tolerance_px":1e-4,"training_executed":False,
    "checks":results}}, indent=2)+"\\n")
print("All nine trained-model C ring-buffer parity checks passed.")
'''
    compile(source, "kaggle-c-verification", "exec")
    notebook = {"cells":[{"cell_type":"markdown","metadata":{},
                         "source":"# Trained completion artifact: actual C inference verification\nKaggle CPU only; no training or model selection.\n"},
                        code_cell(source)],
                "metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"}},
                "nbformat":4,"nbformat_minor":5}
    for index, cell in enumerate(notebook["cells"]):
        cell["id"] = hashlib.sha256(f"{index}:{cell['source']}".encode()).hexdigest()[:12]
    path = output_dir/"ripra_c_verification.ipynb"
    path.write_text(json.dumps(notebook, indent=2)+"\n", encoding="utf-8")
    print(f"Prepared {path}; no training or inference was executed locally.")
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output_dir", type=Path, default=ROOT/"build-review/kaggle-c-verification")
    parser.add_argument("--training_dir", type=Path, default=ROOT/"build-review/kaggle-improved")
    args = parser.parse_args()
    prepare(args.output_dir, args.training_dir)
