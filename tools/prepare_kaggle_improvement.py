"""Package GPU training and a fresh, locked final test; never train locally."""
import argparse
import hashlib
import json
from pathlib import Path
from prepare_kaggle_training import ROOT, build_notebook, code_cell

TRAINING_DATA_SHA256 = "b927f2efbe8cfa14c593cec8ef20030805bf765da75a93226e31a3204b799e25"


def prepare(output_dir):
    output_dir=Path(output_dir).resolve()
    source=build_notebook(output_dir,experiment_overrides={
        "architecture":"spatial_residual_mlp","batch_size":256,"hidden_dim":256,
        "training_data_sha256":TRAINING_DATA_SHA256,"fresh_test_generator_seed":20261201,
        "fresh_test_samples":20000,"validation_gate_ratio":0.98,"onnx_parity_atol_px":1e-4})
    notebook=json.loads(source.read_text(encoding="utf-8"))
    setup=notebook["cells"][1]["source"].replace('/kaggle/working/ripra-review','/kaggle/working/ripra-improved')
    cells=[{"cell_type":"markdown","metadata":{},"source":
            "# Normalized spatial-residual completion\n\n"
            "Kaggle GPU only. Fit normalization on training sequences only. "
            "Train seeds 42,43,44 for 50 epochs; retain only best-validation checkpoints. "
            "The old test split is excluded. Before touching the final test, every seed must "
            "improve validation RMSE over spatial interpolation by at least 2%. "
            "Then generate 20 independent physical sequences with seed 20261201. "
            "Final inference uses a defined float64 core with float32 C-compatible I/O, "
            "and an absolute ONNX/PyTorch parity bound of 0.0001 pixels. "
            "No diagnostic-only flag, no preclaimed accuracy, no model deployment.\n"},
           code_cell(setup),code_cell('''
        candidates=list(Path("/kaggle/input").rglob("physical-masked.npz"))
        if len(candidates)!=1:
            raise RuntimeError("Expected exactly one preserved training dataset")
        dataset_path=candidates[0]
        experiment=manifest["experiment"]
        assert hashlib.sha256(dataset_path.read_bytes()).hexdigest()==experiment["training_data_sha256"]
        original=dataset_path.parent
        origin=json.loads((original/"runtime.json").read_text())
        assert origin["experiment"]["generator_seed"]==42
        RIPPRA=SOURCE/"rippra"
        (RIPPRA/"results").mkdir(exist_ok=True)
        centroid_path=RIPPRA/"results/reference_centroids_c.csv"
        centroid_path.write_bytes((original/"reference_centroids_c.csv").read_bytes())
        (ARTIFACTS/"reference_centroids_c.csv").write_bytes(centroid_path.read_bytes())
        run([sys.executable,"ml/test_slope_completion.py"],cwd=RIPPRA,log=ARTIFACTS/"regressions.log")
        run([sys.executable,"tests/test_split_leakage.py"],cwd=RIPPRA,log=ARTIFACTS/"leakage.log")
    '''),code_cell('''
        checkpoints=[]
        exports=[]
        locked=[]
        for seed in experiment["seeds"]:
            directory=ARTIFACTS/f"seed-{seed}"
            directory.mkdir(exist_ok=True)
            run([sys.executable,"ml/train_spatial_completion.py","--dataset",dataset_path,
                 "--out_dir",directory,"--source_manifest",SOURCE/"source_manifest.json",
                 "--training_generator_seed",42,"--seed",seed,"--split_seed",42,
                 "--epochs",50,"--batch_size",experiment["batch_size"],"--hidden_dim",experiment["hidden_dim"]],
                cwd=RIPPRA,log=directory/"training.log")
            checkpoint=directory/"best_sequence_complete_slopes.pt"
            fitted=torch.load(checkpoint,map_location="cpu",weights_only=True)
            metrics=fitted["validation_metrics"]
            if not metrics["model_rmse_px"] < experiment["validation_gate_ratio"]*metrics["spatial_rmse_px"]:
                raise RuntimeError("Candidate failed validation; final test remains unopened")
            assert set(fitted["normalization_fit_sequence_ids"])==set(fitted["train_sequence_ids"])
            assert set(fitted["train_sequence_ids"]).isdisjoint(fitted["validation_sequence_ids"])
            checkpoints.append(checkpoint)
            locked.append({"seed":seed,"checkpoint_sha256":hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                           "validation_metrics":metrics,"selected_epoch":fitted["epoch"]+1})
            export=directory/"slope_completion.onnx"
            run([sys.executable,"ml/export_slope_completion.py","--checkpoint",checkpoint,"--output",export],
                cwd=RIPPRA,log=directory/"export.log")
            exports.append(export)
        (ARTIFACTS/"locked-checkpoints-before-test.json").write_text(json.dumps(locked,indent=2)+"\\n")
        print("All checkpoints locked using validation only. Final test has not been generated.")
    '''),code_cell('''
        final_test=ARTIFACTS/"fresh-test-physical.npz"
        run([sys.executable,"tools/generate_dataset.py","--samples",experiment["fresh_test_samples"],
             "--seed",experiment["fresh_test_generator_seed"],"--masking","mixed","--mask_hold_frames",10,
             "--out",final_test],cwd=RIPPRA,log=ARTIFACTS/"fresh-test-generation.log")
        (ARTIFACTS/"fresh-test-sha256.txt").write_text(hashlib.sha256(final_test.read_bytes()).hexdigest()+"\\n")
        run([sys.executable,"ml/evaluate_slope_completion.py","--dataset",dataset_path,
             "--evaluation_dataset",final_test,"--centroids",centroid_path,
             "--checkpoints",*checkpoints,"--onnx_models",*exports,"--output",ARTIFACTS/"evaluation.json"],
            cwd=RIPPRA,log=ARTIFACTS/"evaluation.log")
        report=json.loads((ARTIFACTS/"evaluation.json").read_text())
        for result in report["runs"]:
            assert result["onnx_parity"]["passed"],result
            assert result["rmse_px"]["onnx_model"]<result["rmse_px"]["spatial"],"Spatial baseline still wins"
        print("FINAL INDEPENDENT TEST:",json.dumps(report["masked_rmse_px"],indent=2))
        print("All three seeds beat spatial interpolation and pass strict ONNX parity.")
    ''')]
    for index,cell in enumerate(cells):
        cell["id"]=hashlib.sha256(f"{index}:{cell['source']}".encode()).hexdigest()[:12]
        if cell["cell_type"]=="code":
            compile(cell["source"],f"improvement-cell-{index}","exec")
    notebook["cells"]=cells
    output=output_dir/"ripra_improved_completion.ipynb"
    output.write_text(json.dumps(notebook,indent=2)+'\n',encoding='utf-8')
    print(f"Prepared {output}; no training was executed locally.")
    return output


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output_dir",type=Path,default=ROOT/"build-review/kaggle-improved")
    prepare(parser.parse_args().output_dir)
