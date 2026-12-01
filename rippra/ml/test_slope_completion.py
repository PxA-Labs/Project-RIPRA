"""Regression tests for production windowing, splitting, losses and baselines."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
from train_sequence import SHSequenceDataset, masked_slope_loss
from evaluate_slope_completion import baselines
from slope_contract import SLOPE_HISTORY


class CompletionTests(unittest.TestCase):
    def test_spatial_model_starts_at_baseline_and_preserves_measurements(self):
        from completion_models import SpatialResidualCompletion
        positions=np.array([[0,0],[100,0],[1,0],[2,0]],dtype=float)
        model=SpatialResidualCompletion(positions,100.0,hidden_dim=16).eval()
        x=torch.zeros(2,SLOPE_HISTORY+1,16)
        x[0,-1]=torch.tensor([0,70,30,20,0,7,3,2,0,1,1,1,0,1,1,1])
        expected=baselines(x.numpy(),positions)["spatial"]
        with torch.no_grad():
            actual=model(x).numpy()
        np.testing.assert_array_equal(actual,expected)
        np.testing.assert_array_equal(actual[1],np.zeros(8))
        mask=x[:,-1,8:].numpy()>0.5
        np.testing.assert_array_equal(actual[mask],x[:,-1,:8].numpy()[mask])

    def test_precision_defined_exports_keep_strict_bound_for_large_slopes(self):
        import onnxruntime as ort
        from completion_models import SpatialResidualCompletion,StableLSTMInference,deployment_reference
        from sequence_models import SlopeCompletionLSTM
        torch.manual_seed(19)
        positions=np.array([[0,0],[1,0],[0,1],[1,1]],dtype=float)
        spatial=SpatialResidualCompletion(positions,100.0,hidden_dim=16).eval()
        legacy=SlopeCompletionLSTM(nspots=4,hidden_dim=128,num_layers=2).eval()
        # Exercise nonzero corrections and large output scales without fitting weights.
        with torch.no_grad():
            spatial.correction.weight.copy_(torch.randn_like(spatial.correction.weight))
            legacy.fc[0].weight.mul_(100)
        x=torch.randn(3,SLOPE_HISTORY+1,16)*250
        x[:,:,8:]=(torch.rand(3,SLOPE_HISTORY+1,8)>0.5).float()
        x[:,:,:8]*=x[:,:,8:]
        with torch.no_grad():
            expected_legacy=legacy.double()(x.double()).float().numpy()
            unrolled=StableLSTMInference(legacy)(x).numpy()
        np.testing.assert_allclose(unrolled,expected_legacy,atol=1e-5,rtol=0)
        with tempfile.TemporaryDirectory() as directory:
            for index,base in enumerate((spatial,legacy)):
                reference=deployment_reference(base)
                path=str(Path(directory)/f"precision-{index}.onnx")
                torch.onnx.export(reference,x[:1],path,input_names=["input"],output_names=["output"],
                                  dynamic_axes={"input":{0:"batch"},"output":{0:"batch"}},opset_version=17,dynamo=False)
                session=ort.InferenceSession(path,providers=["CPUExecutionProvider"])
                with torch.no_grad():
                    expected=reference(x).numpy()
                actual=session.run(None,{"input":x.numpy()})[0]
                np.testing.assert_allclose(actual,expected,atol=1e-4,rtol=0)
                self.assertEqual(actual.dtype,np.float32)

    def test_cli_preserves_failed_validation_in_diagnostic_reports(self):
        import contextlib
        import io
        import json
        from unittest.mock import patch
        from evaluate_slope_completion import main
        with tempfile.TemporaryDirectory() as directory:
            centroids = Path(directory) / "centroids.csv"
            centroids.write_text("ref_cx,ref_cy\n0,0\n")
            output = Path(directory) / "evaluation.json"
            arguments = ["evaluate", "--dataset", "source.npz", "--centroids", str(centroids),
                         "--checkpoints", "1", "2", "3", "--output", str(output)]
            def failed_parity_run(path, *args, **kwargs):
                return {"seed": int(path), "split_seed": 42, "dataset_sha256": "test",
                        "source_commit": "test", "source_manifest_sha256": "test",
                        "onnx_parity": {"passed": False},
                        "rmse_px": {"model": 2.0, "onnx_model": 2.0, "spatial": 1.0,
                                    "temporal_hold": 3.0, "zero": 4.0}}
            with patch("evaluate_slope_completion.evaluate_checkpoint", side_effect=failed_parity_run), contextlib.redirect_stdout(io.StringIO()):
                with patch("sys.argv", arguments), self.assertRaises(SystemExit):
                    main()
                self.assertFalse(json.loads(output.read_text())["validation"]["onnx_parity_passed"])
                with patch("sys.argv", arguments + ["--report_only"]):
                    main()
                report = json.loads(output.read_text())
                self.assertFalse(report["validation"]["onnx_parity_passed"])
                self.assertFalse(report["validation"]["deployment_approved"])
                self.assertFalse(report["validation"]["model_beats_baseline_mean"]["spatial"])

    def test_runtime_parity_handles_near_zero_float32_roundoff(self):
        from evaluate_slope_completion import compare_runtime_predictions
        reference = np.array([[0.04194, 117.82677]], dtype=np.float32)
        exported = np.array([[0.04213455, 117.826775]], dtype=np.float32)
        # The original failure must still fail at the restored strict bound.
        with self.assertRaisesRegex(ValueError, "absolute bound"):
            compare_runtime_predictions(exported, reference)
        result = compare_runtime_predictions(reference + 1e-5, reference)
        self.assertLess(result["max_abs_px"], 1e-4)
        with self.assertRaisesRegex(ValueError, "absolute bound"):
            compare_runtime_predictions(exported + 0.01, reference)
        diagnostics = compare_runtime_predictions(exported + 0.01, reference, strict=False)
        self.assertFalse(diagnostics["passed"])
        with self.assertRaisesRegex(ValueError, "shape"):
            compare_runtime_predictions(exported[0], reference)
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            compare_runtime_predictions(np.full_like(exported, np.nan), reference)

    def make_dataset(self, directory, sequences=5):
        path = Path(directory) / "dataset.npz"
        frames, n = sequences * 20, 4
        clean = np.arange(frames * 2*n, dtype=np.float32).reshape(frames, 2*n)
        masks = np.ones_like(clean)
        masks[::2, [1, 5]] = 0
        np.savez(path, displacements=clean, masks=masks,
                 coefficients=np.zeros((frames, 20)), D_r0=np.ones(frames), sequence_length=20)
        return path, clean, masks

    def test_production_window_and_mask_layout(self):
        with tempfile.TemporaryDirectory() as directory:
            path, clean, masks = self.make_dataset(directory)
            dataset = SHSequenceDataset(path, lookback=SLOPE_HISTORY, task="complete_slopes")
            inputs, target = dataset[0]
            self.assertEqual(tuple(inputs.shape), (SLOPE_HISTORY+1, 16))
            np.testing.assert_array_equal(inputs[:, :8], clean[:SLOPE_HISTORY+1] * masks[:SLOPE_HISTORY+1])
            np.testing.assert_array_equal(inputs[:, 8:], masks[:SLOPE_HISTORY+1])
            np.testing.assert_array_equal(target[:8], clean[SLOPE_HISTORY])
            np.testing.assert_array_equal(target[8:], masks[SLOPE_HISTORY])
            for (x, y), sid in zip(dataset.samples, dataset.sequence_ids):
                self.assertGreaterEqual(y[0], sid*20*8)
                self.assertLess(y[0], (sid+1)*20*8)

    def test_production_sequence_splits(self):
        with tempfile.TemporaryDirectory() as directory:
            path, _, _ = self.make_dataset(directory)
            dataset = SHSequenceDataset(path, task="complete_slopes")
            splits = dataset.split_by_sequence(dataset)
            sets = [{dataset.sequence_ids[i] for i in part.indices} for part in splits]
            self.assertTrue(all(sets))
            for i in range(3):
                for j in range(i):
                    self.assertTrue(sets[i].isdisjoint(sets[j]))
            self.assertEqual(sum(map(len, splits)), len(dataset))

    def test_tiny_splits_remain_empty_without_reuse(self):
        with tempfile.TemporaryDirectory() as directory:
            for sequences in (1, 2):
                path, _, _ = self.make_dataset(directory, sequences)
                dataset = SHSequenceDataset(path, task="complete_slopes")
                splits = dataset.split_by_sequence(dataset)
                self.assertEqual(len(splits[2]), 0)
                self.assertTrue(set(splits[0].indices).isdisjoint(splits[1].indices))

    def test_actual_masked_loss_gradient(self):
        pred = torch.ones((1, 8), requires_grad=True)
        mask = torch.tensor([[1, 0, 1, 0, 1, 0, 1, 0]])
        target = torch.cat([torch.zeros((1, 8)), mask], dim=1)
        loss, _, _ = masked_slope_loss(pred, target, lambda_zern=0, lambda_tem=0)
        loss.backward()
        self.assertTrue(torch.all(pred.grad[mask.bool()] == 0))
        self.assertTrue(torch.all(pred.grad[~mask.bool()] != 0))

    def test_spatial_baseline_uses_geometry_and_axis(self):
        # Spot 2 is nearest to spot 0 by position, while array neighbour 1 is far.
        x = np.zeros((1, 2, 12), dtype=np.float32)
        x[0, -1] = [0, 7, 3, 0, 70, 30, 0, 1, 1, 0, 1, 1]
        result = baselines(x, np.array([[0, 0], [100, 0], [1, 0]]))
        self.assertEqual(result["spatial"][0, 0], 3)
        self.assertEqual(result["spatial"][0, 3], 30)

    def test_exported_model_contract_and_inference(self):
        import onnxruntime as ort
        from sequence_models import SlopeCompletionLSTM
        from export_slope_completion import export_checkpoint
        from slope_contract import SLOPE_LAYOUT, SLOPE_CONTRACT_VERSION
        torch.manual_seed(7)
        model = SlopeCompletionLSTM(nspots=4, hidden_dim=128, num_layers=2).eval()
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "checkpoint.pt"
            output = Path(directory) / "completion.onnx"
            torch.save({"model_state_dict": model.state_dict(), "nspots": 4,
                        "lookback": SLOPE_HISTORY, "seed": 7, "dataset_sha256": "test-only",
                        "split_seed": 42, "source_commit": "test-only"}, checkpoint)
            export_checkpoint(checkpoint, str(output))
            session = ort.InferenceSession(str(output), providers=["CPUExecutionProvider"])
            contract = session.get_modelmeta().custom_metadata_map["rippra.slope_contract"]
            self.assertEqual(contract, f"{SLOPE_CONTRACT_VERSION}:{SLOPE_HISTORY}:4:{SLOPE_LAYOUT}")
            data = torch.rand(1, SLOPE_HISTORY+1, 16)
            with torch.no_grad():
                expected = model(data).numpy()
            actual = session.run(None, {"input": data.numpy()})[0]
            np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-5)

    def test_evaluator_checks_provenance_and_scores_real_split(self):
        import hashlib
        from sequence_models import SlopeCompletionLSTM
        from evaluate_slope_completion import evaluate_checkpoint
        with tempfile.TemporaryDirectory() as directory:
            dataset, _, _ = self.make_dataset(directory)
            checkpoint = Path(directory) / "checkpoint.pt"
            model = SlopeCompletionLSTM(nspots=4, hidden_dim=128, num_layers=2)
            torch.save({"model_state_dict": model.state_dict(), "nspots": 4,
                        "lookback": SLOPE_HISTORY, "seed": 7,
                        "dataset_sha256": hashlib.sha256(dataset.read_bytes()).hexdigest(),
                        "split_seed": 42, "source_commit": "test-only"}, checkpoint)
            positions = np.array([[0, 0], [1, 0], [0, 1], [1, 1]])
            result = evaluate_checkpoint(checkpoint, dataset, positions)
            self.assertEqual(set(result["rmse_px"]), {"model", "spatial", "temporal_hold", "zero"})
            self.assertTrue(all(np.isfinite(list(result["rmse_px"].values()))))
            from export_slope_completion import export_checkpoint
            exported = checkpoint.with_suffix(".onnx")
            export_checkpoint(checkpoint, str(exported))
            onnx_result = evaluate_checkpoint(checkpoint, dataset, positions, onnx_path=exported)
            self.assertAlmostEqual(onnx_result["rmse_px"]["model"],
                                   onnx_result["rmse_px"]["onnx_model"], places=4)
            with dataset.open("ab") as output:
                output.write(b"tampered")
            with self.assertRaisesRegex(ValueError, "differs"):
                evaluate_checkpoint(checkpoint, dataset, positions)

    def test_temporal_hold_and_all_missing(self):
        x = np.zeros((1, 3, 8), dtype=np.float32)
        x[0, 0] = [4, 8, 40, 80, 1, 1, 1, 1]
        result = baselines(x, np.array([[0, 0], [1, 0]]))
        np.testing.assert_array_equal(result["temporal_hold"], [[4, 8, 40, 80]])
        np.testing.assert_array_equal(result["spatial"], np.zeros((1, 4)))
        np.testing.assert_array_equal(result["zero"], np.zeros((1, 4)))


if __name__ == "__main__":
    unittest.main()
