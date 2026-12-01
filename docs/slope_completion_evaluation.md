# Kaggle completion evaluation — 2026-12-01

The normalized spatial-residual model reduced missing-slope RMSE by **10.87%**
against centroid-distance nearest-neighbour interpolation on fresh synthetic
physical sequences. Every seed improved on the baseline. These results describe
raw slope completion on this generator, before the streaming safety projection
and clamp; they do not establish hardware accuracy, real-time latency, or
deployment approval.

## Completed experiment

[Kaggle training, version 1](https://www.kaggle.com/code/shlokparekh08/ripra-spatial-residual-3seeds-20261201/1)
ran all three seeds for **50 epochs each on a Tesla T4**. No training ran on the
local PC. The architecture starts at the true spatial baseline and learns
normalized spatial/temporal corrections, preserving currently measured slopes.

The original 100,000-frame physical dataset uses 100 independent 1,000-frame
sequences, generator seed 42, and mixed masks held for 10 frames. The fixed
sequence split uses seed 42. Normalization uses training target frames only;
validation chooses checkpoints. The original test split is excluded throughout.
Each checkpoint passed a validation gate requiring at least 2% improvement over
spatial interpolation. Checkpoint hashes were locked before generating the final
test: 20 fresh 1,000-frame sequences, generator seed 20261201, with the same
physical geometry and masking settings. All 19,800 final-test windows were scored.

| Predictor | Missing-slope RMSE, pixels (mean ± sample std) |
| --- | ---: |
| Spatial-residual model, PyTorch | 78.695360 ± 0.207828 |
| Spatial-residual model, ONNX Runtime | 78.695360 ± 0.207828 |
| Centroid-distance nearest neighbour | 88.288685 ± 0.000000 |
| Last valid value of the same spot | 162.136530 ± 0.000000 |
| Zero predictor | 150.837934 ± 0.000000 |

The standard deviation is across training seeds on one common final test set.
The deterministic baselines consequently have zero variation across seeds; this
does not quantify uncertainty from different test datasets.

| Seed | Completed epochs | Validation-selected epoch | Validation RMSE | Final-test RMSE |
| --- | ---: | ---: | ---: | ---: |
| 42 | 50 | 15 | 58.917340 | 78.932462 |
| 43 | 50 | 24 | 59.084785 | 78.544721 |
| 44 | 50 | 22 | 59.774037 | 78.608898 |

Seed 42 has the lowest validation RMSE. Any single candidate chosen from this
experiment must use that validation decision rather than the final-test ranking.
The model binaries remain external artifacts, and completion is disabled by
default.

## ONNX parity

The exported inference contract is `[batch,11,548]` float32 input, ordered as
`[dx*m,dy*m,mask_x,mask_y]`, and `[batch,274]` float32 output. Computation uses the
explicit `float64_core_float32_io_v1` reference to eliminate differing float32
accumulation paths. The fixed absolute bound remains **0.0001 pixels**.

Every seed passed over 5,425,200 final-test output values: **16,275,600 values in
total**, with **zero measured maximum absolute difference** and zero RMS
difference. Both runtimes were scored independently. The run used strict
evaluation, without the diagnostic `--report_only` option. The 12 production-code
regression tests and sequence-leakage checks also passed on Kaggle.

[Kaggle C verification, version 1](https://www.kaggle.com/code/shlokparekh08/ripra-trained-c-verification-20261201/1)
also completed successfully. The production C API loaded every trained export
using ONNX Runtime 1.22.0 and processed all 11 rows through its actual history
buffer. Three fresh-test windows per seed (nine checks) matched the deployment
reference exactly, with zero maximum error. This was an inference-only Kaggle
CPU job, after verifying the training source and locked-checkpoint hashes.
The evidence is [experiments/slope_completion_c_20261201.json](experiments/slope_completion_c_20261201.json).
The same nine downloaded fixtures also passed the Windows x64 C executable
(MSVC, ONNX Runtime 1.22.0) with zero maximum error. This local check performed
inference only.

## Provenance and artifacts

The exact machine-readable evaluation is
[experiments/slope_completion_20261201.json](experiments/slope_completion_20261201.json).
Its SHA-256 is
`15f33a5f8582ada82742a2c83270761fd8391d7b09a5f1722f1196137bedc749`.

The Kaggle version retains all three checkpoints, ONNX exports, complete
50-epoch histories, locked-checkpoint hashes, source snapshot, resolved
dependencies, fresh test data, and evaluation logs. It is private to the account;
credentials and private dataset identifiers are absent from repository source.

| Item | SHA-256 |
| --- | --- |
| Packaged working-tree source | `b088ed9bd8dd14c5400cd5ba593c0d468e0cee630e4936e1c9c8aaa0a44c0bf7` |
| Source manifest | `7847eaf327139428163f360e44b68f2c65198899d5b8a95e05c37b69a48a545e` |
| Training dataset | `b927f2efbe8cfa14c593cec8ef20030805bf765da75a93226e31a3204b799e25` |
| Fresh final-test dataset | `1c3bfa21e04843ce36f74915f4a1289b17494cba059bfbaf2681c62ee8456aef` |
| Seed-42 selected checkpoint | `0749ef657a61df00d02ef8c62ecf95d52659aba12263e22cdc5f2347f4a1443a` |

The source commit is `7eab0a869adab896329ce1d2d6a26cb3ce3bd12a` plus the
working-tree files pinned by the manifest. The commit alone does not reproduce
the experiment. Training uses `rippra/ml/train_spatial_completion.py`, export
uses `rippra/ml/export_slope_completion.py`, and independent scoring uses
`rippra/ml/evaluate_slope_completion.py`. The recorded environment is Python
3.13.16, PyTorch 2.11.0+cu130, CUDA 13.0, Linux x86-64, and Tesla T4.
