"""Exercise the real C ONNX path with temporary fixtures; no trained weights."""
import argparse
import subprocess
import tempfile
from pathlib import Path
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from slope_contract import SLOPE_HISTORY, SLOPE_LAYOUT, SLOPE_CONTRACT_VERSION


def fixture(path, rows, contract, output_size=8):
    # Sum rows, then sum feature blocks: inverted masks or unmasked values
    # produce nonzero missing-spot outputs and fail the C assertion.
    nodes = [
        helper.make_node("ReduceSum", ["input", "time_axis"], ["sum"], keepdims=0),
        helper.make_node("Reshape", ["sum", "blocks_shape"], ["blocks"]),
        helper.make_node("ReduceSum", ["blocks", "block_axis"], ["four"], keepdims=0),
        helper.make_node("Concat", ["four", "four"], ["eight"], axis=1),
        helper.make_node("Slice", ["eight", "start", "end", "axis"], ["output"]),
    ]
    constants = {"time_axis": [1], "blocks_shape": [1, 4, 4], "block_axis": [1],
                 "start": [0], "end": [output_size], "axis": [1]}
    graph = helper.make_graph(nodes, "contract-test", [helper.make_tensor_value_info(
        "input", TensorProto.FLOAT, [1, rows, 16])], [helper.make_tensor_value_info(
        "output", TensorProto.FLOAT, [1, output_size])],
        [numpy_helper.from_array(np.array(v, dtype=np.int64), name=k) for k, v in constants.items()])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
    if contract is not None:
        helper.set_model_props(model, {"rippra.slope_contract": contract})
    onnx.checker.check_model(model)
    onnx.save(model, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--executable", required=True)
    args = parser.parse_args()
    valid = f"{SLOPE_CONTRACT_VERSION}:{SLOPE_HISTORY}:4:{SLOPE_LAYOUT}"
    cases = [(SLOPE_HISTORY+1, valid, 8, 0), (6, valid, 8, -1),
             (SLOPE_HISTORY+1, "wrong-layout", 8, -1),
             (SLOPE_HISTORY+1, None, 8, -1), (SLOPE_HISTORY+1, valid, 7, -1)]
    with tempfile.TemporaryDirectory() as directory:
        for i, (rows, contract, size, expected) in enumerate(cases):
            path = Path(directory) / f"fixture-{i}.onnx"
            fixture(path, rows, contract, size)
            subprocess.run([args.executable, str(path), str(expected)], check=True)


if __name__ == "__main__":
    main()
