#!/usr/bin/env python3
"""
Generate a larger MLP ONNX model: [1,128] -> Gemm -> Relu -> Gemm -> [1,32]
Batched MLP: [32,32] -> [32,32] -> [32,16]  (M=32 > 16, N=32 > 16; Gemm + bias + Relu only)
Saves to models/mlp_b32_32_32_16.onnx

Rationale (TNP-007 / t30): the on-chip data SRAM was grown from 1 KB to 64 KB, so
this model must need clearly more than 1 KB of tensor storage:
  input 128 B + W1 8192 B + b1 64 B + b1_bcast 64 B + h1 64 B
  + W2 2048 B + b2 32 B + b2_bcast 32 B + output 32 B  ~= 10.6 KB
"""
import os
import numpy as np

try:
    import onnx
    from onnx import helper, TensorProto, numpy_helper
except ImportError:
    print("ERROR: onnx package not installed. Run: pip install onnx")
    exit(1)

BATCH, IN, H, OUT = 32, 32, 32, 16

def main():
    np.random.seed(42)

    W1 = np.random.randn(H, IN).astype(np.float32) * 0.1
    b1 = np.random.randn(H).astype(np.float32) * 0.01
    W2 = np.random.randn(OUT, H).astype(np.float32) * 0.1
    b2 = np.random.randn(OUT).astype(np.float32) * 0.01

    X = helper.make_tensor_value_info('input', TensorProto.FLOAT, [BATCH, IN])
    Y = helper.make_tensor_value_info('output', TensorProto.FLOAT, [BATCH, OUT])

    W1_init = numpy_helper.from_array(W1, name='W1')
    b1_init = numpy_helper.from_array(b1, name='b1')
    W2_init = numpy_helper.from_array(W2, name='W2')
    b2_init = numpy_helper.from_array(b2, name='b2')

    gemm1 = helper.make_node('Gemm', ['input', 'W1', 'b1'], ['gemm1_out'],
                              alpha=1.0, beta=1.0, transB=1)
    relu1 = helper.make_node('Relu', ['gemm1_out'], ['relu1_out'])
    gemm2 = helper.make_node('Gemm', ['relu1_out', 'W2', 'b2'], ['output'],
                              alpha=1.0, beta=1.0, transB=1)

    graph = helper.make_graph(
        [gemm1, relu1, gemm2],
        'mlp_b32_32_32_16',
        [X], [Y],
        initializer=[W1_init, b1_init, W2_init, b2_init]
    )

    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 13)])
    model.ir_version = 7

    onnx.checker.check_model(model)

    out_dir = os.path.join(os.path.dirname(__file__), '..', '..', 'models')
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, 'mlp_b32_32_32_16.onnx')
    onnx.save(model, out_path)
    print(f"Saved MLP model to {out_path}")
    print(f"  Input:  [{BATCH}, {IN}]")
    print(f"  Hidden: [{BATCH}, {H}]")
    print(f"  Output: [{BATCH}, {OUT}]")
    print(f"  Weights: W1 {W1.size} B, W2 {W2.size} B")

if __name__ == '__main__':
    main()
