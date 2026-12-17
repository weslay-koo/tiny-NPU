#!/usr/bin/env python3
"""
Generate a larger MLP ONNX model: [1,128] -> Gemm -> Relu -> Gemm -> [1,32]
Architecture: 224 -> 16 -> 8  (N <= 16 so gemm_ctrl INT8 output tiling works; K=224 > 16 -> multi-K)  (Gemm + bias + Relu only, no stub engines)
Saves to models/mlp_224_16_8.onnx

Rationale (TNP-007 / t30): the on-chip data SRAM was grown from 1 KB to 64 KB, so
this model must need clearly more than 1 KB of tensor storage:
  input 224 B + W1 16x224 = 3584 B + b1 16 B + b1_bcast 16 B + h1 16 B
  + W2 8x16 = 128 B + b2 8 B + b2_bcast 8 B + output 8 B  ~= 4 KB
"""
import os
import numpy as np

try:
    import onnx
    from onnx import helper, TensorProto, numpy_helper
except ImportError:
    print("ERROR: onnx package not installed. Run: pip install onnx")
    exit(1)

IN, H, OUT = 224, 16, 8

def main():
    np.random.seed(42)

    W1 = np.random.randn(H, IN).astype(np.float32) * 0.1
    b1 = np.random.randn(H).astype(np.float32) * 0.01
    W2 = np.random.randn(OUT, H).astype(np.float32) * 0.1
    b2 = np.random.randn(OUT).astype(np.float32) * 0.01

    X = helper.make_tensor_value_info('input', TensorProto.FLOAT, [1, IN])
    Y = helper.make_tensor_value_info('output', TensorProto.FLOAT, [1, OUT])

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
        'mlp_224_16_8',
        [X], [Y],
        initializer=[W1_init, b1_init, W2_init, b2_init]
    )

    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 13)])
    model.ir_version = 7

    onnx.checker.check_model(model)

    out_dir = os.path.join(os.path.dirname(__file__), '..', '..', 'models')
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, 'mlp_224_16_8.onnx')
    onnx.save(model, out_path)
    print(f"Saved MLP model to {out_path}")
    print(f"  Input:  [1, {IN}]")
    print(f"  Hidden: [{1}, {H}]")
    print(f"  Output: [1, {OUT}]")
    print(f"  Weights: W1 {W1.size} B, W2 {W2.size} B")

if __name__ == '__main__':
    main()
