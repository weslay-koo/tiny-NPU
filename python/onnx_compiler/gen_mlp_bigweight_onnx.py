#!/usr/bin/env python3
"""
Models whose weights do not fit in the 64 KB on-chip data SRAM (TNP-008 / t39).
Compile them with --tile (HBM-backed tiling):

  mlp_240_240_64.onnx : [1,240] -> Gemm(W1 240x240) -> Relu -> Gemm(W2 64x240) -> [1,64]
                        weights 57,600 + 15,360 + biases 304 = 73,264 bytes > 64 KB
                        all K <= 240 and N <= 240 -> fits the 4-bit tile counters
  gemm_640x128.onnx   : [1,128] -> Gemm(W 640x128, bias) -> [1,640]
                        single weight 81,920 bytes > 64 KB, N=640 -> N tiling (Nt<=240)

Only Gemm + bias + Relu (no stub engines). Saves to models/.
"""
import os
import numpy as np
import onnx
from onnx import helper, TensorProto, numpy_helper


def save_model(name, nodes, inputs, outputs, inits):
    g = helper.make_graph(nodes, name, inputs, outputs, initializer=inits)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid('', 13)])
    m.ir_version = 7
    onnx.checker.check_model(m)
    out_dir = os.path.join(os.path.dirname(__file__), '..', '..', 'models')
    os.makedirs(out_dir, exist_ok=True)
    p = os.path.join(out_dir, name + '.onnx')
    onnx.save(m, p)
    print(f"Saved {p}")


def build_mlp_240_240_64():
    np.random.seed(42)
    M, K1, N1, N2 = 1, 240, 240, 64
    W1 = (np.random.randn(N1, K1).astype(np.float32) * 0.1)
    b1 = (np.random.randn(N1).astype(np.float32) * 0.01)
    W2 = (np.random.randn(N2, N1).astype(np.float32) * 0.1)
    b2 = (np.random.randn(N2).astype(np.float32) * 0.01)
    X = helper.make_tensor_value_info('input', TensorProto.FLOAT, [M, K1])
    Y = helper.make_tensor_value_info('output', TensorProto.FLOAT, [M, N2])
    inits = [numpy_helper.from_array(W1, name='W1'),
             numpy_helper.from_array(b1, name='b1'),
             numpy_helper.from_array(W2, name='W2'),
             numpy_helper.from_array(b2, name='b2')]
    nodes = [
        helper.make_node('Gemm', ['input', 'W1', 'b1'], ['gemm1_out'],
                         alpha=1.0, beta=1.0, transB=1),
        helper.make_node('Relu', ['gemm1_out'], ['relu1_out']),
        helper.make_node('Gemm', ['relu1_out', 'W2', 'b2'], ['output'],
                         alpha=1.0, beta=1.0, transB=1),
    ]
    save_model('mlp_240_240_64', nodes, [X], [Y], inits)
    print(f"  weights: W1 {W1.size} + W2 {W2.size} + b1 {b1.size} + b2 {b2.size} "
          f"= {W1.size + W2.size + b1.size + b2.size} bytes")


def build_gemm_640x128():
    np.random.seed(42)
    M, K, N = 1, 128, 640
    W = (np.random.randn(N, K).astype(np.float32) * 0.1)
    b = (np.random.randn(N).astype(np.float32) * 0.01)
    X = helper.make_tensor_value_info('input', TensorProto.FLOAT, [M, K])
    Y = helper.make_tensor_value_info('output', TensorProto.FLOAT, [M, N])
    inits = [numpy_helper.from_array(W, name='W'),
             numpy_helper.from_array(b, name='b')]
    nodes = [helper.make_node('Gemm', ['input', 'W', 'b'], ['output'],
                              alpha=1.0, beta=1.0, transB=1)]
    save_model('gemm_640x128', nodes, [X], [Y], inits)
    print(f"  weight: W {W.size} bytes (single tensor > 64 KB), bias {b.size}")


if __name__ == '__main__':
    build_mlp_240_240_64()
    build_gemm_640x128()
