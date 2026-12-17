#!/usr/bin/env python3
"""
Batched MLP models that exercise the INT8 output tiling exactly as in the
t31 TB coverage matrix (Gemm + bias + Relu only):
  mlp_b16_16_32_8.onnx : [16,16] -> [16,32] -> [16,8]   (GEMM1 M=16,N=32,K=16; GEMM2 M=16,N=8,K=32)
  mlp_b32_16_32_8.onnx : [32,16] -> [32,32] -> [32,8]   (GEMM1 M=32,N=32,K=16; GEMM2 M=32,N=8,K=32)
"""
import os
import numpy as np
import onnx
from onnx import helper, TensorProto, numpy_helper

CASES = [
    ("mlp_b16_16_32_8", 16, 16, 32, 8),
    ("mlp_b32_16_32_8", 32, 16, 32, 8),
]

def build(name, M, IN, H, OUT):
    np.random.seed(42)
    W1 = np.random.randn(H, IN).astype(np.float32) * 0.1
    b1 = np.random.randn(H).astype(np.float32) * 0.01
    W2 = np.random.randn(OUT, H).astype(np.float32) * 0.1
    b2 = np.random.randn(OUT).astype(np.float32) * 0.01
    X = helper.make_tensor_value_info('input', TensorProto.FLOAT, [M, IN])
    Y = helper.make_tensor_value_info('output', TensorProto.FLOAT, [M, OUT])
    init = [numpy_helper.from_array(W1, name='W1'), numpy_helper.from_array(b1, name='b1'),
            numpy_helper.from_array(W2, name='W2'), numpy_helper.from_array(b2, name='b2')]
    g = helper.make_graph([
        helper.make_node('Gemm', ['input', 'W1', 'b1'], ['gemm1_out'], alpha=1.0, beta=1.0, transB=1),
        helper.make_node('Relu', ['gemm1_out'], ['relu1_out']),
        helper.make_node('Gemm', ['relu1_out', 'W2', 'b2'], ['output'], alpha=1.0, beta=1.0, transB=1),
    ], name, [X], [Y], initializer=init)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid('', 13)])
    m.ir_version = 7
    onnx.checker.check_model(m)
    out_dir = os.path.join(os.path.dirname(__file__), '..', '..', 'models')
    os.makedirs(out_dir, exist_ok=True)
    p = os.path.join(out_dir, name + '.onnx')
    onnx.save(m, p)
    print(f"Saved {p}  [{M},{IN}] -> [{M},{H}] -> [{M},{OUT}]")

if __name__ == '__main__':
    for c in CASES:
        build(*c)
