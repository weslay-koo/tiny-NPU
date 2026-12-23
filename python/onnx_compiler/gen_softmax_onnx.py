#!/usr/bin/env python3
"""
Softmax test models (TNP-011 #1 / t59): ONNX Softmax models for the real
softmax_engine (INT8 path).

  softmax_test.onnx       : [1,32] -> Softmax(axis=1) -> [1,32]         (L=32)
  gemm_softmax_test.onnx  : [1,16] -> Gemm(16x16, bias) -> Softmax(axis=1) -> [1,16]

The compiler quantizes the graph input (quantize_int8) and computes the golden
with the bit-exact RTL softmax model (RTL exp_lut/recip_lut ROMs).
Compile with the default (non-tiled) path. Saves to models/.
"""
import os
import numpy as np
import onnx
from onnx import helper, TensorProto, numpy_helper


def build_softmax(name, M, L):
    X = helper.make_tensor_value_info('input', TensorProto.FLOAT, [M, L])
    Y = helper.make_tensor_value_info('output', TensorProto.FLOAT, [M, L])
    nodes = [helper.make_node('Softmax', ['input'], ['output'], axis=1)]
    g = helper.make_graph(nodes, name, [X], [Y])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid('', 13)])
    m.ir_version = 7
    onnx.checker.check_model(m)
    out_dir = os.path.join(os.path.dirname(__file__), '..', '..', 'models')
    os.makedirs(out_dir, exist_ok=True)
    p = os.path.join(out_dir, name + '.onnx')
    onnx.save(m, p)
    print(f"Saved {p}  shape=({M},{L})  Softmax(axis=1)")


def build_gemm_softmax(name, M, K, N):
    np.random.seed(42)
    W = (np.random.randn(N, K).astype(np.float32) * 0.15)
    b = (np.random.randn(N).astype(np.float32) * 0.01)
    X = helper.make_tensor_value_info('input', TensorProto.FLOAT, [M, K])
    Y = helper.make_tensor_value_info('output', TensorProto.FLOAT, [M, N])
    inits = [numpy_helper.from_array(W, name='W'),
             numpy_helper.from_array(b, name='b')]
    nodes = [helper.make_node('Gemm', ['input', 'W', 'b'], ['mm'],
                              alpha=1.0, beta=1.0, transB=1),
             helper.make_node('Softmax', ['mm'], ['output'], axis=1)]
    g = helper.make_graph(nodes, name, [X], [Y], initializer=inits)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid('', 13)])
    m.ir_version = 7
    onnx.checker.check_model(m)
    out_dir = os.path.join(os.path.dirname(__file__), '..', '..', 'models')
    os.makedirs(out_dir, exist_ok=True)
    p = os.path.join(out_dir, name + '.onnx')
    onnx.save(m, p)
    print(f"Saved {p}  shape=({M},{K}) -> Gemm({N}x{K}+b) -> Softmax(axis=1) -> ({M},{N})")


if __name__ == '__main__':
    build_softmax('softmax_test', 1, 32)
    build_gemm_softmax('gemm_softmax_test', 1, 16, 16)
