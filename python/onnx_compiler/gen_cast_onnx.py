#!/usr/bin/env python3
"""
Cast test models (TNP-012 / t68): ONNX Cast models for rtl/graph/cast_engine.sv.

  cast_test.onnx      : [1,32] -> Cast(to=INT8) -> [1,32]
  gemm_cast_test.onnx : [1,16] -> Gemm(16x16, bias) -> Cast(to=INT8) -> [1,16]

cast_engine.sv (Phase 4) only implements INT8 -> INT8 byte passthrough (the
INT8<->FP16 conversion is still a TODO in the RTL); compile.py treats Cast as
an INT8 identity and computes the golden as a byte copy.
"""
import os
import numpy as np
import onnx
from onnx import helper, TensorProto, numpy_helper


def build_cast(name, M, L):
    X = helper.make_tensor_value_info('input', TensorProto.FLOAT, [M, L])
    Y = helper.make_tensor_value_info('output', TensorProto.INT8, [M, L])
    nodes = [helper.make_node('Cast', ['input'], ['output'], to=TensorProto.INT8)]
    g = helper.make_graph(nodes, name, [X], [Y])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid('', 13)])
    m.ir_version = 7
    onnx.checker.check_model(m)
    out_dir = os.path.join(os.path.dirname(__file__), '..', '..', 'models')
    os.makedirs(out_dir, exist_ok=True)
    p = os.path.join(out_dir, name + '.onnx')
    onnx.save(m, p)
    print(f"Saved {p}  shape=({M},{L})  Cast(to=INT8)")


def build_gemm_cast(name, M, K, N):
    np.random.seed(42)
    W = (np.random.randn(N, K).astype(np.float32) * 0.15)
    b = (np.random.randn(N).astype(np.float32) * 0.01)
    X = helper.make_tensor_value_info('input', TensorProto.FLOAT, [M, K])
    Y = helper.make_tensor_value_info('output', TensorProto.INT8, [M, N])
    inits = [numpy_helper.from_array(W, name='W'),
             numpy_helper.from_array(b, name='b')]
    nodes = [helper.make_node('Gemm', ['input', 'W', 'b'], ['mm'],
                              alpha=1.0, beta=1.0, transB=1),
             helper.make_node('Cast', ['mm'], ['output'], to=TensorProto.INT8)]
    g = helper.make_graph(nodes, name, [X], [Y], initializer=inits)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid('', 13)])
    m.ir_version = 7
    onnx.checker.check_model(m)
    out_dir = os.path.join(os.path.dirname(__file__), '..', '..', 'models')
    os.makedirs(out_dir, exist_ok=True)
    p = os.path.join(out_dir, name + '.onnx')
    onnx.save(m, p)
    print(f"Saved {p}  shape=({M},{K}) -> Gemm({N}x{K}+b) -> Cast(to=INT8) -> ({M},{N})")


if __name__ == '__main__':
    build_cast('cast_test', 1, 32)
    build_gemm_cast('gemm_cast_test', 1, 16, 16)
