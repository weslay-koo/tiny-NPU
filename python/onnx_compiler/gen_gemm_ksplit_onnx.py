#!/usr/bin/env python3
"""
K-split models (TNP-009 #2 / t44): a single Gemm whose K exceeds the
single-command limit (240), so the compiler must split K into segments that
accumulate across commands in the 16x16 ACC SRAM.  Only Gemm + bias.

  gemm_k480.onnx  : [64,480] -> Gemm(W 16x480, bias) -> [64,16]   K=480 = 2 x 240
  gemm_k1000.onnx : [64,1000] -> Gemm(W 16x1000, bias) -> [64,16] K=1000 = 4x240 + 40
                    (input 64,000 B + W 16,000 B > 64 KB -> a single command
                     cannot fit either)
Compile with --tile. Saves to models/.
"""
import os
import numpy as np
import onnx
from onnx import helper, TensorProto, numpy_helper


def build(name, M, K, N):
    np.random.seed(42)
    W = (np.random.randn(N, K).astype(np.float32) * 0.1)
    b = (np.random.randn(N).astype(np.float32) * 0.01)
    X = helper.make_tensor_value_info('input', TensorProto.FLOAT, [M, K])
    Y = helper.make_tensor_value_info('output', TensorProto.FLOAT, [M, N])
    inits = [numpy_helper.from_array(W, name='W'),
             numpy_helper.from_array(b, name='b')]
    nodes = [helper.make_node('Gemm', ['input', 'W', 'b'], ['output'],
                              alpha=1.0, beta=1.0, transB=1)]
    g = helper.make_graph(nodes, name, [X], [Y], initializer=inits)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid('', 13)])
    m.ir_version = 7
    onnx.checker.check_model(m)
    out_dir = os.path.join(os.path.dirname(__file__), '..', '..', 'models')
    os.makedirs(out_dir, exist_ok=True)
    p = os.path.join(out_dir, name + '.onnx')
    onnx.save(m, p)
    print(f"Saved {p}  M={M} N={N} K={K} (W {W.size} B, bias {b.size})")


if __name__ == '__main__':
    build('gemm_k480', 64, 480, 16)
    build('gemm_k1000', 64, 1000, 16)
