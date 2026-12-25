#!/usr/bin/env python3
"""
TNP-013 (t70): single-head self-attention ONNX models (standard Gemm nodes +
compiler extension attributes attn_scale / causal on Softmax).

  attention_test.onnx          : X [8,16]
      Q = Gemm(X, Wq, transB=1)   [8,16]
      K = Gemm(X, Wk, transB=1)   [8,16]
      V = Gemm(X, Wv, transB=1)   [8,16]
      S = Gemm(Q, K, transB=1)    [8,8]     (K is an activation operand B)
      P = Softmax(S, axis=1, attn_scale=0.25, causal=1)  [8,8]
      O = Gemm(P, V)              [8,16]    (V is an activation operand B)
  attention_nocausal_test.onnx : X [4,16], same structure,
      Softmax(axis=1, attn_scale=0.5, causal=0), output [4,16].

attn_scale = 1/sqrt(16) = 0.25 -> Q8.8 = 64 (nocausal: 0.5 -> 128).
NOTE: onnx.checker is intentionally NOT called: attn_scale / causal are
compiler-specific attributes on a standard Softmax node and the ONNX checker
would reject them.  onnx.shape_inference (run by compile.py) is fine with
unknown attributes.
"""
import os
import numpy as np
import onnx
from onnx import helper, TensorProto, numpy_helper


def build_attention(name, M, K, attn_scale, causal, seed):
    rng = np.random.RandomState(seed)
    Wq = (rng.randn(K, K).astype(np.float32) * 0.15)
    Wk = (rng.randn(K, K).astype(np.float32) * 0.15)
    Wv = (rng.randn(K, K).astype(np.float32) * 0.15)

    X = helper.make_tensor_value_info('input', TensorProto.FLOAT, [M, K])
    Y = helper.make_tensor_value_info('output', TensorProto.FLOAT, [M, K])
    inits = [numpy_helper.from_array(Wq, name='Wq'),
             numpy_helper.from_array(Wk, name='Wk'),
             numpy_helper.from_array(Wv, name='Wv')]
    nodes = [
        helper.make_node('Gemm', ['input', 'Wq'], ['Q'], transB=1),
        helper.make_node('Gemm', ['input', 'Wk'], ['K'], transB=1),
        helper.make_node('Gemm', ['input', 'Wv'], ['V'], transB=1),
        helper.make_node('Gemm', ['Q', 'K'], ['S'], transB=1),
        helper.make_node('Softmax', ['S'], ['P'], axis=1,
                         attn_scale=float(attn_scale), causal=int(causal)),
        helper.make_node('Gemm', ['P', 'V'], ['output']),
    ]
    g = helper.make_graph(nodes, name, [X], [Y], initializer=inits)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid('', 13)])
    m.ir_version = 7
    out_dir = os.path.join(os.path.dirname(__file__), '..', '..', 'models')
    os.makedirs(out_dir, exist_ok=True)
    p = os.path.join(out_dir, name + '.onnx')
    onnx.save(m, p)
    print(f"Saved {p}  X=({M},{K})  Softmax(attn_scale={attn_scale}, causal={causal})  "
          f"scale_q88={int(round(attn_scale*256))}")


if __name__ == '__main__':
    build_attention('attention_test', 8, 16, 0.25, 1, seed=7)
    build_attention('attention_nocausal_test', 4, 16, 0.5, 0, seed=11)
