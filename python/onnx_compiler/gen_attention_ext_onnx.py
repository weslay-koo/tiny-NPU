#!/usr/bin/env python3
"""
TNP-014 (t74): attention INT8 boundary-coverage models (compiler extension
attributes attn_scale / causal / causal_base on standard ONNX Softmax nodes).

  attention_s16_bias_test.onnx  : X [16,16]; Q/K/V = Gemm(X, W*, b*, transB=1);
      S = Gemm(Q, K, transB=1) [16,16]; P = Softmax(S, axis=1,
      attn_scale=0.25 (Q8.8=64), causal=1) [16,16]; O = Gemm(P, V, bo) [16,16].
      Covers: rows=16, long row L=16, causal, scale=64, bias on Q/K/V/O.
  attention_causalbase_test.onnx: X [4,16]; no bias; S [4,4];
      P = Softmax(S, axis=1, attn_scale=0.5 (128), causal=1, causal_base=2);
      O = Gemm(P, V) [4,16].  Covers: imm1 = causal_base = 2 (row0 keeps
      positions 0..2, rows 1..3 keep all).
  attention_scale2_test.onnx    : X [4,16]; no bias; S [4,4];
      P = Softmax(S, axis=1, attn_scale=2.0 (Q8.8=512), causal=0);
      O = Gemm(P, V) [4,16].  Covers: scale > 1.

NOTE: onnx.checker is intentionally NOT called: attn_scale / causal /
causal_base are compiler-specific attributes on a standard Softmax node.
"""
import os
import numpy as np
import onnx
from onnx import helper, TensorProto, numpy_helper

OUT_DIR = os.path.join(os.path.dirname(__file__), '..', '..', 'models')


def _save(name, nodes, inits, M, K):
    X = helper.make_tensor_value_info('input', TensorProto.FLOAT, [M, K])
    Y = helper.make_tensor_value_info('output', TensorProto.FLOAT, [M, K])
    g = helper.make_graph(nodes, name, [X], [Y], initializer=inits)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid('', 13)])
    m.ir_version = 7
    os.makedirs(OUT_DIR, exist_ok=True)
    p = os.path.join(OUT_DIR, name + '.onnx')
    onnx.save(m, p)
    print(f"Saved {p}")
    return p


def build_attention(name, M, K, attn_scale, causal, causal_base, with_bias, seed):
    rng = np.random.RandomState(seed)
    Wq = (rng.randn(K, K).astype(np.float32) * 0.15)
    Wk = (rng.randn(K, K).astype(np.float32) * 0.15)
    Wv = (rng.randn(K, K).astype(np.float32) * 0.15)
    inits = [numpy_helper.from_array(Wq, name='Wq'),
             numpy_helper.from_array(Wk, name='Wk'),
             numpy_helper.from_array(Wv, name='Wv')]
    if with_bias:
        for bname in ('bq', 'bk', 'bv', 'bo'):
            b = (rng.randn(K).astype(np.float32) * 0.01)
            inits.append(numpy_helper.from_array(b, name=bname))
        q_inputs = ['input', 'Wq', 'bq']
        k_inputs = ['input', 'Wk', 'bk']
        v_inputs = ['input', 'Wv', 'bv']
        o_inputs = ['P', 'V', 'bo']
    else:
        q_inputs = ['input', 'Wq']
        k_inputs = ['input', 'Wk']
        v_inputs = ['input', 'Wv']
        o_inputs = ['P', 'V']

    sm_attrs = dict(axis=1, attn_scale=float(attn_scale), causal=int(causal))
    if causal_base:
        sm_attrs['causal_base'] = int(causal_base)
    nodes = [
        helper.make_node('Gemm', q_inputs, ['Q'], transB=1),
        helper.make_node('Gemm', k_inputs, ['K'], transB=1),
        helper.make_node('Gemm', v_inputs, ['V'], transB=1),
        helper.make_node('Gemm', ['Q', 'K'], ['S'], transB=1),
        helper.make_node('Softmax', ['S'], ['P'], **sm_attrs),
        helper.make_node('Gemm', o_inputs, ['output']),
    ]
    p = _save(name, nodes, inits, M, K)
    print(f"  X=({M},{K}) Softmax(attn_scale={attn_scale}->Q8.8 {int(round(attn_scale*256))}, "
          f"causal={causal}, causal_base={causal_base}) bias={with_bias}")


if __name__ == '__main__':
    build_attention('attention_s16_bias_test', 16, 16, 0.25, 1, 0, True, seed=13)
    build_attention('attention_causalbase_test', 4, 16, 0.5, 1, 2, False, seed=17)
    build_attention('attention_scale2_test', 4, 16, 2.0, 0, 0, False, seed=19)
