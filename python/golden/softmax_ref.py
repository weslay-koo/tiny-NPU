"""Bit-exact reference of the INT8 softmax_engine.sv (RTL exp / reciprocal tables)."""
import numpy as np
from .quant import clamp_i8, clamp_i16

import os
import re

_RTL_OPS = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                         '..', '..', 'rtl', 'ops'))


def _load_rtl_rom(name, n):
    """Parse `rom[i] = 16'dN;` lines of an RTL ROM file."""
    rom = [0] * n
    found = 0
    with open(os.path.join(_RTL_OPS, name)) as f:
        for line in f:
            m = re.match(r"\s*rom\[\s*(\d+)\s*\]\s*=\s*16'([dh])([0-9A-Fa-f]+)\s*;", line)
            if not m:
                continue
            idx = int(m.group(1))
            val = int(m.group(3), 16 if m.group(2) == 'h' else 10)
            if 0 <= idx < n:
                rom[idx] = val
                found += 1
    if found != n:
        raise RuntimeError("softmax_ref: expected %d ROM entries in %s, parsed %d" % (n, name, found))
    return rom


# TNP-011 (t60): the tables are taken from the RTL so that this reference is
# bit-exact with softmax_engine.sv (INT8 path).
#   exp_lut.sv     : rom[i] = round(256 * exp(signed_i / 32))
#   recip_lut12.sv : rom[i] = round(65536 / max(i, 16)), indexed by
#                    (Q8.8 sum + 8) >> 4, i.e. recip = round(2^20 / sum)
EXP_LUT = _load_rtl_rom('exp_lut.sv', 256)
RECIP_LUT = _load_rtl_rom('recip_lut12.sv', 4096)

def softmax_fixed(scores, causal_mask=None, attn_scale_num=1, attn_scale_shift=3):
    """
    Fixed-point softmax matching RTL softmax_engine.sv.

    scores: int8 array [T] (one row of attention scores)
    causal_mask: bool array [T], True = keep, False = mask to -128
    attn_scale_num, attn_scale_shift: attention scale = num / (2^shift)
    Returns: int8 array [T] (probabilities, sum ~= 127)
    """
    scores = scores.astype(np.int8)
    T = len(scores)

    # Apply causal mask
    if causal_mask is not None:
        scores = np.where(causal_mask, scores, np.int8(-128))

    # Pass 1: find max
    max_val = np.max(scores)

    # Pass 2: diff = clamp(int16(x) - int16(max), -128, 127) as int8;
    #         optional attention scale; exp = EXP_LUT[uint8(diff)]; sum (16-bit)
    exp_vals = []
    exp_sum = 0
    for i in range(T):
        diff = int(np.int16(scores[i]) - np.int16(max_val))
        diff = max(-128, min(127, diff))
        if attn_scale_num != 1 or attn_scale_shift != 0:
            scaled = (diff * attn_scale_num) >> attn_scale_shift
            diff = max(-128, min(127, int(scaled)))
        e = int(EXP_LUT[diff & 0xFF])
        exp_vals.append(e)
        exp_sum = (exp_sum + e) & 0xFFFFFFFF
    r_sum_val = exp_sum & 0xFFFF

    # Pass 3: recip = round(2^20 / sum) via the 12-bit index; out = round(128 * exp / sum)
    idx = ((r_sum_val + 8) >> 4) & 0xFFF
    inv_sum = int(RECIP_LUT[idx])
    result = np.zeros(T, dtype=np.int8)
    for i in range(T):
        val = (exp_vals[i] * inv_sum + 4096) >> 13
        result[i] = np.int8(127 if val > 127 else val)

    return result
