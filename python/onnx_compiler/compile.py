#!/usr/bin/env python3
"""
ONNX → NPU Graph Mode Compiler

Compiles an ONNX model (MLP or CNN) into:
  - program.bin   : Graph ISA instructions
  - tdesc.bin     : Tensor descriptor table
  - ddr_image.bin : DDR memory image (weights, inputs)
  - golden.bin    : Expected output (int8)
  - manifest.json : Metadata

Supports: Gemm, Relu, Conv (via im2col), Reshape/Flatten

Usage:
  python compile.py --model models/mlp_32_16_8.onnx --outdir build/graph
"""

import argparse
import json
import math
import os
import re
import struct
import sys
from collections import OrderedDict

import numpy as np

try:
    import onnx
    from onnx import numpy_helper, shape_inference
except ImportError:
    print("ERROR: onnx package required. Run: pip install onnx")
    sys.exit(1)

# =========================================================================
# Constants matching include/graph_isa.h and include/ddr_graph.h
# =========================================================================
OP_G_END         = 0x00
OP_G_DMA_LOAD    = 0x10
OP_G_DMA_STORE   = 0x11
OP_G_DMA_STRIDED = 0x12
OP_G_GEMM        = 0x20
OP_G_EW_ADD      = 0x30
OP_G_EW_MUL      = 0x31
OP_G_EW_SUB      = 0x32
OP_G_RELU        = 0x38
OP_G_SOFTMAX     = 0x40

# Phase 3 opcodes
OP_G_REDUCE_SUM  = 0x50
OP_G_REDUCE_MAX  = 0x51
OP_G_REDUCE_MEAN = 0x52
OP_G_EXP         = 0x58
OP_G_LOG         = 0x59
OP_G_SQRT        = 0x5A
OP_G_RSQRT       = 0x5B
OP_G_GATHER      = 0x60
OP_G_SLICE       = 0x68
OP_G_CONCAT      = 0x69
OP_G_PAD         = 0x6A
OP_G_AVGPOOL2D   = 0x70

# Phase 4 opcodes
OP_G_MAXPOOL2D      = 0x71
OP_G_RESIZE_NEAREST = 0x72
OP_G_PREFETCH       = 0x78
OP_G_EW_MIN         = 0x39
OP_G_EW_MAX         = 0x3A
OP_G_CAST           = 0x7A

# Dtype constants
DTYPE_INT8  = 0x00
DTYPE_FP16  = 0x01
DTYPE_INT32 = 0x02

GFLAG_TRANSPOSE_B = 0x01
GFLAG_BIAS_EN     = 0x02
GFLAG_REQUANT     = 0x04
GFLAG_RELU        = 0x08
# TNP-013 (t70): attention extensions of OP_G_SOFTMAX
GFLAG_CAUSAL_MASK = 0x10

DDR_GRAPH_DATA_BASE = 0x00300000
DDR_GRAPH_IO_BASE   = 0x00400000

# =========================================================================
# Instruction encoding
# =========================================================================
# =========================================================================
# TNP-011 (t59): bit-exact INT8 softmax golden (softmax_engine.sv)
# =========================================================================
# softmax_engine INT8 path:
#   pass 1: row max over signed int8 (reduce_max)
#   pass 2: diff = clamp(int16(x) - int16(max), -128, 127) as int8;
#           exp = EXP_LUT[uint8(diff)] (Q8.8); sum += exp (16-bit addend);
#           r_sum_val = sum[15:0]
#   pass 3: recip = RECIP12[(r_sum_val + 8) >> 4] = round(2^20 / sum)
#           (12-bit index, 4096 x 16 ROM rtl/ops/recip_lut12.sv);
#           out = min(127, (exp * recip + 4096) >> 13)   (round to nearest)
# The golden uses the *actual* RTL ROM tables, parsed from
# rtl/ops/exp_lut.sv and rtl/ops/recip_lut12.sv at runtime.
# TNP-011 (t60): finer reciprocal index and rounding replaced the former
# 8-bit index / >>17 truncation, which amplified small-probability rows.
def _load_rtl_rom(path, n=256):
    rom = [0] * n
    found = 0
    with open(path) as f:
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
        raise RuntimeError("softmax golden: expected %d ROM entries in %s, parsed %d"
                           % (n, path, found))
    return rom


def _softmax_row_rtl(row, exp_rom, recip_rom, scale_q88=256, causal_limit=None):
    """Bit-exact INT8 softmax of one row (matches softmax_engine.sv).

    TNP-013 (t70) attention extensions (must match t69 RTL bit-for-bit):
      * causal_limit: None -> no mask.  Otherwise index > causal_limit is
        masked: it contributes -128 to the pass-1 max (the max starts at
        -128, so masked positions simply cannot win), gets exp = 0 in pass-2
        and is NOT added to the sum, and outputs 0 in pass-3.
      * scale_q88: Q8.8 attention scale (default 256 = 1.0).  For unmasked
        positions the clamp'd difference d is scaled:
        scaled = clamp((d * scale_q88) >> 8, -128, 127)  (arithmetic shift),
        then exp = EXP_LUT[uint8(scaled)].
    With scale_q88 == 256 and causal_limit is None this is identical to the
    original (t60) golden.
    """
    x = [int(v) for v in row]
    L = len(x)
    if L == 0:
        return []
    mx = -128
    for i, v in enumerate(x):
        if causal_limit is not None and i > causal_limit:
            continue                      # masked: counted as -128
        if v > mx:
            mx = v
    exps = []
    acc = 0
    for i, v in enumerate(x):
        if causal_limit is not None and i > causal_limit:
            exps.append(0)                # masked: exp = 0, not in sum
            continue
        d = v - mx
        if d < -128:
            d = -128
        elif d > 127:
            d = 127
        if scale_q88 != 256:
            d = (d * scale_q88) >> 8      # Python >> is arithmetic shift
            if d < -128:
                d = -128
            elif d > 127:
                d = 127
        e = exp_rom[d & 0xFF]
        exps.append(e)
        acc = (acc + e) & 0xFFFFFFFF  # signed 32-bit reduce_sum, exp is >= 0
    r_sum_val = acc & 0xFFFF
    idx = ((r_sum_val + 8) >> 4) & 0xFFF
    recip = recip_rom[idx]
    out = []
    for e in exps:
        prod = (e * recip + 4096) & 0xFFFFFFFF
        val = prod >> 13
        out.append(127 if val > 127 else val)
    return out


def encode_instr(opcode, flags=0, dst=0, src0=0, src1=0, src2=0,
                 imm0=0, imm1=0, imm2=0):
    """Encode a 128-bit (16-byte) graph instruction."""
    word0 = (src0 << 24) | (dst << 16) | (flags << 8) | opcode
    word1 = (imm0 << 16) | (src2 << 8) | src1
    word2 = imm1 & 0xFFFFFFFF
    word3 = imm2 & 0xFFFFFFFF
    return struct.pack('<IIII', word0, word1, word2, word3)


# =========================================================================
# Tensor descriptor encoding (32 bytes)
# =========================================================================
def encode_tdesc(ddr_addr, sram_addr, size_bytes, shape, rank=2, dtype=0, flags=0):
    """Encode a 256-bit (32-byte) tensor descriptor."""
    s = [0, 0, 0, 0]
    for i, v in enumerate(shape[:4]):
        s[i] = v
    buf = struct.pack('<I', ddr_addr)            # [31:0]
    buf += struct.pack('<H', sram_addr & 0xFFFF) # [47:32]
    buf += struct.pack('<H', size_bytes & 0xFFFF) # [63:48]
    buf += struct.pack('<HHHH', s[0], s[1], s[2], s[3]) # shapes
    buf += struct.pack('<BBB', rank, dtype, flags) # rank, dtype, flags
    buf += b'\x00' * 13  # reserved, pad to 32 bytes
    assert len(buf) == 32
    return buf


# =========================================================================
# Quantization helpers
# =========================================================================
def quantize_int8(arr):
    """Symmetric int8 quantization: scale = max(|arr|) / 127"""
    amax = np.max(np.abs(arr))
    if amax < 1e-10:
        return np.zeros_like(arr, dtype=np.int8), 1.0
    scale = amax / 127.0
    q = np.clip(np.round(arr / scale), -128, 127).astype(np.int8)
    return q, scale


def int8_gemm_golden(A_q, B_q, bias_q, scale, shift):
    """INT8 GEMM with INT32 accumulate, then requantize to INT8.
    C = requant(A_q @ B_q + bias_q)
    """
    # A_q: [M, K] int8, B_q: [K, N] int8
    M, K = A_q.shape
    _, N = B_q.shape

    # INT32 accumulate
    acc = np.zeros((M, N), dtype=np.int32)
    for m in range(M):
        for n in range(N):
            s = np.int32(0)
            for k in range(K):
                s += np.int32(A_q[m, k]) * np.int32(B_q[k, n])
            acc[m, n] = s

    # Add bias (broadcast)
    if bias_q is not None:
        for m in range(M):
            for n in range(N):
                acc[m, n] += np.int32(bias_q[n])

    # Requantize: (acc * scale_int) >> shift, round-to-nearest
    result = np.zeros((M, N), dtype=np.int8)
    for m in range(M):
        for n in range(N):
            product = int(acc[m, n]) * int(scale)
            if shift > 0:
                product += (1 << (shift - 1))  # rounding
            shifted = product >> shift
            result[m, n] = np.clip(shifted, -128, 127).astype(np.int8)

    return result


# =========================================================================
# im2col for Conv lowering
# =========================================================================
def im2col(input_data, kh, kw, stride=1, pad=0):
    """Convert [C, H, W] input to [out_h*out_w, C*kh*kw] matrix."""
    C, H, W = input_data.shape
    out_h = (H + 2 * pad - kh) // stride + 1
    out_w = (W + 2 * pad - kw) // stride + 1

    if pad > 0:
        input_data = np.pad(input_data,
                           ((0, 0), (pad, pad), (pad, pad)),
                           mode='constant')

    col = np.zeros((out_h * out_w, C * kh * kw), dtype=input_data.dtype)
    idx = 0
    for i in range(out_h):
        for j in range(out_w):
            patch = input_data[:, i*stride:i*stride+kh, j*stride:j*stride+kw]
            col[idx] = patch.flatten()
            idx += 1
    return col


# =========================================================================
# Memory Planner v2 - First-fit with free list and merge
# =========================================================================
class MemoryPlanner:
    """SRAM allocator with tensor reuse via liveness analysis."""
    def __init__(self, capacity=65536):
        self.capacity = capacity
        self.free_list = []  # list of (offset, size) sorted by offset
        self.bump = 0
        self.allocs = {}     # name -> (offset, size)
        self.peak = 0

    def alloc(self, name, size):
        """Allocate size bytes, 16-byte aligned. Returns offset."""
        size = (size + 15) & ~15  # align to 16 bytes
        # First-fit from free list
        for i, (off, sz) in enumerate(self.free_list):
            if sz >= size:
                self.free_list.pop(i)
                if sz > size:
                    # Return remainder to free list
                    self.free_list.append((off + size, sz - size))
                    self.free_list.sort()
                self.allocs[name] = (off, size)
                return off
        # Bump allocate
        if self.bump + size > self.capacity:
            raise RuntimeError(f"SRAM overflow: need {self.bump + size}, have {self.capacity}")
        off = self.bump
        self.bump += size
        self.peak = max(self.peak, self.bump)
        self.allocs[name] = (off, size)
        return off

    def free(self, name):
        """Return allocation to free list, merge adjacent blocks."""
        if name not in self.allocs:
            return
        off, size = self.allocs.pop(name)
        self.free_list.append((off, size))
        self.free_list.sort()
        # Merge adjacent free blocks
        merged = []
        for foff, fsz in self.free_list:
            if merged and merged[-1][0] + merged[-1][1] == foff:
                merged[-1] = (merged[-1][0], merged[-1][1] + fsz)
            else:
                merged.append((foff, fsz))
        self.free_list = merged


# =========================================================================
# Compiler
# =========================================================================
class GraphCompiler:
    def __init__(self, model_path, use_reuse=True, tiled=False,
                 tile_mt=None, tile_nt=None, tile_max_dim=240):
        # TNP-008 (t39): HBM-backed tiling mode for models whose tensors do not
        # fit in the 64 KB on-chip data SRAM.  When tiled=True compile() takes
        # compile_tiled(): every tensor lives in DDR, GEMMs are split along M
        # and N into tiles that share fixed SRAM offsets, and each C tile is
        # written back to DDR with row-wise DMA_STORE.  The default (tiled=False)
        # path is untouched.
        self.tiled = tiled
        self.tile_mt = tile_mt        # preferred M tile (None -> auto)
        self.tile_nt = tile_nt        # preferred N tile (None -> auto/128)
        self.tile_max_dim = tile_max_dim  # single-GEMM tile-counter limit
        self.tiling_info = None
        self.model = onnx.load(model_path)
        self.model = shape_inference.infer_shapes(self.model)
        self.graph = self.model.graph

        # Initializer lookup
        self.initializers = {}
        for init in self.graph.initializer:
            self.initializers[init.name] = numpy_helper.to_array(init)

        # Shape lookup from value_info + graph inputs/outputs
        self.shapes = {}
        for vi in list(self.graph.value_info) + list(self.graph.input) + list(self.graph.output):
            dims = [d.dim_value for d in vi.type.tensor_type.shape.dim]
            if all(d > 0 for d in dims):
                self.shapes[vi.name] = tuple(dims)

        # DDR allocation
        self.ddr_offset = DDR_GRAPH_DATA_BASE
        self.ddr_allocs = {}  # name -> (offset, size)
        self.ddr_image = bytearray()

        # SRAM allocation
        self.sram_offset = 0
        self.sram_allocs = {}  # name -> (offset, size)

        # Memory planner
        self.use_reuse = use_reuse
        self.mem_planner = MemoryPlanner() if use_reuse else None
        self.sram_no_reuse_offset = 0  # track usage without reuse for stats

        # Tensor descriptors
        self.tdesc_list = []  # list of (name, bytes)
        self.tdesc_id = {}    # name -> index

        # Instructions
        self.instructions = []

        # Track which tensors have valid data in SRAM (skip DMA_LOAD for these)
        self.sram_live = set()

        # TNP-013 (t70): softmax outputs are Q0.7 probabilities; a Gemm whose
        # A operand comes from this set requantizes with shift = 7.
        self.q07_tensors = set()

        # Quantization scales
        self.quant_scales = {}

    def _alloc_ddr(self, name, data_bytes):
        """Allocate DDR space, 64-byte aligned."""
        offset = self.ddr_offset
        # Align to 64 bytes
        offset = (offset + 63) & ~63
        size = len(data_bytes)
        self.ddr_allocs[name] = (offset, size)
        # Extend ddr_image
        needed = (offset - DDR_GRAPH_DATA_BASE) + size
        while len(self.ddr_image) < needed:
            self.ddr_image.extend(b'\x00' * 1024)
        self.ddr_image[offset - DDR_GRAPH_DATA_BASE:
                       offset - DDR_GRAPH_DATA_BASE + size] = data_bytes
        self.ddr_offset = offset + size
        return offset

    def _alloc_sram(self, name, size):
        """Allocate SRAM0 space."""
        # Track non-reuse usage for stats
        self.sram_no_reuse_offset += (size + 15) & ~15

        if self.use_reuse and self.mem_planner is not None:
            offset = self.mem_planner.alloc(name, size)
            self.sram_allocs[name] = (offset, size)
            self.sram_offset = max(self.sram_offset, self.mem_planner.peak)
            return offset
        else:
            if self.sram_offset + size > 65536:
                raise RuntimeError(f"SRAM0 overflow: need {self.sram_offset + size}, have 65536")
            offset = self.sram_offset
            self.sram_allocs[name] = (offset, size)
            self.sram_offset = offset + size
            # Align next alloc to 16 bytes
            self.sram_offset = (self.sram_offset + 15) & ~15
            return offset

    def _free_sram(self, name):
        """Free SRAM allocation (only effective with memory planner)."""
        if self.use_reuse and self.mem_planner is not None:
            self.mem_planner.free(name)

    def _add_tdesc(self, name, ddr_addr, sram_addr, size_bytes, shape, rank=2):
        """Register a tensor descriptor."""
        idx = len(self.tdesc_list)
        self.tdesc_id[name] = idx
        self.tdesc_list.append((name, encode_tdesc(
            ddr_addr, sram_addr, size_bytes, shape, rank)))
        return idx

    def _emit(self, instr_bytes):
        """Emit an instruction."""
        self.instructions.append(instr_bytes)

    def compile(self):
        """Main compilation pipeline."""
        if self.tiled:
            return self.compile_tiled()
        # 1. Topological sort (ONNX graph is already sorted)
        ops = list(self.graph.node)

        # 2. Quantize initializers
        quant_data = {}
        for name, arr in self.initializers.items():
            if arr.size == 0:
                # empty initializers (e.g. Resize roi/scales when sizes is
                # given) carry no data: keep as-is, nothing to quantize
                quant_data[name] = arr
                self.quant_scales[name] = 1.0
            elif arr.dtype in (np.float32, np.float64):
                q, scale = quantize_int8(arr.flatten().astype(np.float32))
                quant_data[name] = q.reshape(arr.shape)
                self.quant_scales[name] = scale
            elif arr.dtype == np.int64:
                # Shape tensors (for Reshape) - keep as-is
                quant_data[name] = arr
                self.quant_scales[name] = 1.0
            else:
                quant_data[name] = arr
                self.quant_scales[name] = 1.0

        # 3. Allocate DDR for weights/biases
        for name, arr in quant_data.items():
            if arr.dtype == np.int64 or arr.size == 0:
                continue  # skip shape constants / empty tensors
            data = arr.astype(np.int8).tobytes()
            self._alloc_ddr(name, data)

        # 4. Allocate input in DDR
        input_name = self.graph.input[0].name
        input_shape = self.shapes.get(input_name, (1,))
        input_size = int(np.prod(input_shape))
        # Quantize input (use small random for testing)
        np.random.seed(99)
        input_fp = np.random.randn(*input_shape).astype(np.float32) * 0.5
        input_q, input_scale = quantize_int8(input_fp)
        self.quant_scales[input_name] = input_scale
        quant_data[input_name] = input_q

        input_ddr_offset = self._alloc_ddr(input_name, input_q.tobytes())

        # 5. Allocate SRAM and create tensor descriptors
        # Process ops to determine what needs to be in SRAM
        tensor_shapes = dict(self.shapes)

        # Allocate SRAM for input
        input_sram = self._alloc_sram(input_name, input_size)
        self._add_tdesc(input_name, input_ddr_offset, input_sram,
                       input_size, list(input_shape), len(input_shape))

        # 6. Liveness analysis for memory reuse
        # Compute last_use[tensor_name] = last op index that reads it
        last_use = {}
        output_name_graph = self.graph.output[0].name
        for op_idx, op in enumerate(ops):
            for inp_name in op.input:
                if inp_name not in self.initializers:
                    last_use[inp_name] = op_idx

        # 7. Lower ops
        current_data = {input_name: quant_data[input_name]}

        for op_idx, op in enumerate(ops):
            op_type = op.op_type

            if op_type == 'Gemm':
                self._lower_gemm(op, quant_data, current_data, tensor_shapes)
            elif op_type == 'Relu':
                self._lower_relu(op, quant_data, current_data, tensor_shapes)
            elif op_type == 'Conv':
                self._lower_conv(op, quant_data, current_data, tensor_shapes)
            elif op_type in ('Reshape', 'Flatten'):
                self._lower_reshape(op, quant_data, current_data, tensor_shapes)
            elif op_type in ('ReduceSum', 'ReduceMax', 'ReduceMean'):
                self._lower_reduce(op, quant_data, current_data, tensor_shapes)
            elif op_type == 'Exp':
                self._lower_math(op, quant_data, current_data, tensor_shapes, OP_G_EXP)
            elif op_type == 'Log':
                self._lower_math(op, quant_data, current_data, tensor_shapes, OP_G_LOG)
            elif op_type == 'Sqrt':
                self._lower_math(op, quant_data, current_data, tensor_shapes, OP_G_SQRT)
            elif op_type == 'Reciprocal':
                self._lower_math(op, quant_data, current_data, tensor_shapes, OP_G_RSQRT)
            elif op_type == 'Gather':
                self._lower_gather(op, quant_data, current_data, tensor_shapes)
            elif op_type == 'Slice':
                self._lower_slice(op, quant_data, current_data, tensor_shapes)
            elif op_type == 'Concat':
                self._lower_concat(op, quant_data, current_data, tensor_shapes)
            elif op_type == 'BatchNormalization':
                self._lower_batchnorm(op, quant_data, current_data, tensor_shapes)
            elif op_type == 'AveragePool':
                self._lower_avgpool2d(op, quant_data, current_data, tensor_shapes)
            elif op_type == 'MaxPool':
                self._lower_maxpool2d(op, quant_data, current_data, tensor_shapes)
            elif op_type == 'Pad':
                self._lower_pad(op, quant_data, current_data, tensor_shapes)
            elif op_type == 'Resize':
                self._lower_resize_nearest(op, quant_data, current_data, tensor_shapes)
            elif op_type == 'Clip':
                self._lower_clip(op, quant_data, current_data, tensor_shapes)
            elif op_type == 'Softmax':
                self._lower_softmax(op, quant_data, current_data, tensor_shapes)
            elif op_type == 'Cast':
                self._lower_cast(op, quant_data, current_data, tensor_shapes)
            else:
                print(f"WARNING: Unsupported op '{op_type}', skipping")

            # Free tensors whose last use is this op (skip graph output)
            if self.use_reuse:
                for inp_name in op.input:
                    if (inp_name in last_use and
                        last_use[inp_name] == op_idx and
                        inp_name != output_name_graph and
                        inp_name in self.sram_allocs):
                        self._free_sram(inp_name)

        # 8. DMA_STORE output
        output_name = self.graph.output[0].name
        if output_name in self.tdesc_id:
            out_id = self.tdesc_id[output_name]
            # Update the output tensor descriptor DDR addr to IO base
            out_sram, out_size = self.sram_allocs[output_name]
            out_shape = tensor_shapes.get(output_name, (1,))
            # Re-create descriptor with IO base
            self.tdesc_list[out_id] = (output_name, encode_tdesc(
                DDR_GRAPH_IO_BASE, out_sram, out_size,
                list(out_shape), len(out_shape)))

            self._emit(encode_instr(OP_G_DMA_STORE, src0=out_id))

        # 8. END instruction
        self._emit(encode_instr(OP_G_END))

        # 9. Compute golden output
        golden = self._compute_golden(ops, quant_data, current_data, tensor_shapes)

        return golden

    # =====================================================================
    # TNP-008 (t39): tiled (HBM-backed) compilation for > 64 KB models
    # =====================================================================
    @staticmethod
    def _align16(v):
        return (v + 15) & ~15

    def _tile_select(self, M, N, K, has_bias=True, tiled_bias=False):
        """Pick (Mt, Nt) for one Gemm: A_tile (Mt*K), B_tile (Nt*K), C_tile
        (Mt*Nt) and the bias tile (Mt*Nt) share fixed SRAM offsets and must fit
        in 64 KB.  Mt/Nt also stay inside the per-GEMM tile-counter limit
        (tile_max_dim; 240 for the 4-bit counters).  K is never tiled: the
        hardware cannot accumulate across instructions.

        Descriptor budget: the tensor table holds 256 entries.  Each (m,n) tile
        needs a B and a C descriptor plus (with M tiling, partial-N tiles) one
        store descriptor per row, so a small Nt on a big batch can overflow the
        table.  When the preferred Nt would exceed the budget, Nt is grown
        (fewer n-tiles) as far as the SRAM footprint allows.

        Cycle budget: the graph dispatcher raises GERR_TIMEOUT when one op waits
        more than MAX_CYCLES_PER_OP = 1,000,000 cycles (graph_dispatch.sv), so a
        single GEMM instruction must finish inside that window.  The estimate
        below is calibrated on hw_emu measurements (~900 cycles per 16x16x16
        tile for M=1, ~3,000 for a full tile with K accumulation) and, when a
        tile would exceed CYCLE_BUDGET, the M tile is halved (Mt >= 16)."""
        max_dim = self.tile_max_dim
        if K > max_dim:
            raise RuntimeError(
                "tiled GEMM: K=%d exceeds the single-GEMM limit %d (4-bit tile "
                "counters; enable an 8-bit-counter RTL for larger K)"
                % (K, max_dim))
        mt_pref = self.tile_mt if self.tile_mt else min(M, 32)
        nt_pref = self.tile_nt if self.tile_nt else min(N, 128)

        def foot_of(Mt, nt):
            a = self._align16(Mt * K)
            b = self._align16(nt * K)
            c = self._align16(Mt * nt)
            bb = self._align16(Mt * nt)
            return a + b + c + bb

        def fits(Mt, nt):
            return (foot_of(Mt, nt) <= 65536 - 1024 and
                    Mt * K <= 0xFFFF and nt * K <= 0xFFFF and
                    Mt * nt <= 0xFFFF)

        def td_est(Mt, nt):
            n = (M + Mt - 1) // Mt          # one A descriptor per m-tile
            for m0 in range(0, M, Mt):
                m_cur = min(Mt, M - m0)
                for n0 in range(0, N, nt):
                    n_cur = min(nt, N - n0)
                    n += 2                   # B, C
                    if has_bias:
                        if m_cur == 1 or tiled_bias:
                            n += 1
                        else:
                            n += m_cur
                    n += 1 if n_cur >= N else m_cur
            return n

        def instr_cost(m_cur, n_cur):
            mt = (m_cur + 15) // 16
            nt = (n_cur + 15) // 16
            kt = (K + 15) // 16
            c = 0
            for mi in range(mt):
                me = min(16, m_cur - 16 * mi)
                for ni in range(nt):
                    ne = min(16, n_cur - 16 * ni)
                    for ki in range(kt):
                        ke = min(16, K - 16 * ki)
                        c += 3 * me * ke + 3 * ne * ke + 5 * me * ne + ke + 64
            return c

        def cycle_est(Mt, nt):
            worst = 0
            for m0 in range(0, M, Mt):
                m_cur = min(Mt, M - m0)
                for n0 in range(0, N, nt):
                    n_cur = min(nt, N - n0)
                    worst = max(worst, instr_cost(m_cur, n_cur))
            return worst

        TD_BUDGET = 256 - 8                   # leave room for input/output TDs
        CYCLE_BUDGET = 850000                 # < MAX_CYCLES_PER_OP = 1,000,000
        Mt = max(1, min(M, mt_pref, max_dim))
        nt_pref_eff = max(1, min(N, nt_pref, max_dim))

        while True:
            nt = nt_pref_eff
            while nt >= 1 and not fits(Mt, nt):
                nt = nt - 16 if nt > 16 else nt - 1
            if nt < 1:
                raise RuntimeError("tiled GEMM: cannot fit A/B/C/bias tiles for "
                                   "M=%d N=%d K=%d into 64 KB SRAM" % (M, N, K))
            if td_est(Mt, nt) > TD_BUDGET:
                nt2 = nt + 16
                found = False
                while nt2 <= min(N, max_dim):
                    if fits(Mt, nt2) and td_est(Mt, nt2) <= TD_BUDGET:
                        nt = nt2
                        found = True
                        break
                    nt2 += 16
                if not found:
                    raise RuntimeError(
                        "tiled GEMM: M=%d N=%d K=%d needs %d descriptors (> %d); "
                        "raise --tile-mt or --tile-nt, or split the layer"
                        % (M, N, K, td_est(Mt, nt), TD_BUDGET))
            if cycle_est(Mt, nt) <= CYCLE_BUDGET:
                return Mt, nt, foot_of(Mt, nt)
            # one GEMM instruction would exceed the 1M-cycle per-op timeout:
            # shrink the M tile (Mt >= 16) and retry with a fresh Nt fit
            Mt2 = max(16, (Mt // 2) // 16 * 16) if Mt > 16 else 0
            if Mt2 == 0 or Mt2 >= Mt:
                raise RuntimeError(
                    "tiled GEMM: M=%d N=%d K=%d cannot meet the 1M-cycle per-op "
                    "budget at Mt=16 (est %d cycles); K is not tiled - split "
                    "the layer" % (M, N, K, cycle_est(Mt, nt)))
            Mt = Mt2

    def compile_tiled(self):
        """HBM-backed tiled compile.  Restricted to Gemm (+bias, +fused Relu)
        chains -- the shape of the large MLP models this mode targets."""
        ops = list(self.graph.node)

        # 1. Quantize initializers (same rule as the default path)
        quant_data = {}
        for name, arr in self.initializers.items():
            if arr.size == 0:
                # empty initializers (e.g. Resize roi/scales when sizes is
                # given) carry no data: keep as-is, nothing to quantize
                quant_data[name] = arr
                self.quant_scales[name] = 1.0
            elif arr.dtype in (np.float32, np.float64):
                q, scale = quantize_int8(arr.flatten().astype(np.float32))
                quant_data[name] = q.reshape(arr.shape)
                self.quant_scales[name] = scale
            elif arr.dtype == np.int64:
                quant_data[name] = arr
                self.quant_scales[name] = 1.0
            else:
                quant_data[name] = arr
                self.quant_scales[name] = 1.0

        # 2. DDR for weights/biases
        for name, arr in quant_data.items():
            if arr.dtype == np.int64 or arr.size == 0:
                continue
            self._alloc_ddr(name, arr.astype(np.int8).tobytes())

        # 3. DDR for the graph input (same deterministic pattern as default)
        input_name = self.graph.input[0].name
        input_shape = self.shapes.get(input_name, (1,))
        input_size = int(np.prod(input_shape))
        np.random.seed(99)
        input_fp = np.random.randn(*input_shape).astype(np.float32) * 0.5
        input_q, input_scale = quantize_int8(input_fp)
        self.quant_scales[input_name] = input_scale
        quant_data[input_name] = input_q
        input_ddr = self._alloc_ddr(input_name, input_q.tobytes())
        tensor_shapes = dict(self.shapes)
        tensor_ddr = {input_name: input_ddr}
        self._add_tdesc(input_name, input_ddr, 0, input_size,
                        list(input_shape), len(input_shape))

        # 4. Which Relu nodes can be fused into the producing Gemm's tiles?
        consumers = {}
        for op in ops:
            for nm in op.input:
                consumers.setdefault(nm, []).append(op)
        producers = {}
        for op in ops:
            if op.op_type == 'Gemm':
                producers[op.output[0]] = op
        relu_fused = set()
        for op in ops:
            if op.op_type == 'Relu':
                src = op.input[0]
                if (src in producers and
                        len(consumers.get(src, [])) == 1):
                    relu_fused.add(id(op))

        output_name = self.graph.output[0].name
        peak_sram = 0
        gemm_idx = 0
        tile_log = []

        for op in ops:
            if op.op_type == 'Relu':
                if id(op) in relu_fused:
                    continue
                raise RuntimeError(
                    "tiled mode supports Relu only directly after a Gemm")
            if op.op_type != 'Gemm':
                raise RuntimeError(
                    "tiled mode supports only Gemm/Relu (got %s)" % op.op_type)

            in_name = op.input[0]
            w_name = op.input[1]
            bias_name = op.input[2] if len(op.input) > 2 else None
            out_name = op.output[0]
            transB = 0
            for attr in op.attribute:
                if attr.name == 'transB':
                    transB = attr.i
            W = quant_data[w_name]
            if transB:
                N, K = W.shape
            else:
                K, N = W.shape
            in_shape = tensor_shapes.get(in_name, (1, K))
            M = in_shape[0] if len(in_shape) > 1 else 1
            if not transB:
                raise RuntimeError(
                    "tiled mode expects transB=1 weights (got transB=0)")

            # output DDR: graph output goes to the IO base, intermediates to
            # the data region (zero-filled in ddr_image; the kernel writes them)
            if out_name == output_name:
                out_ddr = DDR_GRAPH_IO_BASE
            else:
                out_ddr = self._alloc_ddr(out_name, b'\x00' * (M * N))
            tensor_ddr[out_name] = out_ddr
            tensor_shapes[out_name] = (M, N)

            fuse_relu = False
            for nxt in consumers.get(out_name, []):
                if nxt.op_type == 'Relu' and id(nxt) in relu_fused:
                    fuse_relu = True
                    # fused in place: the Relu output uses the same DDR as the
                    # Gemm output (relu is applied on the C tile before store)
                    tensor_ddr[nxt.output[0]] = out_ddr
                    tensor_shapes[nxt.output[0]] = (M, N)

            # tile selection first: bias layout below depends on Mt / Nt
            has_bias = bool(bias_name and bias_name in quant_data)
            Mt0 = max(1, min(M, (self.tile_mt if self.tile_mt else min(M, 32)),
                            self.tile_max_dim))
            tiled_bias = has_bias and Mt0 > 1 and M > 1   # m_cur > 1 tiles
            # K tiling (TNP-009 #2): when K exceeds the single-GEMM limit
            # (tile_max_dim) - or the single-command tiles do not fit - split K
            # into segments and accumulate across commands in the ACC SRAM
            # (FLAG_ACC_NO_STORE = bit7 / FLAG_ACCUMULATE = bit5, t43 RTL).
            # There is only one 16x16 accumulator, so every output tile is at
            # most 16x16 and all K segments of a tile share that M/N.
            ksplit = K > self.tile_max_dim
            if not ksplit:
                try:
                    Mt, Nt, foot = self._tile_select(M, N, K, has_bias=has_bias,
                                                     tiled_bias=tiled_bias)
                except RuntimeError:
                    ksplit = True
            if ksplit:
                Mt = min(16, M, self.tile_max_dim)
                Nt = min(16, N, self.tile_max_dim)
                Kseg_cap = min(self.tile_max_dim, K)
                segs = []
                k0 = 0
                while k0 < K:
                    ks = min(Kseg_cap, K - k0)
                    segs.append((k0, ks))
                    k0 += ks
                m_max = min(Mt, M)
                n_max = min(Nt, N)
                foot = max(self._align16(m_max * ks) +
                           self._align16(ks * n_max) +
                           2 * self._align16(m_max * n_max)
                           for (_, ks) in segs)
                tiled_bias = has_bias and Mt > 1 and M > 1
            else:
                segs = None
            peak_sram = max(peak_sram, foot)
            self.sram_offset = peak_sram

            # broadcast bias [M, N] in DDR; with M tiling also a tile-major
            # copy whose [m_cur, n_cur] blocks are contiguous so one DMA_LOAD
            # fetches a whole bias tile
            bias_bcast_ddr = None
            bias_tiled_ddr = None
            bias_tile_off = {}
            if has_bias:
                bias_q = quant_data[bias_name].flatten().astype(np.int8)
                bcast = np.tile(bias_q, M).reshape(M, N).astype(np.int8)
                bcast_name = bias_name + '_bcast'
                if bcast_name not in self.ddr_allocs:
                    self._alloc_ddr(bcast_name, bcast.tobytes())
                bias_bcast_ddr = self.ddr_allocs[bcast_name][0]
                if tiled_bias:
                    blocks = bytearray()
                    for m0 in range(0, M, Mt):
                        m_cur = min(Mt, M - m0)
                        for n0 in range(0, N, Nt):
                            n_cur = min(Nt, N - n0)
                            bias_tile_off[(m0, n0)] = len(blocks)
                            blocks += bcast[m0:m0 + m_cur, n0:n0 + n_cur].tobytes()
                    bt_name = bias_name + '_btile'
                    if bt_name not in self.ddr_allocs:
                        bias_tiled_ddr = self._alloc_ddr(bt_name, bytes(blocks))
                    else:
                        bias_tiled_ddr = self.ddr_allocs[bt_name][0]

            # fixed SRAM tile offsets, reused by every (m,n) tile of this Gemm
            off_a = 0
            off_b = self._align16(Mt * K)
            off_c = off_b + self._align16(Nt * K)
            off_bias = off_c + self._align16(Mt * Nt)

            shift = max(0, int(math.ceil(math.log2(max(K, 1)))))
            imm0 = (1 & 0xFF) | ((shift & 0xFF) << 8)
            flags = GFLAG_REQUANT | GFLAG_TRANSPOSE_B

            n_tiles = 0
            nseg = 1
            flags_seq = ['0x%02x' % flags]
            a_source = 'rows (ddr_A + m0*K), contiguous'
            b_layout = 'rows of W [N,K] + TRANSPOSE_B' if True else ''

            if ksplit:
                # -----------------------------------------------------------------
                # K-split emission: per (m0,n0) 16x16 tile, nseg segments of
                #   DMA_LOAD A chunk -> DMA_LOAD B chunk -> GEMM
                # then bias EW_ADD / RELU / DMA_STORE once.
                # A chunk: [m_cur][Kseg] contiguous -> pre-built chunk-major A
                #   mirror in DDR when A is known at compile time (initializer
                #   or the compiler-generated input); for runtime A (a hidden
                #   layer) one DMA_LOAD per row.
                # B chunk: weights are rearranged in DDR to K-major [Kseg][n_cur]
                #   blocks, so TRANSPOSE_B is not set and one DMA_LOAD fetches
                #   the whole chunk.
                # -----------------------------------------------------------------
                m_max = min(Mt, M)
                n_max = min(Nt, N)
                ks_max = max(ks for (_, ks) in segs)
                off_a = 0
                off_b = self._align16(m_max * ks_max)
                off_c = off_b + self._align16(ks_max * n_max)
                off_bias = off_c + self._align16(m_max * n_max)
                nseg = len(segs)
                shift = max(0, int(math.ceil(math.log2(max(K, 1)))))
                imm0 = (1 & 0xFF) | ((shift & 0xFF) << 8)

                # flags per segment: only the last stores (requant); first
                # starts a new sum (NO_STORE, ACCUMULATE=0); middle adds and
                # keeps the sum (ACCUMULATE|NO_STORE)
                flags_seq = []
                for si in range(nseg):
                    fl = GFLAG_REQUANT
                    if nseg > 1:
                        if si > 0:
                            fl |= 0x20          # FLAG_ACCUMULATE
                        if si < nseg - 1:
                            fl |= 0x80          # FLAG_ACC_NO_STORE
                    flags_seq.append('0x%02x' % fl)

                # A chunk-major mirror (compile-time-known A only)
                a_known = in_name in quant_data
                a_ktile_ddr = None
                a_ktile_off = {}
                if a_known:
                    A_data = np.asarray(quant_data[in_name]).reshape(M, K).astype(np.int8)
                    ablocks = bytearray()
                    for m0 in range(0, M, Mt):
                        m_cur = min(Mt, M - m0)
                        for (k0, ks) in segs:
                            a_ktile_off[(m0, k0)] = len(ablocks)
                            ablocks += A_data[m0:m0 + m_cur, k0:k0 + ks].tobytes()
                    a_name = in_name + '_ktile'
                    if a_name not in self.ddr_allocs:
                        a_ktile_ddr = self._alloc_ddr(a_name, bytes(ablocks))
                    else:
                        a_ktile_ddr = self.ddr_allocs[a_name][0]
                    a_source = 'chunk-major DDR mirror [m_cur][Kseg]'
                else:
                    a_source = 'per-row DMA_LOAD (runtime A)'

                # W K-major mirror: [K][N] -> blocks [Kseg][n_cur] per (n0, seg)
                W_kn = np.asarray(quant_data[w_name]).reshape(N, K).astype(np.int8).T
                wblocks = bytearray()
                w_ktile_off = {}
                for n0 in range(0, N, Nt):
                    n_cur = min(Nt, N - n0)
                    for (k0, ks) in segs:
                        w_ktile_off[(n0, k0)] = len(wblocks)
                        wblocks += W_kn[k0:k0 + ks, n0:n0 + n_cur].tobytes()
                w_kt_name = w_name + '_kn'
                if w_kt_name not in self.ddr_allocs:
                    w_ktile_ddr = self._alloc_ddr(w_kt_name, bytes(wblocks))
                else:
                    w_ktile_ddr = self.ddr_allocs[w_kt_name][0]
                b_layout = 'K-major [Kseg][n_cur] mirror, no TRANSPOSE_B'

                for m0 in range(0, M, Mt):
                    m_cur = min(Mt, M - m0)
                    for n0 in range(0, N, Nt):
                        n_cur = min(Nt, N - n0)
                        c_td = self._add_tdesc(
                            "T%d_C_m%d_n%d" % (gemm_idx, m0, n0),
                            0, off_c, m_cur * n_cur, [m_cur, n_cur])
                        for si, (k0, ks) in enumerate(segs):
                            if a_known:
                                a_td = self._add_tdesc(
                                    "T%d_A_m%d_k%d" % (gemm_idx, m0, k0),
                                    a_ktile_ddr + a_ktile_off[(m0, k0)], off_a,
                                    m_cur * ks, [m_cur, ks])
                                self._emit(encode_instr(OP_G_DMA_LOAD, src0=a_td))
                            else:
                                for r in range(m_cur):
                                    a_td = self._add_tdesc(
                                        "T%d_A_m%d_k%d_r%d" % (gemm_idx, m0, k0, r),
                                        tensor_ddr[in_name] + (m0 + r) * K + k0,
                                        off_a + r * ks, ks, [1, ks])
                                    self._emit(encode_instr(OP_G_DMA_LOAD, src0=a_td))
                            b_td = self._add_tdesc(
                                "T%d_B_n%d_k%d" % (gemm_idx, n0, k0),
                                w_ktile_ddr + w_ktile_off[(n0, k0)], off_b,
                                ks * n_cur, [ks, n_cur])
                            self._emit(encode_instr(OP_G_DMA_LOAD, src0=b_td))
                            self._emit(encode_instr(OP_G_GEMM,
                                                    flags=int(flags_seq[si], 16),
                                                    src0=a_td, src1=b_td,
                                                    dst=c_td, imm0=imm0))
                        # bias / relu / store once per output tile
                        if bias_bcast_ddr is not None:
                            if m_cur == 1:
                                bs_td = self._add_tdesc(
                                    "T%d_Bb_m%d_n%d" % (gemm_idx, m0, n0),
                                    bias_bcast_ddr + m0 * N + n0, off_bias,
                                    n_cur, [1, n_cur])
                                self._emit(encode_instr(OP_G_DMA_LOAD, src0=bs_td))
                            elif bias_tiled_ddr is not None:
                                bs_td = self._add_tdesc(
                                    "T%d_Bb_m%d_n%d" % (gemm_idx, m0, n0),
                                    bias_tiled_ddr + bias_tile_off[(m0, n0)],
                                    off_bias, m_cur * n_cur, [m_cur, n_cur])
                                self._emit(encode_instr(OP_G_DMA_LOAD, src0=bs_td))
                            else:
                                for r in range(m_cur):
                                    bs_td = self._add_tdesc(
                                        "T%d_Bb_m%d_n%d_r%d" % (gemm_idx, m0, n0, r),
                                        bias_bcast_ddr + (m0 + r) * N + n0,
                                        off_bias + r * n_cur, n_cur, [1, n_cur])
                                    self._emit(encode_instr(OP_G_DMA_LOAD, src0=bs_td))
                            self._emit(encode_instr(OP_G_EW_ADD, src0=c_td,
                                                    src1=bs_td, dst=c_td))
                        if fuse_relu:
                            self._emit(encode_instr(OP_G_RELU, src0=c_td, dst=c_td))
                        if n_cur == N:
                            st_td = self._add_tdesc(
                                "T%d_S_m%d_n%d" % (gemm_idx, m0, n0),
                                out_ddr + m0 * N, off_c, m_cur * N, [m_cur, N])
                            self._emit(encode_instr(OP_G_DMA_STORE, src0=st_td))
                        else:
                            for r in range(m_cur):
                                st_td = self._add_tdesc(
                                    "T%d_S_m%d_n%d_r%d" % (gemm_idx, m0, n0, r),
                                    out_ddr + (m0 + r) * N + n0,
                                    off_c + r * n_cur, n_cur, [1, n_cur])
                                self._emit(encode_instr(OP_G_DMA_STORE, src0=st_td))
                        n_tiles += 1
            else:
                for m0 in range(0, M, Mt):
                    m_cur = min(Mt, M - m0)
                    # A_tile: rows m0.. of A [M,K]; the K columns are the full width
                    # so these rows are contiguous in DDR
                    a_td = self._add_tdesc(
                        "T%d_A_m%d" % (gemm_idx, m0),
                        tensor_ddr[in_name] + m0 * K, off_a, m_cur * K,
                        [m_cur, K])
                    self._emit(encode_instr(OP_G_DMA_LOAD, src0=a_td))
                    for n0 in range(0, N, Nt):
                        n_cur = min(Nt, N - n0)
                        # B_tile: rows n0.. of W [N,K] (transB=1), contiguous in DDR
                        b_td = self._add_tdesc(
                            "T%d_B_m%d_n%d" % (gemm_idx, m0, n0),
                            self.ddr_allocs[w_name][0] + n0 * K, off_b, n_cur * K,
                            [n_cur, K])
                        self._emit(encode_instr(OP_G_DMA_LOAD, src0=b_td))
                        # C_tile: [m_cur, n_cur] in SRAM
                        c_td = self._add_tdesc(
                            "T%d_C_m%d_n%d" % (gemm_idx, m0, n0),
                            0, off_c, m_cur * n_cur, [m_cur, n_cur])
                        self._emit(encode_instr(OP_G_GEMM, flags=flags,
                                                src0=a_td, src1=b_td, dst=c_td,
                                                imm0=imm0))
                        # bias: broadcast tile [m_cur, n_cur] from DDR
                        if bias_bcast_ddr is not None:
                            if m_cur == 1:
                                bs_td = self._add_tdesc(
                                    "T%d_Bb_m%d_n%d" % (gemm_idx, m0, n0),
                                    bias_bcast_ddr + m0 * N + n0, off_bias,
                                    n_cur, [1, n_cur])
                                self._emit(encode_instr(OP_G_DMA_LOAD, src0=bs_td))
                            elif bias_tiled_ddr is not None:
                                bs_td = self._add_tdesc(
                                    "T%d_Bb_m%d_n%d" % (gemm_idx, m0, n0),
                                    bias_tiled_ddr + bias_tile_off[(m0, n0)],
                                    off_bias, m_cur * n_cur, [m_cur, n_cur])
                                self._emit(encode_instr(OP_G_DMA_LOAD, src0=bs_td))
                            else:
                                for r in range(m_cur):
                                    bs_td = self._add_tdesc(
                                        "T%d_Bb_m%d_n%d_r%d" % (gemm_idx, m0, n0, r),
                                        bias_bcast_ddr + (m0 + r) * N + n0,
                                        off_bias + r * n_cur, n_cur, [1, n_cur])
                                    self._emit(encode_instr(OP_G_DMA_LOAD, src0=bs_td))
                            self._emit(encode_instr(OP_G_EW_ADD, src0=c_td,
                                                    src1=bs_td, dst=c_td))
                        if fuse_relu:
                            self._emit(encode_instr(OP_G_RELU, src0=c_td, dst=c_td))
                        # store C_tile back to DDR [M,N]
                        if n_cur == N:
                            # full-width tile: m_cur rows are contiguous in DDR
                            st_td = self._add_tdesc(
                                "T%d_S_m%d_n%d" % (gemm_idx, m0, n0),
                                out_ddr + m0 * N, off_c, m_cur * N, [m_cur, N])
                            self._emit(encode_instr(OP_G_DMA_STORE, src0=st_td))
                            stores = 1
                        else:
                            # partial N tile: C in DDR is [M,N] row-major, so store
                            # one row at a time (Nt bytes at ddr_C + (m0+r)*N + n0)
                            stores = 0
                            for r in range(m_cur):
                                st_td = self._add_tdesc(
                                    "T%d_S_m%d_n%d_r%d" % (gemm_idx, m0, n0, r),
                                    out_ddr + (m0 + r) * N + n0,
                                    off_c + r * n_cur, n_cur, [1, n_cur])
                                self._emit(encode_instr(OP_G_DMA_STORE, src0=st_td))
                                stores += 1
                        n_tiles += 1
            m_blocks = int((M + Mt - 1) // Mt)
            n_blocks = int((N + Nt - 1) // Nt)
            tile_log.append({
                'gemm': gemm_idx, 'M': int(M), 'N': int(N), 'K': int(K),
                'Mt': int(Mt), 'Nt': int(Nt),
                'm_tiles': m_blocks, 'n_tiles': n_blocks,
                'm_blocks': m_blocks, 'n_blocks': n_blocks,
                'tile_sram_bytes': int(foot),
                'bias': bias_bcast_ddr is not None,
                'bias_tile': ('none' if bias_bcast_ddr is None else
                              ('tiled' if bias_tiled_ddr is not None
                               else ('row' if Mt > 1 else 'single'))),
                'fused_relu': bool(fuse_relu),
                'store': ('contiguous' if Nt >= N else
                          ('per-row x%d' % int(min(Mt, N)) if Mt > 1 else 'per-row')),
                'ksplit': bool(ksplit),
                'k_segments': int(len(segs) if ksplit else 1),
                'k_seg_sizes': ([int(ks) for (_, ks) in segs] if ksplit else [int(K)]),
                'flags_seq': flags_seq,
                'a_source': a_source,
                'b_layout': b_layout,
            })
            gemm_idx += 1

        # graph output descriptor (host reads ddr_addr/size_bytes from it)
        out_shape = tensor_shapes.get(output_name, (1, 1))
        out_size = int(np.prod(out_shape))
        self._add_tdesc(output_name, DDR_GRAPH_IO_BASE, 0, out_size,
                        list(out_shape), len(out_shape))

        self._emit(encode_instr(OP_G_END))
        if len(self.instructions) > 1024:
            raise RuntimeError(
                "tiled program has %d instructions (program SRAM holds 1024)"
                % len(self.instructions))
        if len(self.tdesc_list) > 256:
            raise RuntimeError(
                "tiled program has %d descriptors (tensor table holds 256)"
                % len(self.tdesc_list))

        self.tiling_info = {
            'enabled': True,
            'max_dim': int(self.tile_max_dim),
            'peak_tile_sram_bytes': int(peak_sram),
            'num_instructions': len(self.instructions),
            'num_descriptors': len(self.tdesc_list),
            'gemms': tile_log,
        }
        self.sram_offset = peak_sram

        golden = self._compute_golden(ops, quant_data, {}, tensor_shapes)
        return golden

    def _lower_gemm(self, op, quant_data, current_data, tensor_shapes):
        """Lower Gemm op: DMA_LOAD weight, DMA_LOAD bias, GEMM, EW_ADD bias."""
        input_name = op.input[0]
        weight_name = op.input[1]
        bias_name = op.input[2] if len(op.input) > 2 else None
        output_name = op.output[0]

        # Get transB attribute
        transB = 0
        for attr in op.attribute:
            if attr.name == 'transB':
                transB = attr.i

        # Weight shape
        # TNP-013 (t70): operand B may be an activation tensor (attention
        # Q@K^T, P@V) instead of an initializer.  Then B must already be live
        # in SRAM with its own descriptor (no DMA_LOAD for B).
        b_is_initializer = weight_name in quant_data
        if b_is_initializer:
            W = quant_data[weight_name]
            if transB:
                # W is [N, K], GEMM computes input @ W^T = [M, K] @ [K, N]
                N, K = W.shape
            else:
                K, N = W.shape
        else:
            if (weight_name not in self.sram_live or
                    weight_name not in self.tdesc_id):
                raise RuntimeError(
                    "Gemm: operand B '%s' is neither an initializer nor a "
                    "live SRAM tensor" % weight_name)
            b_shape = tuple(tensor_shapes.get(weight_name, (1,)))
            if len(b_shape) != 2:
                raise RuntimeError(
                    "Gemm: activation B '%s' must be 2-D, got shape %s"
                    % (weight_name, b_shape))
            if transB:
                N, K = b_shape
            else:
                K, N = b_shape

        # Input shape: [M, K]
        in_sram, in_size = self.sram_allocs[input_name]
        in_shape = tensor_shapes.get(input_name, (1, K))
        M = in_shape[0] if len(in_shape) > 1 else 1
        if len(in_shape) == 2 and int(in_shape[1]) != int(K):
            raise RuntimeError(
                "Gemm: A shape %s incompatible with B (K=%d, N=%d, transB=%d)"
                % (in_shape, K, N, transB))

        if b_is_initializer:
            # Allocate SRAM for weight
            w_size = W.size
            w_sram = self._alloc_sram(weight_name, w_size)
            w_ddr = self.ddr_allocs[weight_name][0]

            # Weight needs to be stored as [K, N] for non-transposed GEMM
            # If transB=1, weight is [N, K] and we use TRANSPOSE_B flag
            if transB:
                # Store weight as [N, K] in row-major, use transpose flag
                w_shape = [N, K]
            else:
                w_shape = [K, N]

            w_id = self._add_tdesc(weight_name, w_ddr, w_sram, w_size, w_shape)

            # DMA_LOAD weight
            self._emit(encode_instr(OP_G_DMA_LOAD, src0=w_id))
            self.sram_live.add(weight_name)
        else:
            # activation B: already in SRAM with a valid descriptor
            w_id = self.tdesc_id[weight_name]

        # DMA_LOAD input (only if not already in SRAM from a previous op)
        in_id = self.tdesc_id[input_name]
        if input_name not in self.sram_live:
            self._emit(encode_instr(OP_G_DMA_LOAD, src0=in_id))
            self.sram_live.add(input_name)

        # Allocate output SRAM
        out_size = M * N
        out_sram = self._alloc_sram(output_name, out_size)
        out_shape = [M, N]
        tensor_shapes[output_name] = tuple(out_shape)
        out_ddr = DDR_GRAPH_IO_BASE  # placeholder
        out_id = self._add_tdesc(output_name, out_ddr, out_sram, out_size, out_shape)

        # Compute requant params
        # TNP-013 (t70): if A comes from a softmax (Q0.7 probabilities), the
        # accumulator is Q0.7 * INT8 -> requantize with shift = 7.
        if input_name in self.q07_tensors:
            shift = 7
        else:
            shift = max(0, int(math.ceil(math.log2(max(K, 1)))))
        scale_int = 1
        # Encode: imm0 = scale[7:0] | (shift[7:0] << 8)
        imm0 = (scale_int & 0xFF) | ((shift & 0xFF) << 8)

        # GEMM flags
        flags = GFLAG_REQUANT
        if transB:
            flags |= GFLAG_TRANSPOSE_B

        # GEMM instruction: src0=input, src1=weight, dst=output
        self._emit(encode_instr(OP_G_GEMM, flags=flags,
                                src0=in_id, src1=w_id, dst=out_id,
                                imm0=imm0))

        # Handle bias (only initializer bias is supported)
        if bias_name and bias_name not in quant_data:
            print("WARNING: Gemm bias '%s' is not an initializer, ignored"
                  % bias_name)
        if bias_name and bias_name in quant_data:
            bias_q = quant_data[bias_name]
            b_size = bias_q.size
            b_sram = self._alloc_sram(bias_name, b_size)
            b_ddr = self.ddr_allocs[bias_name][0]
            # Bias descriptor: shape [1, N] for broadcast add
            b_id = self._add_tdesc(bias_name, b_ddr, b_sram, b_size, [1, N])

            # DMA_LOAD bias
            self._emit(encode_instr(OP_G_DMA_LOAD, src0=b_id))

            # We need a "broadcasted bias" tensor in SRAM matching output shape
            # For simplicity with EW_ADD, we'll create a temporary with bias
            # replicated for each row
            bcast_name = bias_name + '_bcast'
            bcast_size = M * N
            bcast_sram = self._alloc_sram(bcast_name, bcast_size)
            bcast_id = self._add_tdesc(bcast_name, 0, bcast_sram, bcast_size, [M, N])

            # The bias needs to be broadcast - we handle this by writing
            # the bias data M times in the compiler (pre-materialized in DDR)
            bias_bcast = np.tile(bias_q.flatten(), M)
            bcast_ddr = self._alloc_ddr(bcast_name, bias_bcast.astype(np.int8).tobytes())
            # Update the descriptor with correct DDR addr
            self.tdesc_list[bcast_id] = (bcast_name, encode_tdesc(
                bcast_ddr, bcast_sram, bcast_size, [M, N]))

            # DMA_LOAD broadcast bias
            self._emit(encode_instr(OP_G_DMA_LOAD, src0=bcast_id))

            # EW_ADD: output = output + bias_broadcast
            # src0=GEMM output, src1=bias_broadcast, dst=output (in-place)
            self._emit(encode_instr(OP_G_EW_ADD, src0=out_id, src1=bcast_id, dst=out_id))

        # Mark output as live in SRAM
        self.sram_live.add(output_name)
        current_data[output_name] = None  # computed at runtime

    def _softmax_luts(self):
        """Parse the RTL exp/recip ROM tables once (cached)."""
        if getattr(self, '_sm_luts', None) is None:
            here = os.path.dirname(os.path.abspath(__file__))
            rtl_ops = os.path.normpath(os.path.join(here, '..', '..', 'rtl', 'ops'))
            self._sm_luts = (
                _load_rtl_rom(os.path.join(rtl_ops, 'exp_lut.sv')),
                _load_rtl_rom(os.path.join(rtl_ops, 'recip_lut12.sv'), n=4096),
            )
        return self._sm_luts

    def _lower_softmax(self, op, quant_data, current_data, tensor_shapes):
        """Lower Softmax (axis=-1, INT8) via softmax_engine.

        TNP-013 (t70) attention extensions (compiler-specific ONNX attributes
        on the Softmax node):
          * attn_scale (float, default 1.0) -> Q8.8 imm0
            scale_q88 = clamp(round(attn_scale*256), 1, 65535); imm0 = 0 when
            the attribute is absent (hardware default 256).
          * causal (int, default 0) -> flags bit4 GFLAG_CAUSAL_MASK (0x10).
          * causal_base (int, default 0) -> imm1[15:0]: causal limit base;
            TNP-014 (t74) boundary coverage.  Row r of a causal softmax keeps
            positions 0 .. causal_base + r.  imm1 = 0 when causal is off or
            the attribute is absent (byte-identical to the old encoding).

        rows == 1: the source descriptor must be exactly one row
        (size_bytes = L, dtype = 0) as before; imm2 = 0.
        rows > 1: a single OP_G_SOFTMAX over the whole [rows, L] tensor:
        src0 = input TD (size rows*L), dst = output TD, imm1 = causal limit
        base, imm2 = rows; the dispatcher uses shape1 = L as the row length
        and walks all rows internally (t69 RTL)."""
        input_name = op.input[0]
        output_name = op.output[0]

        axis = -1
        attn_scale = None
        causal = 0
        causal_base = 0
        for attr in op.attribute:
            if attr.name == 'axis':
                axis = attr.i
            elif attr.name == 'attn_scale':
                attn_scale = float(attr.f)
            elif attr.name == 'causal':
                causal = int(attr.i)
            elif attr.name == 'causal_base':
                causal_base = int(attr.i)

        in_shape = tuple(tensor_shapes.get(input_name, (1,)))
        if len(in_shape) == 0:
            in_shape = (1,)
        if axis < 0:
            axis += len(in_shape)
        if axis != len(in_shape) - 1:
            raise RuntimeError(
                "Softmax: only axis=-1 (last dim) supported, got axis=%d shape=%s"
                % (axis, in_shape))
        L = int(in_shape[-1])
        M_rows = int(np.prod(in_shape[:-1])) if len(in_shape) > 1 else 1

        # attention extension attributes
        if attn_scale is None:
            imm0 = 0                       # absent -> hardware default 256
        else:
            scale_q88 = int(round(attn_scale * 256.0))
            scale_q88 = max(1, min(65535, scale_q88))
            imm0 = scale_q88
        flags = GFLAG_CAUSAL_MASK if causal else 0
        # TNP-014 (t74): causal_limit base (imm1); 0 when causal is off
        imm1 = (causal_base & 0xFFFF) if causal else 0

        in_id = self.tdesc_id[input_name]
        if input_name not in self.sram_live:
            self._emit(encode_instr(OP_G_DMA_LOAD, src0=in_id))
            self.sram_live.add(input_name)
        in_sram, in_size = self.sram_allocs[input_name]

        out_size = in_size
        out_sram = self._alloc_sram(output_name, out_size)
        tensor_shapes[output_name] = in_shape
        out_id = self._add_tdesc(output_name, 0, out_sram, out_size,
                                 list(in_shape), len(in_shape))

        if M_rows == 1:
            # a [1, L] input descriptor already has size_bytes == L
            cur = self.tdesc_list[in_id][1]
            cur_size = struct.unpack_from('<H', cur, 6)[0]
            if cur_size == L:
                src_td = in_id
            else:
                src_td = self._add_tdesc(input_name + '_row', 0, in_sram, L,
                                         [1, L])
            self._emit(encode_instr(OP_G_SOFTMAX, src0=src_td, dst=out_id,
                                    flags=flags, imm0=imm0, imm1=imm1,
                                    imm2=0))
        else:
            # multi-row: one instruction for the whole [rows, L] tensor
            self._emit(encode_instr(OP_G_SOFTMAX, src0=in_id, dst=out_id,
                                    flags=flags, imm0=imm0, imm1=imm1,
                                    imm2=M_rows))

        # softmax outputs are Q0.7 probabilities -> downstream Gemm uses shift=7
        self.q07_tensors.add(output_name)
        self.sram_live.add(output_name)
        current_data[output_name] = None

    def _lower_cast(self, op, quant_data, current_data, tensor_shapes):
        """Lower Cast op as INT8 -> INT8 byte passthrough (TNP-012 / t68).

        rtl/graph/cast_engine.sv (Phase 4) only implements a byte copy
        (CE_READ -> CE_SRAM_WAIT -> CE_WRITE, sram_wr_data <= sram_rd_data);
        INT8<->FP16/INT32 conversion is not implemented in RTL yet.  The
        compiler therefore accepts the ONNX `to` attribute but treats Cast as
        an INT8 identity: input/output TDs both carry dtype=0 (INT8) and
        size_bytes = element count (GD_EXEC_CAST uses ca_cmd_length =
        td0.size_bytes, ca_cmd_src_dtype = td0.dtype, ca_cmd_dst_dtype =
        td2.dtype), and the golden is a byte copy."""
        input_name = op.input[0]
        output_name = op.output[0]

        to_dtype = None
        for attr in op.attribute:
            if attr.name == 'to':
                to_dtype = int(attr.i)
        self._cast_to = getattr(self, '_cast_to', []) + [to_dtype]

        in_shape = tuple(tensor_shapes.get(input_name, (1,)))
        in_id = self.tdesc_id[input_name]
        in_sram, in_size = self.sram_allocs[input_name]

        if input_name not in self.sram_live:
            self._emit(encode_instr(OP_G_DMA_LOAD, src0=in_id))
            self.sram_live.add(input_name)

        out_size = in_size
        out_sram = self._alloc_sram(output_name, out_size)
        tensor_shapes[output_name] = in_shape
        out_id = self._add_tdesc(output_name, 0, out_sram, out_size,
                                 list(in_shape), len(in_shape))

        # CAST: src0=input, dst=output (INT8 -> INT8 passthrough in RTL)
        self._emit(encode_instr(OP_G_CAST, src0=in_id, dst=out_id))

        self.sram_live.add(output_name)
        current_data[output_name] = None

    def _lower_relu(self, op, quant_data, current_data, tensor_shapes):
        """Lower Relu op."""
        input_name = op.input[0]
        output_name = op.output[0]

        in_id = self.tdesc_id[input_name]
        in_sram, in_size = self.sram_allocs[input_name]
        in_shape = tensor_shapes.get(input_name, (1,))

        # Ensure input is in SRAM
        if input_name not in self.sram_live:
            self._emit(encode_instr(OP_G_DMA_LOAD, src0=in_id))
            self.sram_live.add(input_name)

        # For in-place RELU, output uses same SRAM as input
        out_sram = in_sram
        out_size = in_size
        tensor_shapes[output_name] = in_shape
        self.sram_allocs[output_name] = (out_sram, out_size)

        # Transfer planner allocation from input to output so the free loop
        # (which frees the Relu input after this op) won't return the memory
        # to the free list while the aliased output is still live.
        if self.use_reuse and self.mem_planner is not None:
            if input_name in self.mem_planner.allocs:
                alloc_entry = self.mem_planner.allocs.pop(input_name)
                self.mem_planner.allocs[output_name] = alloc_entry

        out_id = self._add_tdesc(output_name, 0, out_sram, out_size,
                                list(in_shape), len(in_shape))

        # RELU: src0=input, dst=output (can be same SRAM location)
        self._emit(encode_instr(OP_G_RELU, src0=in_id, dst=out_id))

        self.sram_live.add(output_name)
        current_data[output_name] = None

    def _lower_conv(self, op, quant_data, current_data, tensor_shapes):
        """Lower Conv via im2col: pre-materialize im2col in DDR, then GEMM."""
        input_name = op.input[0]
        weight_name = op.input[1]
        bias_name = op.input[2] if len(op.input) > 2 else None
        output_name = op.output[0]

        # Get attributes
        kernel_shape = [3, 3]
        pads = [0, 0, 0, 0]
        strides = [1, 1]
        for attr in op.attribute:
            if attr.name == 'kernel_shape':
                kernel_shape = list(attr.ints)
            elif attr.name == 'pads':
                pads = list(attr.ints)
            elif attr.name == 'strides':
                strides = list(attr.ints)

        kh, kw = kernel_shape
        pad = pads[0]  # assume symmetric
        stride = strides[0]

        # Input shape: [N, C, H, W]
        in_shape = tensor_shapes.get(input_name)
        if in_shape is None or len(in_shape) != 4:
            raise RuntimeError(f"Conv input {input_name} shape unknown or not 4D")
        _, C_in, H, W_dim = in_shape

        # Weight shape: [C_out, C_in, kh, kw]
        W_fp = self.initializers[weight_name]
        C_out = W_fp.shape[0]

        out_h = (H + 2 * pad - kh) // stride + 1
        out_w = (W_dim + 2 * pad - kw) // stride + 1

        # im2col: [out_h*out_w, C_in*kh*kw]
        # Use quantized input for im2col
        input_q = quant_data.get(input_name)
        if input_q is None:
            # Input was computed by previous op - use zeros as placeholder
            # (golden will be computed separately)
            input_q = np.zeros(in_shape, dtype=np.int8)

        im2col_data = im2col(input_q[0], kh, kw, stride, pad)  # [out_h*out_w, C_in*kh*kw]
        im2col_name = input_name + '_im2col'
        im2col_M = out_h * out_w
        im2col_K = C_in * kh * kw

        # Allocate im2col in DDR and SRAM
        im2col_ddr = self._alloc_ddr(im2col_name, im2col_data.astype(np.int8).tobytes())
        im2col_sram = self._alloc_sram(im2col_name, im2col_M * im2col_K)
        im2col_id = self._add_tdesc(im2col_name, im2col_ddr, im2col_sram,
                                    im2col_M * im2col_K, [im2col_M, im2col_K])

        # Reshape weight: [C_out, C_in*kh*kw] -> this is already transposed form
        W_q = quant_data[weight_name].reshape(C_out, -1)  # [C_out, im2col_K]
        w_size = W_q.size
        w_sram = self._alloc_sram(weight_name + '_reshaped', w_size)
        w_ddr = self._alloc_ddr(weight_name + '_reshaped', W_q.astype(np.int8).tobytes())
        w_id = self._add_tdesc(weight_name + '_reshaped', w_ddr, w_sram,
                               w_size, [C_out, im2col_K])

        # DMA_LOAD im2col data and weights
        self._emit(encode_instr(OP_G_DMA_LOAD, src0=im2col_id))
        self._emit(encode_instr(OP_G_DMA_LOAD, src0=w_id))

        # Output: [im2col_M, C_out] = [out_h*out_w, C_out]
        out_size = im2col_M * C_out
        out_sram = self._alloc_sram(output_name, out_size)
        tensor_shapes[output_name] = (1, C_out, out_h, out_w)
        out_id = self._add_tdesc(output_name, DDR_GRAPH_IO_BASE, out_sram,
                                out_size, [im2col_M, C_out])

        # GEMM: im2col @ W^T = [M, K] @ [K, N] where W stored as [N, K]
        shift = max(0, int(math.ceil(math.log2(max(im2col_K, 1)))))
        scale_int = 1
        imm0 = (scale_int & 0xFF) | ((shift & 0xFF) << 8)
        flags = GFLAG_REQUANT | GFLAG_TRANSPOSE_B

        self._emit(encode_instr(OP_G_GEMM, flags=flags,
                                src0=im2col_id, src1=w_id, dst=out_id,
                                imm0=imm0))

        # Handle bias
        if bias_name and bias_name in quant_data:
            bias_q = quant_data[bias_name]
            bcast_name = bias_name + '_conv_bcast'
            bias_bcast = np.tile(bias_q.flatten(), im2col_M)
            bcast_size = bias_bcast.size
            bcast_ddr = self._alloc_ddr(bcast_name, bias_bcast.astype(np.int8).tobytes())
            bcast_sram = self._alloc_sram(bcast_name, bcast_size)
            bcast_id = self._add_tdesc(bcast_name, bcast_ddr, bcast_sram,
                                       bcast_size, [im2col_M, C_out])

            self._emit(encode_instr(OP_G_DMA_LOAD, src0=bcast_id))
            self._emit(encode_instr(OP_G_EW_ADD, src0=out_id, src1=bcast_id, dst=out_id))

        self.sram_live.add(output_name)
        current_data[output_name] = None
        quant_data[im2col_name] = im2col_data

    def _lower_reshape(self, op, quant_data, current_data, tensor_shapes):
        """Lower Reshape/Flatten: just alias the SRAM location."""
        input_name = op.input[0]
        output_name = op.output[0]

        if input_name not in self.sram_allocs:
            print(f"WARNING: Reshape input {input_name} not in SRAM")
            return

        in_sram, in_size = self.sram_allocs[input_name]
        out_shape = self.shapes.get(output_name)
        if out_shape is None:
            # Compute from reshape target
            if len(op.input) > 1 and op.input[1] in self.initializers:
                out_shape = tuple(self.initializers[op.input[1]].astype(int).tolist())
            else:
                out_shape = (1, in_size)

        tensor_shapes[output_name] = out_shape
        self.sram_allocs[output_name] = (in_sram, in_size)

        # Create descriptor with new shape (same SRAM location)
        in_id = self.tdesc_id.get(input_name)
        out_id = self._add_tdesc(output_name, 0, in_sram, in_size,
                                list(out_shape), len(out_shape))
        self.tdesc_id[output_name] = out_id

        # Input is already live in SRAM; the reshape is just an alias
        if input_name in self.sram_live:
            self.sram_live.add(output_name)
        current_data[output_name] = None

    def _lower_reduce(self, op, quant_data, current_data, tensor_shapes):
        """Lower ReduceSum/ReduceMax/ReduceMean via reduce_engine."""
        input_name = op.input[0]
        output_name = op.output[0]

        # Determine opcode
        opcode_map = {
            'ReduceSum': OP_G_REDUCE_SUM,
            'ReduceMax': OP_G_REDUCE_MAX,
            'ReduceMean': OP_G_REDUCE_MEAN,
        }
        opcode = opcode_map[op.op_type]

        # Get axis and keepdims attributes
        axes = None
        keepdims = 1
        for attr in op.attribute:
            if attr.name == 'axes':
                axes = list(attr.ints)
            elif attr.name == 'keepdims':
                keepdims = attr.i

        # Also check for axes as second input (ONNX opset 18+)
        if axes is None and len(op.input) > 1 and op.input[1] in self.initializers:
            axes = self.initializers[op.input[1]].flatten().tolist()

        in_shape = tensor_shapes.get(input_name, (1,))
        if axes is None:
            axes = list(range(len(in_shape)))

        # Normalize negative axes
        axes = [a if a >= 0 else a + len(in_shape) for a in axes]
        axis = axes[0]  # reduce_engine handles one axis

        # Compute reduce_dim and outer_count
        reduce_dim = in_shape[axis]
        outer_count = 1
        for i, s in enumerate(in_shape):
            if i != axis:
                outer_count *= s

        # Input must be in SRAM
        in_id = self.tdesc_id[input_name]
        if input_name not in self.sram_live:
            self._emit(encode_instr(OP_G_DMA_LOAD, src0=in_id))
            self.sram_live.add(input_name)

        # Allocate output
        out_shape = list(in_shape)
        if keepdims:
            out_shape[axis] = 1
        else:
            out_shape.pop(axis)
        if not out_shape:
            out_shape = [1]
        out_size = int(np.prod(out_shape))
        out_sram = self._alloc_sram(output_name, out_size)
        tensor_shapes[output_name] = tuple(out_shape)
        out_id = self._add_tdesc(output_name, 0, out_sram, out_size,
                                list(out_shape), len(out_shape))

        # Create a dummy src2 descriptor for dst (reduce engine uses src0=src, dst via src2)
        # Actually, the dispatch reads: src0 → src_base, src2 (=dst) → dst_base
        # imm0 = reduce_dim, imm1 = outer_count
        self._emit(encode_instr(opcode, src0=in_id, dst=out_id,
                                imm0=reduce_dim, imm1=outer_count))

        self.sram_live.add(output_name)
        current_data[output_name] = None

    def _lower_math(self, op, quant_data, current_data, tensor_shapes, opcode):
        """Lower element-wise math op (Exp/Log/Sqrt/Rsqrt) via math_engine."""
        input_name = op.input[0]
        output_name = op.output[0]

        in_shape = tensor_shapes.get(input_name, (1,))
        in_id = self.tdesc_id[input_name]
        if input_name not in self.sram_live:
            self._emit(encode_instr(OP_G_DMA_LOAD, src0=in_id))
            self.sram_live.add(input_name)

        in_sram, in_size = self.sram_allocs[input_name]

        # Allocate output (same shape as input)
        out_size = in_size
        out_sram = self._alloc_sram(output_name, out_size)
        tensor_shapes[output_name] = in_shape
        out_id = self._add_tdesc(output_name, 0, out_sram, out_size,
                                list(in_shape), len(in_shape))

        # Math engine: src0=input, src2=output, imm0=length
        self._emit(encode_instr(opcode, src0=in_id, dst=out_id,
                                imm0=in_size))

        self.sram_live.add(output_name)
        current_data[output_name] = None

    def _lower_gather(self, op, quant_data, current_data, tensor_shapes):
        """Lower Gather (axis=0) via gather_engine."""
        data_name = op.input[0]
        indices_name = op.input[1]
        output_name = op.output[0]

        axis = 0
        for attr in op.attribute:
            if attr.name == 'axis':
                axis = attr.i
        if axis != 0:
            print(f"WARNING: Gather axis={axis} not supported, only axis=0")

        data_shape = tensor_shapes.get(data_name, (1,))
        num_rows = data_shape[0] if len(data_shape) > 1 else 1
        row_size = int(np.prod(data_shape[1:])) if len(data_shape) > 1 else int(np.prod(data_shape))

        # Ensure data is in SRAM
        data_id = self.tdesc_id.get(data_name)
        if data_id is None:
            # Data might be an initializer that needs allocation
            if data_name in quant_data:
                arr = quant_data[data_name]
                d_size = arr.size
                d_ddr = self.ddr_allocs.get(data_name, (0, 0))[0]
                d_sram = self._alloc_sram(data_name, d_size)
                data_id = self._add_tdesc(data_name, d_ddr, d_sram, d_size,
                                         list(data_shape), len(data_shape))
        if data_name not in self.sram_live:
            self._emit(encode_instr(OP_G_DMA_LOAD, src0=data_id))
            self.sram_live.add(data_name)

        # Indices
        if indices_name in self.initializers:
            idx_arr = self.initializers[indices_name].flatten().astype(np.int8)
            idx_size = idx_arr.size
            idx_ddr = self._alloc_ddr(indices_name, idx_arr.tobytes())
            idx_sram = self._alloc_sram(indices_name, idx_size)
            idx_id = self._add_tdesc(indices_name, idx_ddr, idx_sram, idx_size,
                                    [idx_size], 1)
            self._emit(encode_instr(OP_G_DMA_LOAD, src0=idx_id))
            self.sram_live.add(indices_name)
            quant_data[indices_name] = idx_arr
            num_indices = idx_size
        else:
            idx_id = self.tdesc_id[indices_name]
            if indices_name not in self.sram_live:
                self._emit(encode_instr(OP_G_DMA_LOAD, src0=idx_id))
                self.sram_live.add(indices_name)
            idx_sram, idx_size = self.sram_allocs[indices_name]
            num_indices = idx_size

        # Output: [num_indices, row_size]
        out_size = num_indices * row_size
        out_sram = self._alloc_sram(output_name, out_size)
        out_shape = [num_indices, row_size] if row_size > 1 else [num_indices]
        tensor_shapes[output_name] = tuple(out_shape)
        out_id = self._add_tdesc(output_name, 0, out_sram, out_size,
                                list(out_shape), len(out_shape))

        # Gather: src0=data, src1=indices, dst=output
        # imm0=row_size, imm1=num_rows, imm2=num_indices
        self._emit(encode_instr(OP_G_GATHER, src0=data_id, src1=idx_id, dst=out_id,
                                imm0=row_size, imm1=num_rows, imm2=num_indices))

        self.sram_live.add(output_name)
        current_data[output_name] = None

    def _lower_slice(self, op, quant_data, current_data, tensor_shapes):
        """Lower Slice via slice_engine."""
        input_name = op.input[0]
        output_name = op.output[0]

        # ONNX Slice: inputs are data, starts, ends, axes, steps
        starts = self.initializers.get(op.input[1], np.array([0])).flatten().tolist() if len(op.input) > 1 else [0]
        ends = self.initializers.get(op.input[2], np.array([0])).flatten().tolist() if len(op.input) > 2 else [0]
        axes_vals = self.initializers.get(op.input[3], np.array([0])).flatten().tolist() if len(op.input) > 3 else [0]

        in_shape = tensor_shapes.get(input_name, (1,))
        axis = int(axes_vals[0])
        if axis < 0:
            axis += len(in_shape)
        start = int(starts[0])
        end = int(ends[0])
        if end > in_shape[axis]:
            end = in_shape[axis]
        if start < 0:
            start += in_shape[axis]
        slice_len = end - start

        in_id = self.tdesc_id[input_name]
        if input_name not in self.sram_live:
            self._emit(encode_instr(OP_G_DMA_LOAD, src0=in_id))
            self.sram_live.add(input_name)

        in_sram, in_size = self.sram_allocs[input_name]

        # Compute row parameters for the last-dim slice
        # For axis=last_dim: src_row_len = in_shape[-1], dst_row_len = slice_len,
        # start_offset = start, num_rows = product of all other dims
        if axis == len(in_shape) - 1:
            src_row_len = in_shape[-1]
            dst_row_len = slice_len
            start_offset = start
            num_rows = int(np.prod(in_shape[:-1])) if len(in_shape) > 1 else 1
        else:
            # For non-last axis: flatten and treat as 2D
            inner = int(np.prod(in_shape[axis+1:])) if axis + 1 < len(in_shape) else 1
            src_row_len = in_shape[axis] * inner
            dst_row_len = slice_len * inner
            start_offset = start * inner
            num_rows = int(np.prod(in_shape[:axis])) if axis > 0 else 1

        # Output shape
        out_shape = list(in_shape)
        out_shape[axis] = slice_len
        out_size = int(np.prod(out_shape))
        out_sram = self._alloc_sram(output_name, out_size)
        tensor_shapes[output_name] = tuple(out_shape)
        out_id = self._add_tdesc(output_name, 0, out_sram, out_size,
                                list(out_shape), len(out_shape))

        # Slice: src0=input, src2=output, imm0=start_offset, imm1=slice_length(dst_row_len)
        # Additional params encoded: src_row_len in the shape fields
        # The dispatch uses: td0.sram_addr→src, td2.sram_addr→dst,
        # td0.shape1→src_row_len, imm0→start_offset, imm1[15:0]→dst_row_len,
        # td0.shape0→num_rows
        # So we need to ensure td0 shape fields have the right values
        # Update src descriptor shape to encode row layout
        self._emit(encode_instr(OP_G_SLICE, src0=in_id, dst=out_id,
                                imm0=start_offset,
                                imm1=((num_rows & 0xFFFF) << 16) | (dst_row_len & 0xFFFF),
                                imm2=src_row_len))

        self.sram_live.add(output_name)
        current_data[output_name] = None

    def _lower_concat(self, op, quant_data, current_data, tensor_shapes):
        """Lower Concat (2 inputs, last-dim) via concat_engine."""
        if len(op.input) < 2:
            print(f"WARNING: Concat needs at least 2 inputs")
            return

        src0_name = op.input[0]
        src1_name = op.input[1]
        output_name = op.output[0]

        axis = 0
        for attr in op.attribute:
            if attr.name == 'axis':
                axis = attr.i

        src0_shape = tensor_shapes.get(src0_name, (1,))
        src1_shape = tensor_shapes.get(src1_name, (1,))
        if axis < 0:
            axis += len(src0_shape)

        src0_id = self.tdesc_id[src0_name]
        src1_id = self.tdesc_id[src1_name]
        if src0_name not in self.sram_live:
            self._emit(encode_instr(OP_G_DMA_LOAD, src0=src0_id))
            self.sram_live.add(src0_name)
        if src1_name not in self.sram_live:
            self._emit(encode_instr(OP_G_DMA_LOAD, src0=src1_id))
            self.sram_live.add(src1_name)

        # Last-dim concat
        if axis == len(src0_shape) - 1:
            src0_row_len = src0_shape[-1]
            src1_row_len = src1_shape[-1]
            num_rows = int(np.prod(src0_shape[:-1])) if len(src0_shape) > 1 else 1
        else:
            inner = int(np.prod(src0_shape[axis+1:])) if axis + 1 < len(src0_shape) else 1
            src0_row_len = src0_shape[axis] * inner
            src1_row_len = src1_shape[axis] * inner
            num_rows = int(np.prod(src0_shape[:axis])) if axis > 0 else 1

        out_shape = list(src0_shape)
        out_shape[axis] = src0_shape[axis] + src1_shape[axis]
        out_size = int(np.prod(out_shape))
        out_sram = self._alloc_sram(output_name, out_size)
        tensor_shapes[output_name] = tuple(out_shape)
        out_id = self._add_tdesc(output_name, 0, out_sram, out_size,
                                list(out_shape), len(out_shape))

        # Concat: src0=first, src1=second, dst=output
        # imm0=src0_row_len, imm1=src1_row_len, imm2=num_rows
        self._emit(encode_instr(OP_G_CONCAT, src0=src0_id, src1=src1_id, dst=out_id,
                                imm0=src0_row_len, imm1=src1_row_len, imm2=num_rows))

        self.sram_live.add(output_name)
        current_data[output_name] = None

    def _lower_batchnorm(self, op, quant_data, current_data, tensor_shapes):
        """Lower BatchNormalization to EW_MUL + EW_ADD (compiler lowering)."""
        input_name = op.input[0]
        scale_name = op.input[1]
        bias_name = op.input[2]
        mean_name = op.input[3]
        var_name = op.input[4]
        output_name = op.output[0]

        epsilon = 1e-5
        for attr in op.attribute:
            if attr.name == 'epsilon':
                epsilon = attr.f

        in_shape = tensor_shapes.get(input_name, (1,))
        in_id = self.tdesc_id[input_name]
        if input_name not in self.sram_live:
            self._emit(encode_instr(OP_G_DMA_LOAD, src0=in_id))
            self.sram_live.add(input_name)

        in_sram, in_size = self.sram_allocs[input_name]

        # Compute multiplier = scale / sqrt(var + eps) and offset = bias - mean * multiplier
        # These are per-channel, need broadcast to match input shape
        scale_fp = self.initializers[scale_name].astype(np.float32)
        bias_fp = self.initializers[bias_name].astype(np.float32)
        mean_fp = self.initializers[mean_name].astype(np.float32)
        var_fp = self.initializers[var_name].astype(np.float32)

        multiplier_fp = scale_fp / np.sqrt(var_fp + epsilon)
        offset_fp = bias_fp - mean_fp * multiplier_fp

        # Quantize multiplier and offset
        mult_q, _ = quantize_int8(multiplier_fp)
        off_q, _ = quantize_int8(offset_fp)

        # Broadcast to match input size (NCHW: replicate per channel across H*W)
        C = in_shape[1] if len(in_shape) > 1 else 1
        spatial = int(np.prod(in_shape[2:])) if len(in_shape) > 2 else 1
        mult_bcast = np.repeat(mult_q, spatial)
        mult_bcast = np.tile(mult_bcast, in_shape[0] if len(in_shape) > 0 else 1)
        off_bcast = np.repeat(off_q, spatial)
        off_bcast = np.tile(off_bcast, in_shape[0] if len(in_shape) > 0 else 1)

        # Allocate multiplier broadcast in DDR+SRAM
        mult_name = output_name + '_bn_mult'
        mult_ddr = self._alloc_ddr(mult_name, mult_bcast.astype(np.int8).tobytes())
        mult_sram = self._alloc_sram(mult_name, mult_bcast.size)
        mult_id = self._add_tdesc(mult_name, mult_ddr, mult_sram,
                                 mult_bcast.size, list(in_shape), len(in_shape))
        self._emit(encode_instr(OP_G_DMA_LOAD, src0=mult_id))

        # EW_MUL: input * multiplier → temp
        temp_name = output_name + '_bn_temp'
        temp_sram = self._alloc_sram(temp_name, in_size)
        temp_id = self._add_tdesc(temp_name, 0, temp_sram, in_size,
                                 list(in_shape), len(in_shape))
        self.sram_allocs[temp_name] = (temp_sram, in_size)
        self._emit(encode_instr(OP_G_EW_MUL, src0=in_id, src1=mult_id, dst=temp_id))

        # Allocate offset broadcast in DDR+SRAM
        off_name = output_name + '_bn_off'
        off_ddr = self._alloc_ddr(off_name, off_bcast.astype(np.int8).tobytes())
        off_sram = self._alloc_sram(off_name, off_bcast.size)
        off_id = self._add_tdesc(off_name, off_ddr, off_sram,
                                off_bcast.size, list(in_shape), len(in_shape))
        self._emit(encode_instr(OP_G_DMA_LOAD, src0=off_id))

        # EW_ADD: temp + offset → output
        out_sram = self._alloc_sram(output_name, in_size)
        tensor_shapes[output_name] = in_shape
        out_id = self._add_tdesc(output_name, 0, out_sram, in_size,
                                list(in_shape), len(in_shape))
        self.sram_allocs[output_name] = (out_sram, in_size)
        self._emit(encode_instr(OP_G_EW_ADD, src0=temp_id, src1=off_id, dst=out_id))

        self.sram_live.add(output_name)
        current_data[output_name] = None

    def _lower_avgpool2d(self, op, quant_data, current_data, tensor_shapes):
        """Lower AveragePool via avgpool2d_engine."""
        input_name = op.input[0]
        output_name = op.output[0]

        # Get attributes
        kernel_shape = [2, 2]
        strides = [2, 2]
        for attr in op.attribute:
            if attr.name == 'kernel_shape':
                kernel_shape = list(attr.ints)
            elif attr.name == 'strides':
                strides = list(attr.ints)

        kh, kw = kernel_shape
        sh, sw = strides

        # Input shape: [N, C, H, W]
        in_shape = tensor_shapes.get(input_name, (1, 1, 1, 1))
        if len(in_shape) != 4:
            print(f"WARNING: AvgPool input shape is not 4D: {in_shape}")
            return
        N, C, H, W_dim = in_shape

        # Ensure input is in SRAM
        in_id = self.tdesc_id[input_name]
        if input_name not in self.sram_live:
            self._emit(encode_instr(OP_G_DMA_LOAD, src0=in_id))
            self.sram_live.add(input_name)

        # Compute output shape
        out_h = (H - kh) // sh + 1
        out_w = (W_dim - kw) // sw + 1
        out_shape = [N, C, out_h, out_w]
        out_size = int(np.prod(out_shape))

        # Allocate output SRAM
        out_sram = self._alloc_sram(output_name, out_size)
        tensor_shapes[output_name] = tuple(out_shape)
        out_id = self._add_tdesc(output_name, 0, out_sram, out_size,
                                list(out_shape), len(out_shape))

        # Encode: imm0 = (kh << 8) | kw, imm1 = (sh << 8) | sw
        imm0 = ((kh & 0xFF) << 8) | (kw & 0xFF)
        imm1 = ((sh & 0xFF) << 8) | (sw & 0xFF)

        # AvgPool2D: src0=input, dst=output
        self._emit(encode_instr(OP_G_AVGPOOL2D, src0=in_id, dst=out_id,
                                imm0=imm0, imm1=imm1))

        self.sram_live.add(output_name)
        current_data[output_name] = None

    def _lower_maxpool2d(self, op, quant_data, current_data, tensor_shapes):
        """Lower MaxPool via maxpool2d_engine."""
        input_name = op.input[0]
        output_name = op.output[0]

        kernel_shape = [2, 2]
        strides = [2, 2]
        for attr in op.attribute:
            if attr.name == 'kernel_shape':
                kernel_shape = list(attr.ints)
            elif attr.name == 'strides':
                strides = list(attr.ints)

        kh, kw = kernel_shape
        sh, sw = strides

        in_shape = tensor_shapes.get(input_name, (1, 1, 1, 1))
        if len(in_shape) != 4:
            print(f"WARNING: MaxPool input shape is not 4D: {in_shape}")
            return
        N, C, H, W_dim = in_shape

        in_id = self.tdesc_id[input_name]
        if input_name not in self.sram_live:
            self._emit(encode_instr(OP_G_DMA_LOAD, src0=in_id))
            self.sram_live.add(input_name)

        out_h = (H - kh) // sh + 1
        out_w = (W_dim - kw) // sw + 1
        out_shape = [N, C, out_h, out_w]
        out_size = int(np.prod(out_shape))

        out_sram = self._alloc_sram(output_name, out_size)
        tensor_shapes[output_name] = tuple(out_shape)
        out_id = self._add_tdesc(output_name, 0, out_sram, out_size,
                                list(out_shape), len(out_shape))

        imm0 = ((kh & 0xFF) << 8) | (kw & 0xFF)
        imm1 = ((sh & 0xFF) << 8) | (sw & 0xFF)

        self._emit(encode_instr(OP_G_MAXPOOL2D, src0=in_id, dst=out_id,
                                imm0=imm0, imm1=imm1))

        self.sram_live.add(output_name)
        current_data[output_name] = None

    def _lower_pad(self, op, quant_data, current_data, tensor_shapes):
        """Lower Pad (constant mode) via pad_engine."""
        input_name = op.input[0]
        output_name = op.output[0]

        in_shape = tensor_shapes.get(input_name, (1,))
        in_id = self.tdesc_id[input_name]
        if input_name not in self.sram_live:
            self._emit(encode_instr(OP_G_DMA_LOAD, src0=in_id))
            self.sram_live.add(input_name)

        # Get pads from inputs or attributes
        pads = [0] * (2 * len(in_shape))
        if len(op.input) > 1 and op.input[1] in self.initializers:
            pads = self.initializers[op.input[1]].flatten().astype(int).tolist()
        else:
            for attr in op.attribute:
                if attr.name == 'pads':
                    pads = list(attr.ints)

        # For NCHW: pads = [N_begin, C_begin, H_begin, W_begin, N_end, C_end, H_end, W_end]
        # We only support spatial padding (H, W dims)
        if len(in_shape) == 4:
            pad_top = pads[2] if len(pads) > 2 else 0
            pad_left = pads[3] if len(pads) > 3 else 0
            pad_bottom = pads[6] if len(pads) > 6 else 0
            pad_right = pads[7] if len(pads) > 7 else 0
            N, C, H, W_dim = in_shape
        elif len(in_shape) == 2:
            pad_top = pads[0] if len(pads) > 0 else 0
            pad_left = pads[1] if len(pads) > 1 else 0
            pad_bottom = pads[2] if len(pads) > 2 else 0
            pad_right = pads[3] if len(pads) > 3 else 0
            N, C, H, W_dim = 1, 1, in_shape[0], in_shape[1]
        else:
            print(f"WARNING: Pad only supports 2D/4D tensors, got shape {in_shape}")
            return

        out_H = H + pad_top + pad_bottom
        out_W = W_dim + pad_left + pad_right
        if len(in_shape) == 4:
            out_shape = [N, C, out_H, out_W]
        else:
            out_shape = [out_H, out_W]
        out_size = int(np.prod(out_shape))

        out_sram = self._alloc_sram(output_name, out_size)
        tensor_shapes[output_name] = tuple(out_shape)
        out_id = self._add_tdesc(output_name, 0, out_sram, out_size,
                                list(out_shape), len(out_shape))

        # Encode: imm0 = (pad_top << 8) | pad_bottom, imm1 = (pad_left << 8) | pad_right
        imm0 = ((pad_top & 0xFF) << 8) | (pad_bottom & 0xFF)
        imm1 = ((pad_left & 0xFF) << 8) | (pad_right & 0xFF)

        self._emit(encode_instr(OP_G_PAD, src0=in_id, dst=out_id,
                                imm0=imm0, imm1=imm1))

        self.sram_live.add(output_name)
        current_data[output_name] = None

    def _lower_resize_nearest(self, op, quant_data, current_data, tensor_shapes):
        """Lower Resize (nearest neighbor) via resize_nearest_engine."""
        input_name = op.input[0]
        output_name = op.output[0]

        in_shape = tensor_shapes.get(input_name, (1, 1, 1, 1))
        in_id = self.tdesc_id[input_name]
        if input_name not in self.sram_live:
            self._emit(encode_instr(OP_G_DMA_LOAD, src0=in_id))
            self.sram_live.add(input_name)

        # Get output shape from sizes or scales
        if len(in_shape) != 4:
            print(f"WARNING: Resize only supports 4D NCHW tensors")
            return
        N, C, H, W_dim = in_shape

        # Check for 'sizes' input (index 3)
        out_H, out_W = H * 2, W_dim * 2  # default 2x upsample
        if len(op.input) > 3 and op.input[3] in self.initializers:
            sizes = self.initializers[op.input[3]].flatten().astype(int).tolist()
            if len(sizes) == 4:
                out_H, out_W = sizes[2], sizes[3]
        elif len(op.input) > 2 and op.input[2] in self.initializers:
            scales = self.initializers[op.input[2]].flatten().astype(float).tolist()
            if len(scales) == 4:
                out_H = int(H * scales[2])
                out_W = int(W_dim * scales[3])

        out_shape = [N, C, out_H, out_W]
        out_size = int(np.prod(out_shape))

        out_sram = self._alloc_sram(output_name, out_size)
        tensor_shapes[output_name] = tuple(out_shape)
        out_id = self._add_tdesc(output_name, 0, out_sram, out_size,
                                list(out_shape), len(out_shape))

        # Encoding expected by graph_dispatch GD_EXEC_RESIZE:
        #   rz_cmd_out_H = imm0 (16 bit), rz_cmd_out_W = imm1[15:0]
        # (the input H/W come from the source tensor descriptor's shape)
        imm0 = out_H & 0xFFFF
        imm1 = out_W & 0xFFFF

        self._emit(encode_instr(OP_G_RESIZE_NEAREST, src0=in_id, dst=out_id,
                                imm0=imm0, imm1=imm1))

        self.sram_live.add(output_name)
        current_data[output_name] = None

    def _lower_clip(self, op, quant_data, current_data, tensor_shapes):
        """Lower Clip to EW_MAX(min) + EW_MIN(max)."""
        input_name = op.input[0]
        output_name = op.output[0]

        in_shape = tensor_shapes.get(input_name, (1,))
        in_id = self.tdesc_id[input_name]
        if input_name not in self.sram_live:
            self._emit(encode_instr(OP_G_DMA_LOAD, src0=in_id))
            self.sram_live.add(input_name)

        in_sram, in_size = self.sram_allocs[input_name]

        # Get min/max values
        clip_min = -128
        clip_max = 127
        if len(op.input) > 1 and op.input[1] in self.initializers:
            clip_min = int(np.clip(self.initializers[op.input[1]].flat[0], -128, 127))
        if len(op.input) > 2 and op.input[2] in self.initializers:
            clip_max = int(np.clip(self.initializers[op.input[2]].flat[0], -128, 127))

        # Create broadcast tensors for min/max
        min_arr = np.full(in_size, clip_min, dtype=np.int8)
        min_name = output_name + '_clip_min'
        min_ddr = self._alloc_ddr(min_name, min_arr.tobytes())
        min_sram = self._alloc_sram(min_name, in_size)
        min_id = self._add_tdesc(min_name, min_ddr, min_sram, in_size,
                                list(in_shape), len(in_shape))
        self._emit(encode_instr(OP_G_DMA_LOAD, src0=min_id))

        # EW_MAX(input, min_val) -> temp
        temp_name = output_name + '_clip_temp'
        temp_sram = self._alloc_sram(temp_name, in_size)
        temp_id = self._add_tdesc(temp_name, 0, temp_sram, in_size,
                                 list(in_shape), len(in_shape))
        self.sram_allocs[temp_name] = (temp_sram, in_size)
        self._emit(encode_instr(OP_G_EW_MAX, src0=in_id, src1=min_id, dst=temp_id))

        max_arr = np.full(in_size, clip_max, dtype=np.int8)
        max_name = output_name + '_clip_max'
        max_ddr = self._alloc_ddr(max_name, max_arr.tobytes())
        max_sram = self._alloc_sram(max_name, in_size)
        max_id = self._add_tdesc(max_name, max_ddr, max_sram, in_size,
                                list(in_shape), len(in_shape))
        self._emit(encode_instr(OP_G_DMA_LOAD, src0=max_id))

        # EW_MIN(temp, max_val) -> output
        out_sram = self._alloc_sram(output_name, in_size)
        tensor_shapes[output_name] = in_shape
        out_id = self._add_tdesc(output_name, 0, out_sram, in_size,
                                list(in_shape), len(in_shape))
        self.sram_allocs[output_name] = (out_sram, in_size)
        self._emit(encode_instr(OP_G_EW_MIN, src0=temp_id, src1=max_id, dst=out_id))

        self.sram_live.add(output_name)
        current_data[output_name] = None

    def _compute_golden(self, ops, quant_data, current_data, tensor_shapes):
        """Compute golden output using pure int8 arithmetic."""
        input_name = self.graph.input[0].name
        tensors = {input_name: quant_data[input_name].flatten().astype(np.int8)}
        # TNP-013 (t70): softmax outputs are Q0.7 -> downstream Gemm shift = 7
        q07 = set()

        for op in ops:
            if op.op_type == 'Gemm':
                inp = tensors[op.input[0]]
                b_name = op.input[1]
                bias = (quant_data[op.input[2]]
                        if len(op.input) > 2 and op.input[2] in quant_data
                        else None)

                transB = 0
                for attr in op.attribute:
                    if attr.name == 'transB':
                        transB = attr.i

                in_shape = tensor_shapes.get(op.input[0], (1, inp.size))
                M = in_shape[0] if len(in_shape) > 1 else 1
                if b_name in quant_data:
                    W = quant_data[b_name]
                    if transB:
                        N, K = W.shape
                    else:
                        K, N = W.shape
                else:
                    # TNP-013 (t70): activation B (attention Q@K^T, P@V)
                    b_shape = tuple(tensor_shapes.get(b_name, (1,)))
                    if len(b_shape) != 2:
                        raise RuntimeError(
                            "Gemm golden: activation B '%s' must be 2-D, got %s"
                            % (b_name, b_shape))
                    W = tensors[b_name].reshape(b_shape).astype(np.int8)
                    if transB:
                        N, K = b_shape
                    else:
                        K, N = b_shape

                A = inp.reshape(M, K).astype(np.int8)
                if transB:
                    B = W.reshape(N, K).T.astype(np.int8)  # [K, N]
                else:
                    B = W.reshape(K, N).astype(np.int8)

                # TNP-013 (t70): A from softmax is Q0.7 -> requant shift = 7
                if op.input[0] in q07:
                    shift = 7
                else:
                    shift = max(0, int(math.ceil(math.log2(max(K, 1)))))
                scale_int = 1

                # GEMM without bias (RTL adds bias via separate EW_ADD after requant)
                result = int8_gemm_golden(A, B, None, scale_int, shift)

                # Add bias after requant (matches RTL: saturating INT8 add)
                if bias is not None:
                    bias_flat = bias.flatten().astype(np.int8)
                    for m in range(M):
                        for n in range(N):
                            val = int(result[m, n]) + int(bias_flat[n])
                            result[m, n] = np.clip(val, -128, 127).astype(np.int8)

                tensors[op.output[0]] = result.flatten()
                tensor_shapes[op.output[0]] = (M, N)

            elif op.op_type == 'Relu':
                inp = tensors[op.input[0]]
                tensors[op.output[0]] = np.maximum(inp, 0).astype(np.int8)
                tensor_shapes[op.output[0]] = tensor_shapes.get(op.input[0])

            elif op.op_type == 'Conv':
                inp = tensors[op.input[0]]
                W_fp = self.initializers[op.input[1]]
                W_q = quant_data[op.input[1]]
                bias = quant_data[op.input[2]] if len(op.input) > 2 else None

                kernel_shape = [3, 3]
                pads = [0, 0, 0, 0]
                strides = [1, 1]
                for attr in op.attribute:
                    if attr.name == 'kernel_shape': kernel_shape = list(attr.ints)
                    elif attr.name == 'pads': pads = list(attr.ints)
                    elif attr.name == 'strides': strides = list(attr.ints)

                kh, kw = kernel_shape
                pad = pads[0]
                stride = strides[0]

                in_shape = tensor_shapes.get(op.input[0])
                C_in, H, W_dim = in_shape[1], in_shape[2], in_shape[3]
                C_out = W_fp.shape[0]
                out_h = (H + 2 * pad - kh) // stride + 1
                out_w = (W_dim + 2 * pad - kw) // stride + 1

                # im2col
                input_4d = inp.reshape(1, C_in, H, W_dim).astype(np.int8)
                col = im2col(input_4d[0], kh, kw, stride, pad)  # [M, K]

                # Weight as [C_out, K] -> transpose to [K, C_out]
                W_2d = W_q.reshape(C_out, -1)  # [C_out, K]
                # GEMM: col @ W_2d^T = [M, K] @ [K, C_out]
                B_mat = W_2d.T.astype(np.int8)  # [K, C_out]

                K_dim = col.shape[1]
                shift = max(0, int(math.ceil(math.log2(max(K_dim, 1)))))
                M_dim = col.shape[0]
                # GEMM without bias (RTL adds bias via separate EW_ADD after requant)
                result = int8_gemm_golden(col.astype(np.int8), B_mat, None, 1, shift)

                # Add bias after requant (matches RTL)
                if bias is not None:
                    bias_flat = bias.flatten().astype(np.int8)
                    for m in range(M_dim):
                        for n in range(C_out):
                            val = int(result[m, n]) + int(bias_flat[n])
                            result[m, n] = np.clip(val, -128, 127).astype(np.int8)

                tensors[op.output[0]] = result.flatten()
                tensor_shapes[op.output[0]] = (1, C_out, out_h, out_w)

            elif op.op_type in ('Reshape', 'Flatten'):
                tensors[op.output[0]] = tensors[op.input[0]]
                out_shape = self.shapes.get(op.output[0])
                if out_shape is None:
                    if len(op.input) > 1 and op.input[1] in self.initializers:
                        out_shape = tuple(self.initializers[op.input[1]].astype(int).tolist())
                    else:
                        out_shape = (1, tensors[op.input[0]].size)
                tensor_shapes[op.output[0]] = out_shape

            elif op.op_type in ('ReduceSum', 'ReduceMax', 'ReduceMean'):
                inp = tensors[op.input[0]]
                in_shape = tensor_shapes.get(op.input[0], (inp.size,))
                inp_nd = inp.reshape(in_shape)

                axes = None
                keepdims = 1
                for attr in op.attribute:
                    if attr.name == 'axes':
                        axes = list(attr.ints)
                    elif attr.name == 'keepdims':
                        keepdims = attr.i
                if axes is None and len(op.input) > 1 and op.input[1] in self.initializers:
                    axes = self.initializers[op.input[1]].flatten().tolist()
                if axes is None:
                    axes = list(range(len(in_shape)))
                axes = [a if a >= 0 else a + len(in_shape) for a in axes]
                axis = axes[0]

                reduce_dim = in_shape[axis]
                # INT32 accumulation matching RTL
                # INT32 accumulation matching RTL
                acc = np.sum(inp_nd.astype(np.int32), axis=axis, keepdims=bool(keepdims))
                if op.op_type == 'ReduceSum':
                    result = np.clip(acc, -128, 127).astype(np.int8)
                elif op.op_type == 'ReduceMax':
                    result = np.max(inp_nd.astype(np.int8), axis=axis, keepdims=bool(keepdims))
                else:  # ReduceMean
                    # Match RTL: (acc + reduce_dim/2) / reduce_dim
                    acc_rounded = acc + int(reduce_dim // 2)
                    result_32 = acc_rounded // int(reduce_dim)
                    result = np.clip(result_32, -128, 127).astype(np.int8)

                tensors[op.output[0]] = result.flatten().astype(np.int8)
                out_shape = tuple(result.shape) if result.ndim > 0 else (1,)
                tensor_shapes[op.output[0]] = out_shape

            elif op.op_type in ('Exp', 'Log', 'Sqrt', 'Reciprocal'):
                inp = tensors[op.input[0]]
                in_shape = tensor_shapes.get(op.input[0], (inp.size,))
                # Match RTL LUT: input_scale=32, output_scale=32
                input_scale = 32.0
                result = np.zeros_like(inp, dtype=np.int8)
                for i in range(inp.size):
                    signed_val = int(np.int8(inp[i]))
                    x = signed_val / input_scale
                    if op.op_type == 'Exp':
                        y = np.exp(x)
                    elif op.op_type == 'Log':
                        y = np.log(max(x, 1e-6)) if x > 0 else np.log(1e-6)
                    elif op.op_type == 'Sqrt':
                        y = np.sqrt(max(x, 0))
                    else:  # Reciprocal (rsqrt)
                        y = 1.0 / np.sqrt(max(x, 1e-6)) if x > 0 else 1.0 / np.sqrt(1e-6)
                    result[i] = np.clip(int(round(y * input_scale)), -128, 127)
                tensors[op.output[0]] = result.astype(np.int8)
                tensor_shapes[op.output[0]] = in_shape

            elif op.op_type == 'Gather':
                data = tensors[op.input[0]]
                data_shape = tensor_shapes.get(op.input[0], (data.size,))
                data_nd = data.reshape(data_shape)

                if op.input[1] in self.initializers:
                    indices = self.initializers[op.input[1]].flatten().astype(int)
                elif op.input[1] in tensors:
                    indices = tensors[op.input[1]].astype(int)
                else:
                    indices = np.array([0])

                axis = 0
                for attr in op.attribute:
                    if attr.name == 'axis':
                        axis = attr.i

                result = np.take(data_nd, indices, axis=axis)
                tensors[op.output[0]] = result.flatten().astype(np.int8)
                tensor_shapes[op.output[0]] = tuple(result.shape)

            elif op.op_type == 'Slice':
                inp = tensors[op.input[0]]
                in_shape = tensor_shapes.get(op.input[0], (inp.size,))
                inp_nd = inp.reshape(in_shape)

                starts = self.initializers.get(op.input[1], np.array([0])).flatten().tolist() if len(op.input) > 1 else [0]
                ends = self.initializers.get(op.input[2], np.array([0])).flatten().tolist() if len(op.input) > 2 else [0]
                axes_vals = self.initializers.get(op.input[3], np.array([0])).flatten().tolist() if len(op.input) > 3 else [0]

                axis = int(axes_vals[0])
                if axis < 0:
                    axis += len(in_shape)
                start = int(starts[0])
                end = int(ends[0])
                if end > in_shape[axis]:
                    end = in_shape[axis]
                if start < 0:
                    start += in_shape[axis]

                slices = [slice(None)] * len(in_shape)
                slices[axis] = slice(start, end)
                result = inp_nd[tuple(slices)]
                tensors[op.output[0]] = result.flatten().astype(np.int8)
                tensor_shapes[op.output[0]] = tuple(result.shape)

            elif op.op_type == 'Concat':
                arrays = []
                for name in op.input:
                    arr = tensors[name]
                    shape = tensor_shapes.get(name, (arr.size,))
                    arrays.append(arr.reshape(shape))

                axis = 0
                for attr in op.attribute:
                    if attr.name == 'axis':
                        axis = attr.i

                result = np.concatenate(arrays, axis=axis)
                tensors[op.output[0]] = result.flatten().astype(np.int8)
                tensor_shapes[op.output[0]] = tuple(result.shape)

            elif op.op_type == 'BatchNormalization':
                inp = tensors[op.input[0]]
                in_shape = tensor_shapes.get(op.input[0], (1,))

                scale_fp = self.initializers[op.input[1]].astype(np.float32)
                bias_fp = self.initializers[op.input[2]].astype(np.float32)
                mean_fp = self.initializers[op.input[3]].astype(np.float32)
                var_fp = self.initializers[op.input[4]].astype(np.float32)

                epsilon = 1e-5
                for attr in op.attribute:
                    if attr.name == 'epsilon':
                        epsilon = attr.f

                multiplier_fp = scale_fp / np.sqrt(var_fp + epsilon)
                offset_fp = bias_fp - mean_fp * multiplier_fp
                mult_q, _ = quantize_int8(multiplier_fp)
                off_q, _ = quantize_int8(offset_fp)

                C = in_shape[1] if len(in_shape) > 1 else 1
                spatial = int(np.prod(in_shape[2:])) if len(in_shape) > 2 else 1
                mult_bcast = np.repeat(mult_q, spatial)
                mult_bcast = np.tile(mult_bcast, in_shape[0] if len(in_shape) > 0 else 1)
                off_bcast = np.repeat(off_q, spatial)
                off_bcast = np.tile(off_bcast, in_shape[0] if len(in_shape) > 0 else 1)

                # EW_MUL: saturating int8 multiply (product >> 7)
                temp = np.zeros(inp.size, dtype=np.int8)
                for i in range(inp.size):
                    product = int(np.int8(inp[i])) * int(np.int8(mult_bcast[i]))
                    temp[i] = np.clip(product >> 7, -128, 127)

                # EW_ADD: saturating int8 add
                result = np.zeros(inp.size, dtype=np.int8)
                for i in range(inp.size):
                    val = int(temp[i]) + int(np.int8(off_bcast[i]))
                    result[i] = np.clip(val, -128, 127)

                tensors[op.output[0]] = result.astype(np.int8)
                tensor_shapes[op.output[0]] = in_shape

            elif op.op_type == 'AveragePool':
                inp = tensors[op.input[0]]
                in_shape = tensor_shapes.get(op.input[0], (1, 1, 1, 1))
                N, C, H, W_dim = in_shape

                kernel_shape = [2, 2]
                strides_p = [2, 2]
                for attr in op.attribute:
                    if attr.name == 'kernel_shape':
                        kernel_shape = list(attr.ints)
                    elif attr.name == 'strides':
                        strides_p = list(attr.ints)

                kh, kw = kernel_shape
                sh, sw = strides_p
                out_h = (H - kh) // sh + 1
                out_w = (W_dim - kw) // sw + 1
                inp_nd = inp.reshape(N, C, H, W_dim).astype(np.int32)

                result = np.zeros((N, C, out_h, out_w), dtype=np.int8)
                pool_size = kh * kw
                for n in range(N):
                    for c in range(C):
                        for oh in range(out_h):
                            for ow in range(out_w):
                                acc = np.int32(0)
                                for ph in range(kh):
                                    for pw in range(kw):
                                        acc += inp_nd[n, c, oh*sh+ph, ow*sw+pw]
                                # Match RTL reduce_mean: (acc + pool_size/2) / pool_size
                                acc_rounded = int(acc) + pool_size // 2
                                val = acc_rounded // pool_size
                                result[n, c, oh, ow] = np.clip(val, -128, 127)

                tensors[op.output[0]] = result.flatten().astype(np.int8)
                tensor_shapes[op.output[0]] = (N, C, out_h, out_w)

            elif op.op_type == 'MaxPool':
                inp = tensors[op.input[0]]
                in_shape = tensor_shapes.get(op.input[0], (1, 1, 1, 1))
                N, C, H, W_dim = in_shape

                kernel_shape = [2, 2]
                strides_p = [2, 2]
                for attr in op.attribute:
                    if attr.name == 'kernel_shape':
                        kernel_shape = list(attr.ints)
                    elif attr.name == 'strides':
                        strides_p = list(attr.ints)

                kh, kw = kernel_shape
                sh, sw = strides_p
                out_h = (H - kh) // sh + 1
                out_w = (W_dim - kw) // sw + 1
                inp_nd = inp.reshape(N, C, H, W_dim).astype(np.int8)

                result = np.full((N, C, out_h, out_w), -128, dtype=np.int8)
                for n in range(N):
                    for c in range(C):
                        for oh in range(out_h):
                            for ow in range(out_w):
                                max_val = np.int8(-128)
                                for ph in range(kh):
                                    for pw in range(kw):
                                        v = inp_nd[n, c, oh*sh+ph, ow*sw+pw]
                                        if v > max_val:
                                            max_val = v
                                result[n, c, oh, ow] = max_val

                tensors[op.output[0]] = result.flatten().astype(np.int8)
                tensor_shapes[op.output[0]] = (N, C, out_h, out_w)

            elif op.op_type == 'Pad':
                inp = tensors[op.input[0]]
                in_shape = tensor_shapes.get(op.input[0], (inp.size,))
                inp_nd = inp.reshape(in_shape)

                pads = [0] * (2 * len(in_shape))
                if len(op.input) > 1 and op.input[1] in self.initializers:
                    pads = self.initializers[op.input[1]].flatten().astype(int).tolist()

                pad_widths = []
                ndim = len(in_shape)
                for i in range(ndim):
                    pad_widths.append((pads[i], pads[ndim + i]))

                result = np.pad(inp_nd, pad_widths, mode='constant', constant_values=0)
                tensors[op.output[0]] = result.flatten().astype(np.int8)
                tensor_shapes[op.output[0]] = tuple(result.shape)

            elif op.op_type == 'Resize':
                inp = tensors[op.input[0]]
                in_shape = tensor_shapes.get(op.input[0], (1, 1, 1, 1))
                N, C, H, W_dim = in_shape
                inp_nd = inp.reshape(N, C, H, W_dim)

                out_H, out_W = H * 2, W_dim * 2
                if len(op.input) > 3 and op.input[3] in self.initializers:
                    sizes = self.initializers[op.input[3]].flatten().astype(int).tolist()
                    if len(sizes) == 4:
                        out_H, out_W = sizes[2], sizes[3]
                elif len(op.input) > 2 and op.input[2] in self.initializers:
                    scales = self.initializers[op.input[2]].flatten().astype(float).tolist()
                    if len(scales) == 4:
                        out_H = int(H * scales[2])
                        out_W = int(W_dim * scales[3])

                result = np.zeros((N, C, out_H, out_W), dtype=np.int8)
                for n in range(N):
                    for c in range(C):
                        for oh in range(out_H):
                            for ow in range(out_W):
                                src_h = (oh * H) // out_H
                                src_w = (ow * W_dim) // out_W
                                result[n, c, oh, ow] = inp_nd[n, c, src_h, src_w]

                tensors[op.output[0]] = result.flatten().astype(np.int8)
                tensor_shapes[op.output[0]] = (N, C, out_H, out_W)

            elif op.op_type == 'Softmax':
                inp = tensors[op.input[0]]
                in_shape = tuple(tensor_shapes.get(op.input[0], (inp.size,)))
                axis = -1
                attn_scale = None
                causal = 0
                causal_base = 0
                for attr in op.attribute:
                    if attr.name == 'axis':
                        axis = attr.i
                    elif attr.name == 'attn_scale':
                        attn_scale = float(attr.f)
                    elif attr.name == 'causal':
                        causal = int(attr.i)
                    elif attr.name == 'causal_base':
                        causal_base = int(attr.i)
                if axis < 0:
                    axis += len(in_shape)
                if axis != len(in_shape) - 1:
                    raise RuntimeError(
                        "Softmax golden: only axis=-1 supported, got axis=%d shape=%s"
                        % (axis, in_shape))
                exp_rom, recip_rom = self._softmax_luts()
                if attn_scale is None:
                    scale_q88 = 256
                else:
                    scale_q88 = int(round(attn_scale * 256.0))
                    scale_q88 = max(1, min(65535, scale_q88))
                inp_nd = inp.reshape(in_shape).astype(np.int8)
                rows = inp_nd.reshape(-1, in_shape[-1])
                out = np.zeros_like(rows, dtype=np.int8)
                for r in range(rows.shape[0]):
                    # causal: row r sees positions 0 .. causal_base + r
                    # (causal_base = imm1, default 0)
                    causal_limit = (causal_base + r) if causal else None
                    out[r] = np.array(_softmax_row_rtl(rows[r], exp_rom, recip_rom,
                                                       scale_q88=scale_q88,
                                                       causal_limit=causal_limit),
                                      dtype=np.int8)
                tensors[op.output[0]] = out.reshape(-1)
                tensor_shapes[op.output[0]] = in_shape
                q07.add(op.output[0])

            elif op.op_type == 'Cast':
                # cast_engine.sv is INT8 -> INT8 byte passthrough; the ONNX
                # `to` attribute is accepted but no conversion is done (the
                # whole compiler works in the quantized INT8 domain).
                inp = tensors[op.input[0]]
                in_shape = tuple(tensor_shapes.get(op.input[0], (inp.size,)))
                tensors[op.output[0]] = np.asarray(inp, dtype=np.int8).reshape(-1).copy()
                tensor_shapes[op.output[0]] = in_shape

            elif op.op_type == 'Clip':
                inp = tensors[op.input[0]]
                clip_min = -128
                clip_max = 127
                if len(op.input) > 1 and op.input[1] in self.initializers:
                    clip_min = int(self.initializers[op.input[1]].flat[0])
                if len(op.input) > 2 and op.input[2] in self.initializers:
                    clip_max = int(self.initializers[op.input[2]].flat[0])
                result = np.clip(inp.astype(np.int8), clip_min, clip_max).astype(np.int8)
                tensors[op.output[0]] = result.flatten()
                tensor_shapes[op.output[0]] = tensor_shapes.get(op.input[0], (inp.size,))

        output_name = self.graph.output[0].name
        return tensors.get(output_name, np.array([], dtype=np.int8))

    def write_outputs(self, outdir, golden):
        """Write all artifacts to output directory."""
        os.makedirs(outdir, exist_ok=True)

        # program.bin
        prog_path = os.path.join(outdir, 'program.bin')
        with open(prog_path, 'wb') as f:
            for instr in self.instructions:
                f.write(instr)
        print(f"  Written {len(self.instructions)} instructions to {prog_path}")

        # tdesc.bin
        tdesc_path = os.path.join(outdir, 'tdesc.bin')
        with open(tdesc_path, 'wb') as f:
            for name, data in self.tdesc_list:
                f.write(data)
        print(f"  Written {len(self.tdesc_list)} descriptors to {tdesc_path}")

        # ddr_image.bin
        # Build full DDR image: data region starts at DDR_GRAPH_DATA_BASE
        ddr_path = os.path.join(outdir, 'ddr_image.bin')
        full_ddr = bytearray(DDR_GRAPH_DATA_BASE) + self.ddr_image
        with open(ddr_path, 'wb') as f:
            f.write(full_ddr)
        print(f"  Written DDR image ({len(full_ddr)} bytes) to {ddr_path}")

        # golden.bin
        golden_path = os.path.join(outdir, 'golden.bin')
        golden_bytes = golden.astype(np.int8).tobytes()
        with open(golden_path, 'wb') as f:
            f.write(golden_bytes)
        print(f"  Written golden ({len(golden_bytes)} bytes) to {golden_path}")

        # golden.npy
        np.save(os.path.join(outdir, 'golden.npy'), golden.astype(np.int8))

        # manifest.json
        manifest = {
            'num_instructions': len(self.instructions),
            'num_descriptors': len(self.tdesc_list),
            'ddr_image_size': len(full_ddr),
            'golden_size': len(golden_bytes),
            'sram_used': self.sram_offset,
            'descriptors': [(name, idx) for idx, (name, _) in enumerate(self.tdesc_list)],
            'sram_allocs': {k: {'offset': v[0], 'size': v[1]}
                           for k, v in self.sram_allocs.items()},
        }
        if self.tiling_info is not None:
            manifest['tiling'] = self.tiling_info
        if getattr(self, '_cast_to', None):
            manifest['cast_semantics'] = ('INT8->INT8 passthrough '
                                          '(cast_engine.sv Phase 4; ONNX `to` '
                                          'accepted, no real dtype conversion)')
            manifest['cast_to'] = self._cast_to
        manifest_path = os.path.join(outdir, 'manifest.json')
        with open(manifest_path, 'w') as f:
            json.dump(manifest, f, indent=2)
        print(f"  Written manifest to {manifest_path}")


def main():
    parser = argparse.ArgumentParser(description='ONNX → NPU Graph ISA Compiler')
    parser.add_argument('--model', required=True, help='Path to ONNX model')
    parser.add_argument('--outdir', default='build/graph', help='Output directory')
    parser.add_argument('--no-reuse', action='store_true',
                       help='Disable memory planner (use bump allocator)')
    parser.add_argument('--tile', action='store_true',
                       help='HBM-backed tiled mode for tensors > 64 KB SRAM '
                            '(Gemm/Relu chains only)')
    parser.add_argument('--tile-mt', type=int, default=None,
                       help='Preferred M tile (default: min(M,32))')
    parser.add_argument('--tile-nt', type=int, default=None,
                       help='Preferred N tile (default: min(N,128))')
    parser.add_argument('--tile-max-dim', type=int, default=240,
                       help='Single-GEMM M/N/K limit (240 for 4-bit tile counters)')
    args = parser.parse_args()

    print(f"=== ONNX Compiler ===")
    print(f"Model: {args.model}")
    print(f"Output: {args.outdir}")
    print(f"Memory reuse: {'disabled' if args.no_reuse else 'enabled'}")

    compiler = GraphCompiler(args.model, use_reuse=not args.no_reuse,
                             tiled=args.tile, tile_mt=args.tile_mt,
                             tile_nt=args.tile_nt,
                             tile_max_dim=args.tile_max_dim)
    golden = compiler.compile()

    print(f"\nCompilation results:")
    print(f"  Instructions: {len(compiler.instructions)}")
    print(f"  Descriptors:  {len(compiler.tdesc_list)}")
    print(f"  SRAM used:    {compiler.sram_offset} / 65536 bytes")
    if compiler.use_reuse:
        no_reuse = compiler.sram_no_reuse_offset
        with_reuse = compiler.sram_offset
        if no_reuse > 0:
            reduction = 100.0 * (1.0 - with_reuse / no_reuse)
            print(f"  Peak SRAM: {with_reuse}b with reuse vs {no_reuse}b without ({reduction:.0f}% reduction)")
    if compiler.tiling_info is not None:
        ti = compiler.tiling_info
        print(f"  TILING: peak tile SRAM {ti['peak_tile_sram_bytes']} bytes, "
              f"{ti['num_instructions']} instructions, "
              f"{ti['num_descriptors']} descriptors")
        for g in ti['gemms']:
            print(f"    gemm{g['gemm']}: M={g['M']} N={g['N']} K={g['K']} -> "
                  f"Mt={g['Mt']} Nt={g['Nt']} "
                  f"({g['m_tiles']}x{g['n_tiles']} tiles, {g['tile_sram_bytes']} B, "
                  f"bias={g['bias']}, relu={g['fused_relu']}, store={g['store']})")
    print(f"  Golden shape: {golden.shape}")

    compiler.write_outputs(args.outdir, golden)
    print(f"\nDone!")


if __name__ == '__main__':
    main()
