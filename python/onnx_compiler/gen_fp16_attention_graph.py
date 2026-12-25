#!/usr/bin/env python3
"""TNP-015 (t77): hand-assembled FP16 attention graph models.

The ONNX compiler only emits INT8 graph programs, so the FP16 attention models
are assembled directly here (program / tdesc / ddr_image / golden / manifest):

  graph037 fp16_attention_test         : FP16 input [4,8] (64 B), rows=4, L=8,
      SOFTMAX flags=0x10 (causal), imm0=128 (attn_scale 0.5), imm1=0
      (causal_base), imm2=4 (rows); 4 instructions (DMA_LOAD -> SOFTMAX ->
      DMA_STORE -> END), 2 TDs (input@0, output@64, dtype=1, size=64,
      shape [4,8]); sram_used=128; golden 64 B.
  graph038 fp16_attention_nocausal_test: FP16 input [3,8] (48 B), rows=3, L=8,
      SOFTMAX flags=0x00, imm0=192 (attn_scale 0.75), imm1=0, imm2=3; 2 TDs
      (input@0, output@48, dtype=1, size=48, shape [3,8]); sram_used=96;
      golden 48 B.

Golden = out/tnp015_fp16_softmax_ref.py (bit-exact Python reference with the
t81 FP16 normalisation: recip_fp16_lut[sum[9:0]] + exponent adjustment).
"""
import os, sys, json, struct
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'builds', 'npu', 'out'))
import tnp015_fp16_softmax_ref as ref

DDR_GRAPH_DATA_BASE = 0x00300000
DDR_GRAPH_IO_BASE   = 0x00400000
OP_G_END       = 0x00
OP_G_DMA_LOAD  = 0x10
OP_G_DMA_STORE = 0x11
OP_G_SOFTMAX   = 0x40
GFLAG_CAUSAL_MASK = 0x10


def encode_instr(opcode, flags=0, dst=0, src0=0, src1=0, src2=0,
                 imm0=0, imm1=0, imm2=0):
    word0 = (src0 << 24) | (dst << 16) | (flags << 8) | opcode
    word1 = (imm0 << 16) | (src2 << 8) | src1
    word2 = imm1 & 0xFFFFFFFF
    word3 = imm2 & 0xFFFFFFFF
    return struct.pack('<IIII', word0, word1, word2, word3)


def encode_tdesc(ddr_addr, sram_addr, size_bytes, shape, rank=2, dtype=0, flags=0):
    s = [0, 0, 0, 0]
    for i, v in enumerate(shape[:4]):
        s[i] = v
    buf = struct.pack('<I', ddr_addr)
    buf += struct.pack('<H', sram_addr & 0xFFFF)
    buf += struct.pack('<H', size_bytes & 0xFFFF)
    buf += struct.pack('<HHHH', s[0], s[1], s[2], s[3])
    buf += struct.pack('<BBB', rank, dtype, flags)
    buf += b'\x00' * 13
    assert len(buf) == 32
    return buf


def f2h(f):
    return struct.unpack('<H', struct.pack('<e', float(f)))[0]


def h2f(h):
    return struct.unpack('<e', struct.pack('<H', h & 0xFFFF))[0]


def make_input(rows, L, seed, lo, hi):
    rng = np.random.RandomState(seed)
    vals = np.round(rng.uniform(lo, hi, size=rows * L), 3)
    return [f2h(float(v)) for v in vals]


def build(name, rows, L, scale_q88, causal, causal_base, seed, lo, hi, exp_lut, recip_lut):
    nbytes = rows * L * 2
    xs = make_input(rows, L, seed, lo, hi)
    data = bytearray()
    for v in xs:
        data.append(v & 0xFF)
        data.append((v >> 8) & 0xFF)
    data = bytes(data)
    golden = ref.softmax_fp16(data, L, rows, scale_q88, causal, causal_base, exp_lut, recip_lut)
    assert len(golden) == nbytes

    flags = GFLAG_CAUSAL_MASK if causal else 0
    prog = b''.join([
        encode_instr(OP_G_DMA_LOAD, src0=0),                                  # load input TD0
        encode_instr(OP_G_SOFTMAX, flags=flags, src0=0, dst=1,
                     imm0=scale_q88, imm1=causal_base & 0xFFFF, imm2=rows),   # rows>1 -> sm_length=shape1
        encode_instr(OP_G_DMA_STORE, src0=1),                                 # store output TD1
        encode_instr(OP_G_END),
    ])
    tds = b''.join([
        encode_tdesc(DDR_GRAPH_DATA_BASE, 0, nbytes, [rows, L], rank=2, dtype=1),
        encode_tdesc(DDR_GRAPH_IO_BASE, nbytes, nbytes, [rows, L], rank=2, dtype=1),
    ])
    ddr_image = bytearray(DDR_GRAPH_DATA_BASE) + bytearray(1024)
    ddr_image[DDR_GRAPH_DATA_BASE:DDR_GRAPH_DATA_BASE + nbytes] = data
    ddr_image = bytes(ddr_image)

    sram_used = 2 * nbytes
    outdir = os.path.join('/home/git/Tiny_NPU/builds/npu/out', name)
    os.makedirs(outdir, exist_ok=True)
    open(os.path.join(outdir, 'program.bin'), 'wb').write(prog)
    open(os.path.join(outdir, 'tdesc.bin'), 'wb').write(tds)
    open(os.path.join(outdir, 'ddr_image.bin'), 'wb').write(ddr_image)
    open(os.path.join(outdir, 'golden.bin'), 'wb').write(golden)
    np.save(os.path.join(outdir, 'golden.npy'), np.frombuffer(golden, dtype=np.int8))
    manifest = {
        'num_instructions': len(prog) // 16,
        'num_descriptors': len(tds) // 32,
        'ddr_image_size': len(ddr_image),
        'golden_size': len(golden),
        'sram_used': sram_used,
        'descriptors': [('input', 0), ('output', 1)],
        'sram_allocs': {
            'input':  {'offset': 0, 'size': nbytes},
            'output': {'offset': nbytes, 'size': nbytes},
        },
    }
    json.dump(manifest, open(os.path.join(outdir, 'manifest.json'), 'w'), indent=2)
    return outdir, data, golden, xs


def stats(golden, rows, L):
    vals = [golden[2 * i] | (golden[2 * i + 1] << 8) for i in range(rows * L)]
    fs = [h2f(v) for v in vals]
    sums = [sum(fs[r * L:(r + 1) * L]) for r in range(rows)]
    return vals, fs, sums


def main():
    exp_lut = ref.load_exp_lut(); recip_lut = ref.load_recip_fp16_lut()   # t81 normalisation
    print("=== TNP-015 FP16 attention graph models ===")
    specs = [
        ('graph037', 'fp16_attention_test',         4, 8, 128, 1, 0, 101, -4.0, 4.0),
        ('graph038', 'fp16_attention_nocausal_test', 3, 8, 192, 0, 0, 202, -2.5, 2.5),
    ]
    built = []
    for (name, tag, rows, L, scale, causal, base, seed, lo, hi) in specs:
        outdir, data, golden, xs = build(name, rows, L, scale, causal, base, seed, lo, hi, exp_lut, recip_lut)
        vals, fs, sums = stats(golden, rows, L)
        nz = sum(1 for v in vals if v != 0)
        print(f"\n[{name} {tag}] input [{rows},{L}] FP16 ({rows*L*2} B), rows={rows}, L={L}, "
              f"scale_q88={scale} (attn_scale={scale/256.0}), causal={causal}, causal_base={base}")
        print(f"  input  values (fp16 bits): {[hex(v) for v in xs]}")
        print(f"  input  floats: {[round(h2f(v), 3) for v in xs]}")
        print(f"  golden: {len(golden)} B, distinct={len(set(vals))}, nonzero={nz}/{len(vals)}, "
              f"range=({min(fs):.5f},{max(fs):.5f}), row sums={[round(s, 5) for s in sums]}")
        print(f"  golden fp16 bits: {[hex(v) for v in vals]}")
        # causal check: masked positions must be exactly 0x0000
        if causal:
            bad = 0
            for r in range(rows):
                for c in range(L):
                    if c > base + r and vals[r * L + c] != 0:
                        bad += 1
            print(f"  causal masked positions non-zero: {bad} (expect 0)")
        # sensitivity: change scale / causal / causal_base
        for lab, (sc, ca, cb) in [
            ('scale=256(1.0)', (256, causal, base)),
            ('scale=64(0.25)', (64, causal, base)),
            ('causal toggled', (scale, 0 if causal else 1, base)),
            ('causal_base+1',  (scale, causal, base + 1)),
        ]:
            if lab.startswith('scale=256') and scale == 256:
                continue
            if lab.startswith('scale=64') and scale == 64:
                continue
            if lab == 'causal toggled' and (0 if causal else 1) == causal:
                continue
            g2 = ref.softmax_fp16(data, L, rows, sc, ca, cb, exp_lut, recip_lut)
            d = sum(1 for a, b in zip(golden, g2) if a != b)
            print(f"  sensitivity [{lab}]: golden differs in {d}/{len(golden)} bytes")
        built.append((name, outdir, golden))
    print("\nmanifest / hashes:")
    import hashlib
    for (name, outdir, golden) in built:
        h = {f: hashlib.sha256(open(os.path.join(outdir, f), 'rb').read()).hexdigest()[:16]
             for f in ('program.bin', 'tdesc.bin', 'ddr_image.bin', 'golden.bin', 'manifest.json')}
        print(f"  {name}: " + " ".join(f"{k}={v}" for k, v in h.items()))


if __name__ == '__main__':
    main()
