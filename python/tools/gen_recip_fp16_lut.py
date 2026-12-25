#!/usr/bin/env python3
"""Generate the ROM body of rtl/ops/recip_fp16_lut.sv:
T(m) = fp16_rne(1 / (1 + m/1024)) for m = 0..1023 (run from the tiny-NPU repo
root with the project venv; numpy does the round-to-nearest-even conversion)."""
import numpy as np
vals = [int(np.float16(1.0 / (1.0 + m / 1024.0)).view(np.uint16)) for m in range(1024)]
assert vals[0] == 0x3C00 and vals[1] == 0x3BFE
assert all((v >> 10) & 0x1F == 14 for v in vals[1:])
body = "\n".join("        rom[%4d] = 16'h%04X;" % (m, vals[m]) for m in range(1024))
src = open("rtl/ops/recip_fp16_lut.sv").read()
a = src.index("    initial begin\n") + len("    initial begin\n")
b = src.index("    end\n\n    always_ff", a)
open("rtl/ops/recip_fp16_lut.sv", "w").write(src[:a] + body + "\n" + src[b:])
print("wrote rtl/ops/recip_fp16_lut.sv", len(vals), "entries")
