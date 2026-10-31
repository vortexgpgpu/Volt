#!/usr/bin/env python3
"""Count Vortex extension instructions in a kernel disassembly (llvm-objdump -D output).

llvm-objdump does not decode every Vortex instruction (TCU and DXA show up as <unknown>),
so the 32-bit words are classified by their encoding instead:
  custom-0 opcode 0x0b, R-type: funct7 = 0 (warp control), 1 (vote/shuffle), 2 (TCU), 3 (DXA)
usage: isa_count.py kernel.dump [--csv]
"""
import re
import sys

CLASSES = [
    # (name, funct7, funct3 or None)
    ("tcu_mma",     2, 0),     # TCU dense MMA (vx_tensor.h mma_sync)
    ("tcu_mma_sp",  2, 1),     # TCU sparse MMA
    ("tcu_ld",      2, 2),     # TCU_LD (metadata load)
    ("dxa",         3, None),  # DXA engine command (vx_dxa.h)
    ("vote",        1, (0, 1, 2, 3)),
    ("shfl",        1, (4, 5, 6, 7)),
    ("split_join",  0, (2, 3)),
    ("barrier",     0, (4, 6)),
]

def classify(word):
    if word & 0x7F != 0x0B:
        return None
    f3 = (word >> 12) & 7
    f7 = word >> 25
    for name, c7, c3 in CLASSES:
        if f7 != c7:
            continue
        if c3 is None or f3 == c3 or (isinstance(c3, tuple) and f3 in c3):
            return name
    return None

def main():
    path = sys.argv[1]
    counts = {name: 0 for name, _, _ in CLASSES}
    pat = re.compile(r"^\s*[0-9a-f]+:\s+([0-9a-f]{8})\s")
    sec = re.compile(r"^Disassembly of section (\S+):")
    in_code = False
    with open(path, errors="replace") as f:
        for line in f:
            s = sec.match(line)
            if s:  # objdump -D also "disassembles" data sections: count code only
                in_code = s.group(1).startswith((".text", ".init", ".fini"))
                continue
            m = pat.match(line) if in_code else None
            if m:
                c = classify(int(m.group(1), 16))
                if c:
                    counts[c] += 1
    if "--csv" in sys.argv:
        print(",".join(str(counts[n]) for n, _, _ in CLASSES))
    else:
        print(" ".join(f"{n}={counts[n]}" for n, _, _ in CLASSES))

if __name__ == "__main__":
    main()
