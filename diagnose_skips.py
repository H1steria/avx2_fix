#!/usr/bin/env python3
"""diagnose_skips.py - explain exactly why <5B sites were not patched. Run on the ORIGINAL exe."""
import argparse, bisect, json
import numpy as np
import pefile
from capstone import (Cs, CS_ARCH_X86, CS_MODE_64, CS_GRP_CALL, CS_GRP_JUMP, CS_GRP_RET,
                      CS_GRP_INT, CS_GRP_IRET, CS_GRP_PRIVILEGE)
from capstone.x86_const import X86_OP_IMM

ap = argparse.ArgumentParser()
ap.add_argument("--exe", required=True, help="ORIGINAL unpatched exe")
ap.add_argument("--report", help="*.patch_report.json (its 'skipped' list is analysed)")
ap.add_argument("--rva", action="append", default=[], help="extra RVA (repeatable)")
ap.add_argument("--only", default="branch target", help="substring filter on skip reason ('' = all)")
ap.add_argument("--limit", type=int, default=100)
ap.add_argument("--out", default="skip_diagnosis.txt")
a = ap.parse_args()

sites, patched = {}, []
if a.report:
    rep = json.load(open(a.report, encoding="utf-8"))
    for s in rep.get("skipped", []):
        if "rva" in s and a.only in s.get("reason", ""):
            sites[int(s["rva"], 16)] = (s.get("hits", 0), s.get("reason", ""))
    patched = sorted((int(p["rva"], 16), int(p["rva"], 16) + p["original_length"]) for p in rep.get("patched", []))
for r in a.rva:
    sites.setdefault(int(r, 0), (0, "requested"))
order = sorted(sites, key=lambda r: -sites[r][0])[:a.limit]
pstarts = [p[0] for p in patched]

pe = pefile.PE(a.exe, fast_load=True)
base = pe.OPTIONAL_HEADER.ImageBase
md = Cs(CS_ARCH_X86, CS_MODE_64); md.detail = True

def read(rva, n):
    for s in pe.sections:
        va = s.VirtualAddress
        if va <= rva < va + max(s.Misc_VirtualSize, s.SizeOfRawData):
            d = rva - va
            n = min(n, s.SizeOfRawData - d)
            return pe.__data__[s.PointerToRawData + d: s.PointerToRawData + d + max(n, 0)]
    return b""

dd = pe.OPTIONAL_HEADER.DATA_DIRECTORY[3]
arr = np.frombuffer(read(dd.VirtualAddress, dd.Size), dtype="<u4")
arr = arr[:len(arr) // 3 * 3].reshape(-1, 3)
fb, fe = arr[:, 0].tolist(), arr[:, 1].tolist()

def fidx(rva):
    i = bisect.bisect_right(fb, rva) - 1
    return i if i >= 0 and rva < fe[i] else None

fcache, tcache = {}, {}
def decode_fn(i):
    if i not in fcache:
        fcache[i] = [] if fe[i] - fb[i] > 0x100000 else list(md.disasm(read(fb[i], fe[i] - fb[i]), base + fb[i]))
    return fcache[i]

def dtgt(i):
    if i not in tcache:
        t = {}
        for ins in decode_fn(i):
            if (ins.group(CS_GRP_JUMP) or ins.group(CS_GRP_CALL)) and ins.operands and ins.operands[0].type == X86_OP_IMM:
                t.setdefault(ins.operands[0].imm - base, []).append(ins.address - base)
        tcache[i] = t
    return tcache[i]

# ---- window RVAs around every site
win, plans = set(), {}
for rva in order:
    i = fidx(rva)
    ins = decode_fn(i) if i is not None else list(md.disasm(read(rva, 48), base + rva, count=8))
    idx = next((k for k, x in enumerate(ins) if x.address - base == rva), None)
    plans[rva] = (i, ins, idx)
    if idx is not None:
        for x in ins[max(0, idx - 6): idx + 6]:
            win.add(x.address - base)
wr = np.array(sorted(win), dtype=np.int64)

def inset(x, ref):
    if not len(ref):
        return np.zeros(len(x), bool)
    k = np.searchsorted(ref, x)
    k[k >= len(ref)] = len(ref) - 1
    return ref[k] == x

ext = {}
def add_ext(t, s, kind):
    for tt, ss in zip(t.tolist(), s.tolist()):
        ext.setdefault(tt, []).append((kind, ss))

CH = 1 << 24
print("scanning executable sections for rel32 branches ...")
for s in pe.sections:
    if not s.Characteristics & 0x20000000:
        continue
    buf = np.frombuffer(pe.__data__, dtype=np.uint8, count=s.SizeOfRawData, offset=s.PointerToRawData)
    for st in range(0, len(buf), CH):
        c = buf[st: st + CH + 6]
        for ilen, dpos in ((5, 1), (6, 2)):
            if ilen == 5:
                m = (c == 0xE8) | (c == 0xE9)
            else:
                m = np.zeros(len(c), bool)
                m[:-1] = (c[:-1] == 0x0F) & (c[1:] >= 0x80) & (c[1:] <= 0x8F)
            cand = np.flatnonzero(m)
            cand = cand[(cand < CH) & (cand + ilen <= len(c))]
            if not cand.size:
                continue
            raw = (c[cand + dpos].astype(np.uint32) | (c[cand + dpos + 1].astype(np.uint32) << 8)
                   | (c[cand + dpos + 2].astype(np.uint32) << 16) | (c[cand + dpos + 3].astype(np.uint32) << 24))
            tgt = cand.astype(np.int64) + (s.VirtualAddress + st + ilen) + raw.view(np.int32).astype(np.int64)
            hit = inset(tgt, wr)
            add_ext(tgt[hit], cand[hit] + s.VirtualAddress + st, "rel32")

print("scanning data sections for jump-table entries ...")
wva = wr + base
for s in pe.sections:
    if s.Characteristics & 0x20000000:
        continue
    for width, dt, ref in ((4, "<u4", wr), (8, "<u8", wva)):
        n = s.SizeOfRawData // width
        if not n:
            continue
        arr_ = np.frombuffer(pe.__data__, dtype=dt, count=n, offset=s.PointerToRawData)
        step = CH // width
        for st in range(0, n, step):
            cc = arr_[st: st + step].astype(np.int64)
            hit = np.flatnonzero(inset(cc, ref))
            if hit.size:
                tg = cc[hit] - (base if width == 8 else 0)
                add_ext(tg, s.VirtualAddress + (st + hit) * width, f"table{width * 8}[{s.Name.rstrip(b'\0').decode()}]")

def srcs(rva, fi):
    out = []
    if fi is not None:
        out += [f"branch@0x{x:X}" for x in dtgt(fi).get(rva, [])]
    out += [f"{k}@0x{x:X}" for k, x in ext.get(rva, [])]
    return out

def overl(lo, hi):
    i = bisect.bisect_left(pstarts, hi)
    for k in range(max(0, i - 8), i):
        if patched[k][0] < hi and patched[k][1] > lo:
            return patched[k]
    return None

lines, tally = [], {"FEASIBLE": 0, "BLOCKED": 0, "OTHER": 0}
for rva in order:
    hits, reason = sites[rva]
    fi, ins, idx = plans[rva]
    lines.append(f"\n=== 0x{rva:X} hits={hits}\n    reason: {reason}")
    lines.append(f"    function: {'0x%X-0x%X' % (fb[fi], fe[fi]) if fi is not None else 'NONE (.pdata missing: no head-steal possible)'}")
    if idx is None:
        lines.append("    site is not on a decoded instruction boundary"); tally["OTHER"] += 1; continue
    for k in range(max(0, idx - 6), min(len(ins), idx + 6)):
        x = ins[k]; r = x.address - base
        sr = srcs(r, fi)
        mark = ">" if k == idx else " "
        flag = ("T" if sr else "-") + ("P" if overl(r, r + x.size) else "-")
        lines.append(f"   {mark}{flag} 0x{r:X} {x.bytes.hex(' '):<26} {x.mnemonic} {x.op_str}" + (f"   <= {', '.join(sr[:6])}" if sr else ""))
    if ins[idx].size >= 5:
        lines.append("    site is >=5 bytes: this skip is NOT a branch-target problem (see reason)"); tally["OTHER"] += 1; continue
    feasible = False
    for s_ in range(max(0, idx - 4), idx + 1):
        tot, e = 0, None
        for k in range(s_, min(len(ins), idx + 4)):
            tot += ins[k].size
            if k >= idx and tot >= 5:
                e = k; break
        if e is None:
            continue
        why = []
        for k in range(s_, e + 1):
            x = ins[k]; r = x.address - base
            if k > s_ and srcs(r, fi):
                why.append(f"0x{r:X} is a branch target <= {', '.join(srcs(r, fi)[:3])}")
            if k != idx:
                pr = overl(r, r + x.size)
                if pr:
                    why.append(f"0x{r:X} overlaps already-patched 0x{pr[0]:X}-0x{pr[1]:X}")
                mn = x.mnemonic
                if any(x.group(g) for g in (CS_GRP_CALL, CS_GRP_RET, CS_GRP_INT, CS_GRP_IRET, CS_GRP_PRIVILEGE)) \
                        or mn.startswith(("loop", "xbegin", "jrcxz", "jcxz", "jecxz")):
                    why.append(f"{mn} at 0x{r:X} cannot be stolen")
                elif x.group(CS_GRP_JUMP) and not (k == e or (k < idx and mn != "jmp")):
                    why.append(f"{mn} at 0x{r:X} would sit in the middle of the span")
        a_, b_ = ins[s_].address - base, ins[e].address + ins[e].size - base
        lines.append(f"    span 0x{a_:X}-0x{b_:X} ({b_ - a_}B): " + ("OK" if not why else "BLOCKED: " + "; ".join(why)))
        feasible |= not why
    tally["FEASIBLE" if feasible else "BLOCKED"] += 1
    lines.append("    VERDICT: " + ("a safe span exists -> if the patcher still skipped it, the cause is inside the patcher (plan overlap / stub error)"
                                    if feasible else "no safe span -> only the VEH fallback, or manual branch retargeting"))

lines.append(f"\nSUMMARY {tally}")
open(a.out, "w", encoding="utf-8").write("\n".join(lines))
print("\n".join(lines)); print(f"\nwritten: {a.out}")