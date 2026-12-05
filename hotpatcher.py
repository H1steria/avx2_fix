#!/usr/bin/env python3
"""Offline x64 BMI1/BMI2/FMA3 hotpatcher.

Supports:
  - RORX, SHLX, SHRX, SARX, BZHI, MULX, ANDN (register & base/index memory, including RSP bases).
  - VFMADD213SS, VFMADD132SS, VFMADD231SS (scalar FMA3 via native AVX1 vmulss + vaddss).
  - Incremental patching: extends existing .avx2fx sections, preserving prior patches.

Dependencies: capstone, keystone-engine
    python -m pip install capstone keystone-engine
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import shutil
import struct
import sys
import time
import bisect
from dataclasses import dataclass, asdict
from pathlib import Path

FMA3_SUPPORTED = (
    {f"v{op}{order}{suf}" for op in ("fmadd", "fmsub", "fnmadd", "fnmsub")
     for order in ("132", "213", "231") for suf in ("ss", "sd", "ps", "pd")}
    | {f"v{op}{order}{suf}" for op in ("fmaddsub", "fmsubadd")
       for order in ("132", "213", "231") for suf in ("ps", "pd")}
)
SUPPORTED = {
    "rorx", "shlx", "shrx", "sarx", "bzhi", "mulx", "andn", "tzcnt", "lzcnt", "movbe",
    "blsr", "blsi", "blsmsk",
    "vpxor", "vpor", "vpand", "vpandn", "vextracti128", "vinserti128", "vbroadcasti128",
    "vperm2i128", "vpblendd", "vpblendw", "vpalignr",
    "vpbroadcastb", "vpbroadcastw", "vpbroadcastd", "vpbroadcastq", "vbroadcastss", "vbroadcastsd",
    "vpshufb", "vpshufhw", "vpshuflw", "vpshufd", "vpcmpgtq", "vpcmpeqq",
    "vpcmpgtb", "vpcmpgtw", "vpcmpgtd", "vpcmpeqb", "vpcmpeqw", "vpcmpeqd",
    "vpsrlw", "vpsrld", "vpsrlq", "vpsllw", "vpslld", "vpsllq", "vpsraw", "vpsrad",
    "vpsllvd", "vpsrlvd", "vpsravd", "vpsllvq", "vpsrlvq",
    "vgatherdps", "vpgatherdd", "vgatherqpd", "vpgatherqq",
    "vgatherdpd", "vpgatherdq", "vgatherqps", "vpgatherqd",
    "vpmovsxbw", "vpmovzxbw", "vpmovsxwd", "vpmovzxwd", "vpmovsxdq", "vpmovzxdq",
    "vpmovsxbd", "vpmovzxbd", "vpmovsxwq", "vpmovzxwq", "vpmovsxbq", "vpmovzxbq",
    "vpermq", "vpermpd", "vpermps", "vpermd",
    "vpmaskmovq", "vpmaskmovd",
    "vpaddb", "vpaddw", "vpaddd", "vpaddq", "vpsubb", "vpsubw", "vpsubd", "vpsubq",
    "vpaddsb", "vpaddsw", "vpaddusb", "vpaddusw", "vpsubsb", "vpsubsw", "vpsubusb", "vpsubusw",
    "vpminsb", "vpminsw", "vpminsd", "vpminub", "vpminuw", "vpminud",
    "vpmaxsb", "vpmaxsw", "vpmaxsd", "vpmaxub", "vpmaxuw", "vpmaxud",
    "vpmulld", "vpmullw", "vpmulhw", "vpmulhuw", "vpmuludq", "vpmuldq", "vpmulhrsw",
    "vpmaddwd", "vpmaddubsw", "vpavgb", "vpavgw",
    "vpsignb", "vpsignw", "vpsignd", "vphaddw", "vphaddd", "vphaddsw", "vphsubw", "vphsubd", "vphsubsw",
    "vpsadbw", "vpunpckhbw", "vpunpcklbw", "vpunpckhwd", "vpunpcklwd",
    "vpunpckhdq", "vpunpckldq", "vpunpckhqdq", "vpunpcklqdq",
    "vpackuswb", "vpackusdw", "vpacksswb", "vpackssdw",
} | FMA3_SUPPORTED
BMI2_ALL = set(SUPPORTED) | {"pdep", "pext"}
SECTION_NAME = b".avx2fx"
IMAGE_SCN_CNT_CODE = 0x00000020
IMAGE_SCN_MEM_EXECUTE = 0x20000000
IMAGE_SCN_MEM_READ = 0x40000000


class PatchError(Exception):
    pass


_PROGRESS_CFG = {"enabled": True}
_SAFE_MERGE = {"on": True}  # safe by default; --unsafe-merge disables it
_NO_INLINE_MERGE = {"on": False}  # --no-inline-merge: disables the safe-mode fold into an inline site
_LIVENESS = {"on": False, "info": {}}  # disabled by default: straight-line liveness without CFG is unsafe
_USE_LAHF = {"on": False}  # disabled by default: pushfq/popfq preserves all flags without clobbering RAX
# --overrides: stubs escritos por un LLM y validados por llm_patch_pack.py check.
#   by_module[nombre_binario_en_minusculas][VA_del_sitio] = item ; active = los del binario que se esta parcheando
_OVERRIDES = {"by_module": {}, "active": {}, "module": "", "used": {}, "rejected": 0}


def load_overrides(paths) -> int:
    """Carga overrides*.json (clave "overrides"). Solo entradas con status "ok" que hayan PASADO verify_overrides.py
    (verification.passed) y cuyo stub no haya cambiado desde entonces (sha256). Devuelve cuantas cargo."""
    n = 0
    for path in paths:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        for item in data.get("overrides", []):
            if item.get("status") != "ok" or not item.get("stub_asm") or not item.get("va"):
                continue
            ver = item.get("verification") or {}
            if (not ver.get("passed")
                    or ver.get("stub_sha256") != hashlib.sha256("\n".join(item["stub_asm"]).encode()).hexdigest()):
                _OVERRIDES["rejected"] += 1
                continue
            mod = str(item.get("module", "")).lower()
            _OVERRIDES["by_module"].setdefault(mod, {})[parse_int(item["va"], "va")] = item
            n += 1
    return n


def _hex_prefix_len(s: str) -> int:
    i = 2 if s[:2].lower() == "0x" else 0
    while i < len(s) and s[i] in "0123456789abcdefABCDEF":
        i += 1
    return i


def _assemble_override(ks, lines: list[str], stub_va: int) -> bytes:
    """Ensambla un stub de override. `rip@0xVA` dentro de un operando de memoria = referencia RIP-relativa al VA
    absoluto: aqui se calcula el desplazamiento (Keystone codifica [rip + n] como disp32 crudo relativo al final
    de la instruccion). Con rip@ el stub debe ser lineal (sin etiquetas): se ensambla instruccion por instruccion."""
    if not any("rip@" in ln for ln in lines):
        return assemble(ks, "\n".join(lines), stub_va)
    if any(ln.strip().endswith(":") for ln in lines):
        raise PatchError("override: rip@ no se puede combinar con etiquetas")
    out = bytearray()
    for ln in lines:
        cur = stub_va + len(out)
        if "rip@" not in ln:
            out += assemble(ks, ln, cur)
            continue
        head, rest = ln.split("rip@", 1)
        n = _hex_prefix_len(rest)
        if n <= 2 or "rip@" in rest[n:]:
            raise PatchError(f"override: rip@ mal formado (un solo rip@0xVA por instruccion): {ln!r}")
        target, tail = int(rest[:n], 16), rest[n:]
        size = len(assemble(ks, f"{head}rip + 0{tail}", cur))  # el largo no depende del desplazamiento
        disp = target - (cur + size)
        enc = assemble(ks, f"{head}rip {'-' if disp < 0 else '+'} 0x{abs(disp):X}{tail}", cur)
        if len(enc) != size:
            raise PatchError(f"override: el desplazamiento RIP cambio el tamano de {ln!r}")
        out += enc
    return bytes(out)


def _override_stub(ks, site_va: int, stub_va: int) -> bytes | None:
    """Bytes del override para el sitio `site_va`, ensamblados en `stub_va`; None si no hay o si falla."""
    item = _OVERRIDES["active"].get(site_va)
    if item is None:
        return None
    try:
        body = _assemble_override(ks, item["stub_asm"], stub_va)
    except PatchError as exc:
        print(f"WARNING: override de 0x{site_va:X} rechazado, se usa el stub automatico: {exc}", file=sys.stderr)
        _OVERRIDES["active"].pop(site_va, None)
        return None
    _OVERRIDES["used"][(_OVERRIDES["module"], site_va)] = {
        "module": _OVERRIDES["module"], "va": f"0x{site_va:X}", "rva": item.get("rva"), "note": item.get("note", ""),
        "old_stub_asm": item.get("old_stub_asm", []), "new_stub_asm": item["stub_asm"], "stub_len": len(body),
    }
    return body


def disasm_after_site(pe, md, rva: int, count: int = 14) -> list[str]:
    """Las siguientes `count` instrucciones desde `rva` (lo que ejecuta el codigo al volver del stub)."""
    try:
        off, sec = pe.rva_to_offset(rva, 1)
        avail = min(count * 15, sec["raw_ptr"] + sec["raw_size"] - off)
        out: list[str] = []
        for ins in md.disasm(bytes(pe.data[off:off + avail]), pe.image_base + rva):
            out.append(f"0x{ins.address:X}: {ins.mnemonic} {ins.op_str}".rstrip())
            if len(out) >= count or ins.mnemonic.lower() in ("ret", "jmp", "int3", "ud2"):
                break
        return out
    except Exception:
        return []


def dead_after_scan(pe, md, rva: int) -> dict:
    """Resultado de analyze_liveness (escaneo lineal, se detiene en el primer salto/call) para el reporte."""
    flags_dead, gprs, vecs = analyze_liveness(pe, md, rva)
    return {"flags": bool(flags_dead), "gprs": sorted(gprs), "ymm": [int(v) for v in vecs]}


def rip_target_vas(md, insns, X86_OP_MEM: int) -> list[str]:
    """VAs absolutos de los operandos [rip + disp] de las instrucciones capstone dadas."""
    out: list[str] = []
    for ins in insns:
        for op in ins.operands:
            if op.type == X86_OP_MEM and op.mem.base and md.reg_name(op.mem.base).lower() == "rip":
                out.append(f"0x{ins.address + ins.size + op.mem.disp:X}")
    return out


class Progress:
    """Dependency-free progress bar on stderr (throttled, with rate and ETA)."""

    def __init__(self, label: str, total: int, min_interval: float = 0.25):
        self.label, self.total = label, max(1, total)
        self.t0 = time.monotonic()
        self.last = 0.0
        self.min_interval = min_interval
        self.shown = False

    @staticmethod
    def _fmt(sec: float) -> str:
        sec = int(sec)
        return f"{sec // 3600:d}:{sec % 3600 // 60:02d}:{sec % 60:02d}" if sec >= 3600 else f"{sec // 60:d}:{sec % 60:02d}"

    def update(self, n: int, extra: str = "") -> None:
        if not _PROGRESS_CFG["enabled"]:
            return
        now = time.monotonic()
        if now - self.last < self.min_interval and n < self.total:
            return
        self.last = now
        el = max(now - self.t0, 1e-6)
        rate = n / el
        eta = (self.total - n) / rate if rate > 0 else 0
        frac = min(1.0, n / self.total)
        fill = int(30 * frac)
        sys.stderr.write(
            f"\r{self.label:<16} [{'#' * fill}{'.' * (30 - fill)}] {frac * 100:5.1f}% "
            f"{n}/{self.total} | {rate:,.0f}/s | {self._fmt(el)} ETA {self._fmt(eta)} {extra}\x1b[K"
        )
        sys.stderr.flush()
        self.shown = True

    def done(self) -> None:
        if not _PROGRESS_CFG["enabled"] or not self.shown:
            return
        sys.stderr.write(f"\r{self.label:<16} done in {self._fmt(time.monotonic() - self.t0)}\x1b[K\n")
        sys.stderr.flush()


class RangeSet:
    """Sorted (start, end) ranges with O(log n) overlap queries."""

    def __init__(self):
        self._r: list[tuple[int, int]] = []
        self._starts: list[int] = []
        self._max_len = 0

    def append(self, rng: tuple[int, int]) -> None:
        a, b = rng
        i = bisect.bisect_left(self._starts, a)
        self._starts.insert(i, a)
        self._r.insert(i, (a, b))
        self._max_len = max(self._max_len, b - a)

    def overlaps(self, start: int, end: int) -> bool:
        hi = bisect.bisect_left(self._starts, end)
        lo = bisect.bisect_left(self._starts, start - self._max_len)
        for k in range(lo, hi):
            a, b = self._r[k]
            if a < end and b > start:
                return True
        return False


def make_fast_md():
    from capstone import Cs, CS_ARCH_X86, CS_MODE_64
    m = Cs(CS_ARCH_X86, CS_MODE_64)
    m.detail = False
    return m


class FnCache:
    """Decodes each .pdata function once (lite, no detail) and caches instruction starts."""

    def __init__(self, pe, pdata, max_entries: int = 16):
        self.pe, self.pdata, self.max_entries = pe, pdata, max_entries
        self.fast = make_fast_md()
        self._c: dict[int, tuple[dict[int, int], list[int]]] = {}

    def _entry(self, fn_b: int, fn_e: int):
        ent = self._c.get(fn_b)
        if ent is None:
            off, _ = self.pe.rva_to_offset(fn_b, fn_e - fn_b)
            data = bytes(self.pe.data[off:off + (fn_e - fn_b)])
            d: dict[int, int] = {}
            for addr, size, _m, _o in self.fast.disasm_lite(data, self.pe.image_base + fn_b):
                d[addr - self.pe.image_base] = size
            ent = (d, list(d.keys()))
            if len(self._c) >= self.max_entries:
                self._c.pop(next(iter(self._c)))
            self._c[fn_b] = ent
        return ent

    def starts(self, fn_b: int, fn_e: int) -> dict[int, int]:
        return self._entry(fn_b, fn_e)[0]

    def decode_before(self, fn_b: int, fn_e: int, rva: int, md, n: int = 6) -> list:
        d, keys = self._entry(fn_b, fn_e)
        idx = bisect.bisect_left(keys, rva)
        if idx >= len(keys) or keys[idx] != rva or idx == 0:
            return []
        start = keys[max(0, idx - n)]
        off, _ = self.pe.rva_to_offset(start, rva - start)
        return list(md.disasm(bytes(self.pe.data[off:off + (rva - start)]), self.pe.image_base + start))

    def is_real_branch(self, sec_bytes: bytes, base_rva: int, pos: int, ins_len: int, md) -> bool:
        src_rva = base_rva + pos
        fn = _pdata_contains(self.pdata, src_rva)
        if fn is not None:
            try:
                return self.starts(*fn).get(src_rva) == ins_len
            except PatchError:
                pass
        from capstone import CS_GRP_CALL, CS_GRP_JUMP
        decoded = list(md.disasm(sec_bytes[pos:pos + ins_len], self.pe.image_base + src_rva, count=1))
        if not decoded or decoded[0].size != ins_len:
            return False
        if not (decoded[0].group(CS_GRP_CALL) or decoded[0].group(CS_GRP_JUMP)):
            return False
        src_va = self.pe.image_base + src_rva
        for back in range(max(0, pos - 32), pos):
            stream = list(md.disasm(sec_bytes[back:pos], base_rva + back + self.pe.image_base))
            if len(stream) >= 2 and (stream[-1].address + stream[-1].size) == src_va:
                return True
        return False


_SCAN_PREFILTER = re.compile(rb"[\xc4\xc5]|\x0f\x38[\xf0\xf1]|\x0f[\xbc\xbd]")


def align_up(value: int, alignment: int) -> int:
    if alignment <= 0:
        raise PatchError(f"Invalid alignment: {alignment}")
    return (value + alignment - 1) & ~(alignment - 1)


def parse_int(value: str | int | None, field: str) -> int:
    if value is None:
        raise PatchError(f"Missing {field}")
    if isinstance(value, int):
        return value
    s = str(value).strip().replace("`", "")
    try:
        return int(s, 0)
    except ValueError:
        try:
            return int(s, 16)
        except ValueError as exc:
            raise PatchError(f"Invalid {field}: {value!r}") from exc


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def parse_hex_bytes(value: str) -> bytes:
    tokens = re.findall(r"(?i)(?:0x)?([0-9a-f]{2})", value or "")
    if not tokens:
        raise PatchError(f"Could not parse instruction bytes: {value!r}")
    return bytes(int(x, 16) for x in tokens)


@dataclass
class Hotspot:
    rva: int
    va: int
    hits: int
    handled: str
    mnemonic: str
    length: int
    raw_bytes: bytes
    module: str = "MAIN"
    status: str = ""
    reason: str = ""


@dataclass
class PatchRecord:
    rva: str
    file_offset: str
    va: str
    hits: int
    mnemonic: str
    operands: str
    patch_type: str
    original_bytes: str
    original_length: int
    stub_rva: str
    stub_bytes: str
    replacement_bytes: str
    replacement_length: int
    return_rva: str


class PEImage:
    def __init__(self, data: bytes):
        self.data = bytearray(data)
        self._parse()

    def _u16(self, off: int) -> int:
        self._bounds(off, 2)
        return struct.unpack_from("<H", self.data, off)[0]

    def _u32(self, off: int) -> int:
        self._bounds(off, 4)
        return struct.unpack_from("<I", self.data, off)[0]

    def _put_u16(self, off: int, value: int) -> None:
        self._bounds(off, 2)
        struct.pack_into("<H", self.data, off, value)

    def _put_u32(self, off: int, value: int) -> None:
        self._bounds(off, 4)
        struct.pack_into("<I", self.data, off, value)

    def _bounds(self, off: int, size: int) -> None:
        if off < 0 or size < 0 or off + size > len(self.data):
            raise PatchError(f"PE structure outside file: offset=0x{off:X}, size=0x{size:X}")

    def _parse(self) -> None:
        if len(self.data) < 0x40 or self.data[:2] != b"MZ":
            raise PatchError("Input is not an MZ executable")
        self.pe_off = self._u32(0x3C)
        self._bounds(self.pe_off, 24)
        if self.data[self.pe_off:self.pe_off + 4] != b"PE\0\0":
            raise PatchError("Missing PE signature")

        self.coff_off = self.pe_off + 4
        self.machine = self._u16(self.coff_off)
        self.num_sections = self._u16(self.coff_off + 2)
        if self.num_sections >= 96:
            raise PatchError(f"PE already has {self.num_sections} sections; refusing to exceed loader limit")
        self.opt_size = self._u16(self.coff_off + 16)
        self.opt_off = self.coff_off + 20
        self._bounds(self.opt_off, self.opt_size)
        self.magic = self._u16(self.opt_off)
        if self.machine != 0x8664 or self.magic != 0x20B:
            raise PatchError(
                f"Only AMD64 PE32+ is supported (machine=0x{self.machine:04X}, optional magic=0x{self.magic:04X})"
            )
        if self.opt_size < 112:
            raise PatchError("PE32+ optional header is unexpectedly short")

        self.image_base = struct.unpack_from("<Q", self.data, self.opt_off + 24)[0]
        self.section_alignment = self._u32(self.opt_off + 32)
        self.file_alignment = self._u32(self.opt_off + 36)
        self.size_of_image_off = self.opt_off + 56
        self.size_of_headers = self._u32(self.opt_off + 60)
        self.size_of_image = self._u32(self.opt_off + 56)
        self.checksum_off = self.opt_off + 64
        self.num_dirs = self._u32(self.opt_off + 108)
        self.data_dirs_off = self.opt_off + 112
        if not self.section_alignment or not self.file_alignment:
            raise PatchError("Invalid PE section/file alignment")

        self.section_table = self.opt_off + self.opt_size
        self._bounds(self.section_table, self.num_sections * 40)
        self.sections = []
        for i in range(self.num_sections):
            off = self.section_table + i * 40
            name = bytes(self.data[off:off + 8]).split(b"\0", 1)[0].decode("ascii", "replace")
            virtual_size, virtual_address, raw_size, raw_ptr = struct.unpack_from("<IIII", self.data, off + 8)
            characteristics = self._u32(off + 36)
            self.sections.append({
                "name": name, "header_offset": off, "virtual_size": virtual_size,
                "virtual_address": virtual_address, "raw_size": raw_size,
                "raw_ptr": raw_ptr, "characteristics": characteristics,
            })

    def section_by_name(self, name: str) -> dict | None:
        for sec in self.sections:
            if sec["name"] == name:
                return sec
        return None

    def section_for_rva(self, rva: int) -> dict:
        if rva < 0 or rva >= self.size_of_image:
            raise PatchError(
                f"RVA 0x{rva:X} is outside SizeOfImage (0x{self.size_of_image:X}); "
                "verify that the profiler CSV RVA column contains an executable RVA, not an external VA"
            )
        matches = []
        for sec in self.sections:
            start = sec["virtual_address"]
            span = max(sec["virtual_size"], sec["raw_size"])
            if start <= rva < start + span:
                matches.append(sec)
        if len(matches) != 1:
            if not matches:
                raise PatchError(f"RVA 0x{rva:X} is not inside a PE section")
            raise PatchError(f"RVA 0x{rva:X} belongs to overlapping PE sections")
        return matches[0]

    def rva_to_offset(self, rva: int, size: int = 1) -> tuple[int, dict]:
        sec = self.section_for_rva(rva)
        delta = rva - sec["virtual_address"]
        if delta < 0 or delta + size > sec["raw_size"]:
            raise PatchError(
                f"RVA 0x{rva:X} is in virtual section {sec['name']} but not fully backed by raw file data "
                f"(delta=0x{delta:X}, requested=0x{size:X}, raw_size=0x{sec['raw_size']:X})"
            )
        off = sec["raw_ptr"] + delta
        self._bounds(off, size)
        return off, sec

    def plan_new_section(self, payload_size: int) -> tuple[int, int, int, int, int]:
        new_header = self.section_table + self.num_sections * 40
        if new_header + 40 > self.size_of_headers:
            raise PatchError(
                "There is no 40-byte spare section-header slot inside SizeOfHeaders. "
                "Refusing to shift existing PE sections."
            )
        first_raw = min((s["raw_ptr"] for s in self.sections if s["raw_ptr"]), default=len(self.data))
        if new_header + 40 > first_raw:
            raise PatchError("New section header would overlap the first raw section")

        raw_ptr = align_up(len(self.data), self.file_alignment)
        raw_size = align_up(payload_size, self.file_alignment)
        max_virtual_end = max(
            s["virtual_address"] + max(s["virtual_size"], s["raw_size"])
            for s in self.sections
        )
        new_rva = align_up(max_virtual_end, self.section_alignment)
        new_size_image = align_up(new_rva + payload_size, self.section_alignment)
        return new_header, raw_ptr, raw_size, new_rva, new_size_image

    def add_section(self, payload: bytes, name: bytes = SECTION_NAME) -> dict:
        if len(name) > 8:
            raise PatchError("PE section name must be at most 8 bytes")
        new_header, raw_ptr, raw_size, new_rva, new_size_image = self.plan_new_section(len(payload))
        if self.image_base + new_rva > 0xFFFFFFFFFFFFFFFF:
            raise PatchError("New section VA overflow")

        self.data.extend(b"\0" * (raw_ptr - len(self.data)))
        self.data.extend(payload)
        self.data.extend(b"\0" * (raw_size - len(payload)))

        hdr = bytearray(40)
        hdr[0:8] = name.ljust(8, b"\0")
        struct.pack_into("<IIII", hdr, 8, len(payload), new_rva, raw_size, raw_ptr)
        struct.pack_into("<I", hdr, 36, IMAGE_SCN_CNT_CODE | IMAGE_SCN_MEM_EXECUTE | IMAGE_SCN_MEM_READ)
        self.data[new_header:new_header + 40] = hdr

        self._put_u16(self.coff_off + 2, self.num_sections + 1)
        self._put_u32(self.size_of_image_off, new_size_image)
        old_code_size = self._u32(self.opt_off + 4)
        self._put_u32(self.opt_off + 4, min(0xFFFFFFFF, old_code_size + raw_size))
        if self.num_dirs > 4 and self.opt_size >= 112 + (5 * 8):
            cert_dir = self.data_dirs_off + 4 * 8
            self._put_u32(cert_dir, 0)
            self._put_u32(cert_dir + 4, 0)
        self._put_u32(self.checksum_off, 0)

        section = {
            "name": name.decode("ascii"), "virtual_size": len(payload),
            "virtual_address": new_rva, "raw_size": raw_size,
            "raw_ptr": raw_ptr,
            "characteristics": IMAGE_SCN_CNT_CODE | IMAGE_SCN_MEM_EXECUTE | IMAGE_SCN_MEM_READ,
            "header_offset": new_header,
        }
        self.sections.append(section)
        self.num_sections += 1
        return section

    def extend_section(self, name: bytes, base_offset: int, payload: bytes) -> dict:
        name_str = name.decode("ascii")
        sec = self.section_by_name(name_str)
        if not sec:
            raise PatchError(f"Section {name_str} not found to extend")
        if sec != self.sections[-1]:
            raise PatchError(f"Cannot extend {name_str}: it is not the last PE section")

        if base_offset > sec["virtual_size"]:
            gap_len = base_offset - sec["virtual_size"]
            gap_start = sec["raw_ptr"] + sec["virtual_size"]
            if gap_start + gap_len <= len(self.data):
                self.data[gap_start:gap_start + gap_len] = b"\x90" * gap_len

        new_vsize = base_offset + len(payload)
        new_raw_size = align_up(new_vsize, self.file_alignment)
        required_len = sec["raw_ptr"] + new_raw_size

        if len(self.data) < required_len:
            self.data.extend(b"\0" * (required_len - len(self.data)))

        raw_start = sec["raw_ptr"] + base_offset
        self.data[raw_start:raw_start + len(payload)] = payload

        hdr_off = sec["header_offset"]
        self._put_u32(hdr_off + 8, new_vsize)
        self._put_u32(hdr_off + 16, new_raw_size)

        new_size_image = align_up(sec["virtual_address"] + new_vsize, self.section_alignment)
        self._put_u32(self.size_of_image_off, new_size_image)

        if new_raw_size > sec["raw_size"]:
            added_raw = new_raw_size - sec["raw_size"]
            old_code_size = self._u32(self.opt_off + 4)
            self._put_u32(self.opt_off + 4, min(0xFFFFFFFF, old_code_size + added_raw))

        if self.num_dirs > 4 and self.opt_size >= 112 + (5 * 8):
            cert_dir = self.data_dirs_off + 4 * 8
            self._put_u32(cert_dir, 0)
            self._put_u32(cert_dir + 4, 0)
        self._put_u32(self.checksum_off, 0)

        sec["virtual_size"] = new_vsize
        sec["raw_size"] = new_raw_size
        return sec


def _same_module_name(mod_l: str, tgt_l: str) -> bool:
    if not mod_l or not tgt_l:
        return False
    if mod_l == tgt_l:
        return True
    m_p, t_p = Path(mod_l), Path(tgt_l)
    return bool(m_p.suffix and m_p.suffix == t_p.suffix
                and (t_p.stem == f"{m_p.stem}_patched" or m_p.stem == f"{t_p.stem}_patched"))


def _is_external_row(module: str, status: str, reason: str, target_module: str | None) -> bool:
    mod_l = (module or "").strip().lower()
    st_l = (status or "").strip().lower()
    rs_l = (reason or "").strip().lower()
    tgt_l = (target_module or "").strip().lower()

    # If --exe is explicitly the external DLL (e.g. "foo.dll"), rows for "foo.dll" belong to this target
    if tgt_l and _same_module_name(mod_l, tgt_l):
        return False
    if st_l == "need_external_patch" or rs_l == "need_external_patch":
        return True
    if mod_l and mod_l != "main":
        if tgt_l and not _same_module_name(mod_l, tgt_l):
            return True
    return False


def load_hotspots(csv_path: Path, min_hits: int,
                  target_module: str | None = None,
                  strict_target_module: bool = False) -> tuple[list[Hotspot], list[Hotspot], list[dict], int]:
    found_main: list[Hotspot] = []
    found_ext: list[Hotspot] = []
    skipped: list[dict] = []
    below_min_hits_count = 0

    first_line = ""
    with csv_path.open("r", newline="", encoding="utf-8-sig") as f:
        first_line = f.readline()
    delimiter = "\t" if ("\t" in first_line and "," not in first_line) else ","

    with csv_path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f, delimiter=delimiter)
        if not reader.fieldnames:
            raise PatchError(f"CSV file {csv_path} is empty or missing a header")

        fieldnames = [c.strip() for c in reader.fieldnames if c]
        has_module_col = "Module" in fieldnames
        required = {"RVA", "HitCount", "Mnemonic", "Length", "Bytes"}
        if not required.issubset(set(fieldnames)):
            raise PatchError(
                f"CSV must contain columns {', '.join(sorted(required))}; got {fieldnames}"
            )

        tgt_l = (target_module or "").strip().lower()
        for row_num, raw_row in enumerate(reader, start=2):
            row = {k.strip(): (v.strip() if v else "") for k, v in raw_row.items() if k}
            mnemonic = (row.get("Mnemonic") or "").lower()
            if mnemonic not in BMI2_ALL:
                if (row.get("Status") or "").startswith("crash_") or (row.get("Reason") or "").startswith("crash_"):
                    print(f"NOTE: CSV line {row_num}: crash site RVA {row.get('RVA', '?')} "
                          f"({mnemonic or '?'}) is not an emulated instruction; nothing to patch there. "
                          f"Look at the crash_suspect_* rows instead.", file=sys.stderr)
                continue
            hits = parse_int(row.get("HitCount", "0"), f"HitCount on CSV line {row_num}")
            if hits < min_hits:
                below_min_hits_count += 1
                continue
            try:
                rva = parse_int(row.get("RVA"), f"RVA on CSV line {row_num}")
                length = parse_int(row.get("Length"), f"Length on CSV line {row_num}")
                raw_bytes = parse_hex_bytes(row.get("Bytes", ""))
                va = parse_int(row.get("VA"), f"VA on CSV line {row_num}") if row.get("VA") else 0
            except PatchError as exc:
                skipped.append({"line": row_num, "mnemonic": mnemonic, "reason": str(exc)})
                continue
            if len(raw_bytes) < length:
                skipped.append({"line": row_num, "rva": f"0x{rva:X}", "mnemonic": mnemonic,
                                "reason": f"CSV has {len(raw_bytes)} byte(s), instruction length says {length}"})
                continue

            module = row.get("Module") or "MAIN"
            status = row.get("Status") or ""
            reason = row.get("Reason") or ""
            mod_l = module.strip().lower()
            if strict_target_module and tgt_l and not _same_module_name(mod_l, tgt_l):
                continue
            if not strict_target_module and has_module_col and tgt_l.endswith(".dll") and mod_l == "main":
                continue

            hs = Hotspot(rva, va, hits, (row.get("Handled") or "").strip(),
                         mnemonic, length, raw_bytes[:length], module, status, reason)
            if _is_external_row(module, status, reason, target_module):
                found_ext.append(hs)
            else:
                found_main.append(hs)

    by_rva: dict[int, Hotspot] = {}
    for h in found_main:
        prior = by_rva.get(h.rva)
        if prior and (prior.raw_bytes != h.raw_bytes or prior.mnemonic != h.mnemonic or prior.length != h.length):
            raise PatchError(f"Conflicting profiler rows for RVA 0x{h.rva:X}")
        if prior:
            prior.hits = max(prior.hits, h.hits)
        else:
            by_rva[h.rva] = h

    ext_by_key: dict[tuple[str, int], Hotspot] = {}
    for h in found_ext:
        k = (h.module.lower(), h.rva)
        prior = ext_by_key.get(k)
        if prior:
            prior.hits = max(prior.hits, h.hits)
        else:
            ext_by_key[k] = h

    return (
        sorted(by_rva.values(), key=lambda x: x.rva),
        sorted(ext_by_key.values(), key=lambda x: (x.module.lower(), x.rva)),
        skipped,
        below_min_hits_count,
    )


def _rva_in_avx2fx(pe: PEImage, rva: int) -> bool:
    bmi2_sec = pe.section_by_name(SECTION_NAME.decode("ascii"))
    if not bmi2_sec:
        return False
    v_start = bmi2_sec["virtual_address"]
    v_end = v_start + max(bmi2_sec["virtual_size"], bmi2_sec["raw_size"])
    return v_start <= rva < v_end


def is_already_patched(pe: PEImage, h: Hotspot, file_off: int) -> tuple[bool, str, tuple[int, int] | None]:
    disk_bytes = bytes(pe.data[file_off:file_off + h.length])
    if disk_bytes == h.raw_bytes:
        return False, "original", None

    if disk_bytes[0] == 0xE9 and file_off + 5 <= len(pe.data):
        trailing = disk_bytes[5:h.length] if h.length >= 5 else b""
        if all(b == 0x90 for b in trailing):
            disp = struct.unpack_from("<i", pe.data, file_off + 1)[0]
            site_va = pe.image_base + h.rva
            target_va = (site_va + 5) + disp
            target_rva = target_va - pe.image_base
            if _rva_in_avx2fx(pe, target_rva):
                return True, f"detour to .avx2fx at 0x{target_rva:X}", None

    if disk_bytes[0] == 0xEB and h.length >= 2 and file_off + 2 <= len(pe.data):
        trailing = disk_bytes[2:h.length]
        if all(b == 0x90 for b in trailing):
            disp8 = struct.unpack_from("<b", pe.data, file_off + 1)[0]
            cave_rva = h.rva + 2 + disp8
            try:
                cave_off, _ = pe.rva_to_offset(cave_rva, 5)
            except PatchError:
                cave_off = -1
            if cave_off >= 0 and pe.data[cave_off] == 0xE9:
                disp32 = struct.unpack_from("<i", pe.data, cave_off + 1)[0]
                target_rva = cave_rva + 5 + disp32
                if _rva_in_avx2fx(pe, target_rva):
                    return True, f"short-jump cave 0x{cave_rva:X} -> .avx2fx at 0x{target_rva:X}", (cave_rva, cave_rva + 5)

    return False, "mismatch", None


def get_capstone_and_keystone():
    try:
        from capstone import Cs, CS_ARCH_X86, CS_MODE_64
        from capstone.x86_const import X86_OP_REG, X86_OP_IMM, X86_OP_MEM
    except Exception as exc:
        raise PatchError("Capstone is required. Install with: python -m pip install capstone") from exc
    try:
        from keystone import Ks, KS_ARCH_X86, KS_MODE_64, KS_OPT_SYNTAX, KS_OPT_SYNTAX_INTEL
    except Exception as exc:
        raise PatchError("Keystone is required. Install with: python -m pip install keystone-engine") from exc
    md = Cs(CS_ARCH_X86, CS_MODE_64)
    md.detail = True
    ks = Ks(KS_ARCH_X86, KS_MODE_64)
    ks.syntax = KS_OPT_SYNTAX_INTEL
    return md, ks, X86_OP_REG, X86_OP_IMM, X86_OP_MEM


def assemble(ks, source: str, address: int) -> bytes:
    try:
        encoding, _count = ks.asm(source, addr=address)
    except Exception as exc:
        raise PatchError(f"Keystone failed to assemble at 0x{address:X}: {source!r}: {exc}") from exc
    if not encoding:
        raise PatchError(f"Keystone produced no bytes for: {source!r}")
    return bytes(encoding)


def canonical_gpr(name: str) -> str:
    aliases = {
        "al": "rax", "ah": "rax", "ax": "rax", "eax": "rax", "rax": "rax",
        "cl": "rcx", "ch": "rcx", "cx": "rcx", "ecx": "rcx", "rcx": "rcx",
        "dl": "rdx", "dh": "rdx", "dx": "rdx", "edx": "rdx", "rdx": "rdx",
        "bl": "rbx", "bh": "rbx", "bx": "rbx", "ebx": "rbx", "rbx": "rbx",
        "spl": "rsp", "sp": "rsp", "esp": "rsp", "rsp": "rsp",
        "bpl": "rbp", "bp": "rbp", "ebp": "rbp", "rbp": "rbp",
        "sil": "rsi", "si": "rsi", "esi": "rsi", "rsi": "rsi",
        "dil": "rdi", "di": "rdi", "edi": "rdi", "rdi": "rdi",
    }
    if name in aliases:
        return aliases[name]
    m = re.fullmatch(r"(r(?:8|9|1[0-5]))([bwd]?)", name)
    if m:
        return m.group(1)
    return name


def is_register_operand(op, X86_OP_REG: int) -> bool:
    return op.type == X86_OP_REG


def reg_name(md, op) -> str:
    return md.reg_name(op.reg).lower()


def reg32_alias(name: str) -> str:
    aliases = {
        "rax": "eax", "rbx": "ebx", "rcx": "ecx", "rdx": "edx",
        "rsi": "esi", "rdi": "edi", "rbp": "ebp", "rsp": "esp",
    }
    if name in aliases:
        return aliases[name]
    m = re.fullmatch(r"r(8|9|1[0-5])", name)
    if m:
        return f"r{m.group(1)}d"
    raise PatchError(f"Cannot determine 32-bit alias for register {name}")


def reg16_alias(name: str) -> str:
    aliases = {
        "rax": "ax", "rbx": "bx", "rcx": "cx", "rdx": "dx",
        "rsi": "si", "rdi": "di", "rbp": "bp", "rsp": "sp",
    }
    if name in aliases:
        return aliases[name]
    m = re.fullmatch(r"r(8|9|1[0-5])", name)
    if m:
        return f"r{m.group(1)}w"
    raise PatchError(f"Cannot determine 16-bit alias for register {name}")


def memory_operand_text(md, op, width: int, X86_OP_MEM: int,
                        rsp_adjust: int = 0, extra_disp: int = 0,
                        rip_reg: str | None = None) -> tuple[str, set[str]]:
    """Format a memory operand for Keystone with '+' joining, RSP compensation, and optional RIP register base."""
    if op.type != X86_OP_MEM:
        raise PatchError("Expected a memory source operand")
    mem = op.mem
    if mem.segment:
        raise PatchError("Segment-overridden memory sources are not supported")

    base_name = md.reg_name(mem.base).lower() if mem.base else None
    if base_name == "rip":
        if mem.index:
            raise PatchError("RIP-relative operand with index register is unsupported")
        if rip_reg is None:
            raise PatchError("RIP-relative memory sources are not relocatable in out-of-line stubs")
        size_name = {8: "byte", 16: "word", 32: "dword", 64: "qword", 128: "xmmword", 256: "ymmword"}.get(width)
        if not size_name:
            raise PatchError(f"Unsupported memory operand width: {width}")
        expr = rip_reg
        if extra_disp > 0:
            expr = f"{expr} + 0x{extra_disp:X}"
        elif extra_disp < 0:
            expr = f"{expr} - 0x{abs(extra_disp):X}"
        return f"{size_name} ptr [{expr}]", {canonical_gpr(rip_reg)}

    base_canon = canonical_gpr(base_name) if base_name else None

    disp = mem.disp + extra_disp
    if base_canon == "rsp":
        disp += rsp_adjust + (8 if rip_reg is not None else 0)
    if not (-0x80000000 <= disp <= 0x7FFFFFFF):
        raise PatchError(f"Displacement overflow after adjustment: {disp}")

    used: set[str] = set()
    components: list[str] = []

    if base_name:
        components.append(base_name)
        used.add(base_canon)

    if mem.index:
        index_name = md.reg_name(mem.index).lower()
        index_canon = canonical_gpr(index_name)
        if index_canon == "rsp":
            raise PatchError("RSP cannot be an index register in x86-64")
        scale_str = f"*{mem.scale}" if mem.scale > 1 else ""
        components.append(f"{index_name}{scale_str}")
        used.add(index_canon)

    expr = " + ".join(components)

    if disp != 0:
        if disp > 0:
            disp_str = f"0x{disp:X}"
            expr = f"{expr} + {disp_str}" if expr else disp_str
        else:
            disp_str = f"0x{abs(disp):X}"
            expr = f"{expr} - {disp_str}" if expr else f"-{disp_str}"

    if not expr:
        raise PatchError("Empty memory address expression")

    size_name = {8: "byte", 16: "word", 32: "dword", 64: "qword", 128: "xmmword", 256: "ymmword"}.get(width)
    if not size_name:
        raise PatchError(f"Unsupported memory operand width: {width}")

    return f"{size_name} ptr [{expr}]", used


def build_stub(md, ks, ins, instruction_va: int, stub_va: int,
               X86_OP_REG: int, X86_OP_IMM: int, X86_OP_MEM: int,
               allow_short: bool = False) -> bytes:
    if _OVERRIDES["active"]:
        _ov = _override_stub(ks, instruction_va, stub_va)
        if _ov is not None:
            return _ov
    mnemonic = ins.mnemonic.lower()
    ops = ins.operands

    rip_op = next(
        (op for op in ops if op.type == X86_OP_MEM and op.mem.base and md.reg_name(op.mem.base).lower() == "rip"),
        None,
    )

    def assemble_inline_avx1(avx1_mnem: str, op_str: str) -> bytes:
        if rip_op is not None:
            if rip_op.mem.segment or rip_op.mem.index:
                raise PatchError("Cannot relocate segment/indexed RIP-relative instruction")
            mem_target = (instruction_va + ins.size + rip_op.mem.disp) & 0xFFFFFFFFFFFFFFFF
            est_len = ins.size
            for _ in range(3):
                new_disp = mem_target - (stub_va + est_len)
                if not -(1 << 31) <= new_disp < (1 << 31):
                    raise PatchError("Relocated RIP displacement out of rel32 range")
                disp_expr = f"[rip + 0x{new_disp:X}]" if new_disp >= 0 else f"[rip - 0x{abs(new_disp):X}]"
                patched_op_str = re.sub(
                    r"\[rip(?:\s*[+-]\s*0x[0-9a-fA-F]+|\s*[+-]\s*\d+)?\]",
                    disp_expr, op_str, count=1,
                )
                encoded = assemble(ks, f"{avx1_mnem} {patched_op_str}", stub_va)
                if len(encoded) == est_len:
                    if instruction_va == stub_va and ins.size < 5 and len(encoded) > ins.size:
                        raise PatchError(
                            f"{mnemonic.upper()} translation ({len(encoded)}B) incompatible with site size ({ins.size}B)"
                        )
                    return encoded
                est_len = len(encoded)
            raise PatchError(f"{mnemonic.upper()} RIP relocation did not converge")
        body = assemble(ks, f"{avx1_mnem} {op_str}", instruction_va)
        if instruction_va == stub_va and ins.size < 5 and len(body) > ins.size:
            raise PatchError(f"{mnemonic.upper()} translation ({len(body)}B) incompatible with site size ({ins.size}B)")
        return body

    # 1. Bit-exact inline replacements (exact same size as original AVX2 instruction)
    if mnemonic in {"vpxor", "vpor", "vpand", "vpandn", "vextracti128", "vinserti128",
                    "vbroadcasti128", "vperm2i128", "vpblendd"}:
        avx1_map = {
            "vpxor": "vxorps",
            "vpor": "vorps",
            "vpand": "vandps",
            "vpandn": "vandnps",
            "vextracti128": "vextractf128",
            "vinserti128": "vinsertf128",
            "vbroadcasti128": "vbroadcastf128",
            "vperm2i128": "vperm2f128",
            "vpblendd": "vblendps",
        }
        return assemble_inline_avx1(avx1_map[mnemonic], ins.op_str)

    # 1b. FP-domain twins that are bit-exact on 256-bit registers
    if mnemonic in {"vpshufd", "vpunpckhqdq", "vpunpcklqdq", "vpunpckhdq", "vpunpckldq"} and any(
            op.type == X86_OP_REG and md.reg_name(op.reg).lower().startswith("ymm") for op in ops):
        twin = {"vpshufd": "vpermilps", "vpunpckhqdq": "vunpckhpd", "vpunpcklqdq": "vunpcklpd",
                "vpunpckhdq": "vunpckhps", "vpunpckldq": "vunpcklps"}[mnemonic]
        return assemble_inline_avx1(twin, ins.op_str)

    if (mnemonic == "vpblendw" and len(ops) == 4 and is_register_operand(ops[0], X86_OP_REG)
            and ops[3].type == X86_OP_IMM and reg_name(md, ops[0]).startswith("ymm")):
        _bw = int(ops[3].imm) & 0xFF
        if all(((_bw >> (2 * k)) & 1) == ((_bw >> (2 * k + 1)) & 1) for k in range(4)):
            _m4 = sum(((_bw >> (2 * k)) & 1) << k for k in range(4))
            return assemble_inline_avx1("vblendps", ins.op_str.rsplit(",", 1)[0] + f", 0x{_m4 | (_m4 << 4):X}")

    if mnemonic == "vpbroadcastq" and len(ops) == 2 and ops[1].type == X86_OP_MEM:
        if not is_register_operand(ops[0], X86_OP_REG):
            raise PatchError("VPBROADCASTQ requires XMM/YMM destination")
        dst = reg_name(md, ops[0])
        if dst.startswith("ymm"):
            # vpbroadcastq ymm, [mem] has identical semantics and encoding size to native AVX1 vbroadcastsd ymm, [mem]
            return assemble_inline_avx1("vbroadcastsd", ins.op_str)
        if dst.startswith("xmm"):
            # vpbroadcastq xmm, [mem] has identical semantics to native AVX1 vmovddup xmm, [mem]
            return assemble_inline_avx1("vmovddup", ins.op_str)
        raise PatchError("VPBROADCASTQ requires XMM/YMM destination")

    if mnemonic == "vbroadcastss":
        if len(ops) != 2 or not is_register_operand(ops[0], X86_OP_REG):
            raise PatchError("VBROADCASTSS requires XMM/YMM destination")
        if ops[1].type != X86_OP_REG:
            raise PatchError("VBROADCASTSS with memory source is already native AVX1")
        dst = reg_name(md, ops[0])
        src = reg_name(md, ops[1])
        if not src.startswith("xmm"):
            raise PatchError("VBROADCASTSS register source must be XMM")
        if dst.startswith("xmm"):
            return assemble(ks, f"vshufps {dst}, {src}, {src}, 0", stub_va)
        if not dst.startswith("ymm"):
            raise PatchError("VBROADCASTSS requires XMM/YMM destination")
        dst_xmm = "xmm" + dst[3:]
        return assemble(ks, "\n".join([
            f"vshufps {dst_xmm}, {src}, {src}, 0",
            f"vinsertf128 {dst}, {dst}, {dst_xmm}, 1",
        ]), stub_va)

    if mnemonic == "vbroadcastsd":
        if len(ops) != 2 or not is_register_operand(ops[0], X86_OP_REG):
            raise PatchError("VBROADCASTSD requires YMM destination")
        if ops[1].type != X86_OP_REG:
            raise PatchError("VBROADCASTSD with memory source is already native AVX1")
        dst = reg_name(md, ops[0])
        src = reg_name(md, ops[1])
        if not dst.startswith("ymm"):
            raise PatchError("VBROADCASTSD requires YMM destination")
        if not src.startswith("xmm"):
            raise PatchError("VBROADCASTSD register source must be XMM")
        dst_xmm = "xmm" + dst[3:]
        return assemble(ks, "\n".join([
            f"vmovddup {dst_xmm}, {src}",
            f"vinsertf128 {dst}, {dst}, {dst_xmm}, 1",
        ]), stub_va)

    # VPMASKMOVQ / VPMASKMOVD map 1:1 to native AVX1 VMASKMOVPD / VMASKMOVPS inline
    if mnemonic in {"vpmaskmovq", "vpmaskmovd"}:
        avx1_op = "vmaskmovpd" if mnemonic == "vpmaskmovq" else "vmaskmovps"
        is_ymm = any(op.type == X86_OP_REG and reg_name(md, op).startswith("ymm") for op in ops)
        ptr_size = "ymmword ptr" if is_ymm else "xmmword ptr"
        op_str = re.sub(r"\b(?:qword|dword|xmmword|ymmword)\s+ptr\b", ptr_size, ins.op_str)
        return assemble_inline_avx1(avx1_op, op_str)

    rip_reg: str | None = None
    rip_prefix: list[str] = []
    rip_suffix: list[str] = []
    if rip_op is not None:
        if rip_op.mem.segment:
            raise PatchError("Segment-overridden RIP-relative memory sources are not supported")
        if rip_op.mem.index:
            raise PatchError("RIP-relative operand with index register is unsupported")
        rip_target = (instruction_va + ins.size + rip_op.mem.disp) & 0xFFFFFFFFFFFFFFFF
        rip_forbidden = {"rsp"}
        for op in ops:
            if op.type == X86_OP_REG:
                rname = reg_name(md, op)
                if not rname.startswith(("xmm", "ymm", "zmm")):
                    rip_forbidden.add(canonical_gpr(rname))
        if mnemonic == "mulx":
            rip_forbidden |= {"rax", "rdx"}
        elif mnemonic in {"shlx", "shrx", "sarx", "bzhi"}:
            rip_forbidden.add("rcx")
        elif mnemonic in {"vpermq", "vpermpd"}:
            rip_forbidden.add("rax")
        rip_candidates = ["r11", "r10", "r9", "r8", "rdi", "rsi", "rbp",
                          "rbx", "rdx", "rax", "r12", "r13", "r14", "r15"]
        rip_reg = next((r for r in rip_candidates if r not in rip_forbidden), None)
        if rip_reg is None:
            raise PatchError(f"{mnemonic.upper()} has no free GPR to materialize RIP-relative address")
        push_len = len(assemble(ks, f"push {rip_reg}", stub_va))
        lea_disp = rip_target - (stub_va + push_len + 7)
        if -(1 << 31) <= lea_disp < (1 << 31):
            lea_expr = f"[rip + 0x{lea_disp:X}]" if lea_disp >= 0 else f"[rip - 0x{abs(lea_disp):X}]"
            lea_stmt = f"lea {rip_reg}, {lea_expr}"
            if len(assemble(ks, lea_stmt, stub_va + push_len)) == 7:
                rip_prefix = [f"push {rip_reg}", lea_stmt]
            else:
                rip_prefix = [f"push {rip_reg}", f"mov {rip_reg}, 0x{rip_target:X}"]
        else:
            rip_prefix = [f"push {rip_reg}", f"mov {rip_reg}, 0x{rip_target:X}"]
        rip_suffix = [f"pop {rip_reg}"]

    def emit(lines: list[str]) -> bytes:
        return assemble(ks, "\n".join(rip_prefix + lines + rip_suffix), stub_va)

    # ---- liveness-driven helpers: dead registers are free scratch, everything else is spilled ----
    _info = _LIVENESS["info"].get(instruction_va) if _LIVENESS["on"] else None
    flags_dead = bool(_info and _info[0])
    free_gprs = _info[1] if _info else frozenset()
    free_vecs = list(_info[2]) if _info else []
    rip_canon = canonical_gpr(rip_reg) if rip_reg else None
    _gpr_order = ["r11", "r10", "r9", "r8", "rdi", "rsi", "rbp", "rbx", "rdx", "rax", "r12", "r13", "r14", "r15"]

    def pick_vec(n: int, forbidden: set[int]):
        """n scratch YMM registers: dead ones cost nothing, the rest are spilled to the stack (32 B each)."""
        free = [i for i in free_vecs if i not in forbidden][:n]
        spill = [i for i in range(15, -1, -1) if i not in forbidden and i not in free][:n - len(free)]
        regs = free + spill
        if len(regs) < n:
            raise PatchError(f"{mnemonic.upper()} has insufficient vector scratch registers")
        sp = 0x20 * len(spill)

        def slot(k: int) -> str:
            return f"[rsp + 0x{0x20 * k:X}]" if k else "[rsp]"
        pro = ([f"lea rsp, [rsp - 0x{sp:X}]"] + [f"vmovups {slot(k)}, ymm{r}" for k, r in enumerate(spill)]) if spill else []
        epi = ([f"vmovups ymm{r}, {slot(k)}" for k, r in enumerate(spill)] + [f"lea rsp, [rsp + 0x{sp:X}]"]) if spill else []
        return regs, pro, epi, sp

    def pick_gpr(forbidden: set[str], n: int = 1):
        """n scratch GPRs: dead ones are free, the rest are pushed/popped."""
        forb = set(forbidden) | {"rsp"} | ({rip_canon} if rip_canon else set())
        free = [r for r in _gpr_order if r in free_gprs and r not in forb][:n]
        rest = [r for r in _gpr_order if r not in forb and r not in free][:n - len(free)]
        regs = free + rest
        if len(regs) < n:
            raise PatchError(f"{mnemonic.upper()} has no non-aliasing scratch register")
        return regs, [f"push {r}" for r in rest], [f"pop {r}" for r in reversed(rest)], 8 * len(rest)

    def flag_guard(avoid: set[str]):
        """(prologue, epilogue, stack bytes, regs used) that preserve EFLAGS around code that clobbers them."""
        if flags_dead:
            return [], [], 0, set()
        if _USE_LAHF["on"] and "rax" not in avoid and rip_canon != "rax":
            if "rax" in free_gprs:
                return ["seto al", "lahf"], ["add al, 0x7F", "sahf"], 0, {"rax"}
            return ["push rax", "seto al", "lahf"], ["add al, 0x7F", "sahf", "pop rax"], 8, {"rax"}
        return ["pushfq"], ["popfq"], 8, set()

    def mem_regs_of(op, width: int) -> set[str]:
        return memory_operand_text(md, op, width, X86_OP_MEM, rsp_adjust=0, rip_reg=rip_reg)[1]

    # VPBROADCASTB/W: no GPR, no stack
    if (mnemonic in {"vpbroadcastb", "vpbroadcastw"} and len(ops) == 2 and is_register_operand(ops[0], X86_OP_REG)
            and reg_name(md, ops[0]).startswith(("xmm", "ymm")) and ops[1].type in (X86_OP_REG, X86_OP_MEM)):
        wide = mnemonic == "vpbroadcastw"
        dst = reg_name(md, ops[0])
        dx = "xmm" + dst[3:]
        src = reg_name(md, ops[1]) if ops[1].type == X86_OP_REG else None
        if src is None or src.startswith("xmm"):
            tail = [f"vinsertf128 {dst}, {dst}, {dx}, 1"] if dst.startswith("ymm") else []
            spread = [f"vpshuflw {dx}, {dx}, 0", f"vpshufd {dx}, {dx}, 0"]
            if src:
                if wide:
                    lines = [f"vpshuflw {dx}, {src}, 0", f"vpshufd {dx}, {dx}, 0"]
                elif dx != src:
                    lines = [f"vpxor {dx}, {dx}, {dx}", f"vpshufb {dx}, {src}, {dx}"]
                else:
                    lines = [f"vpunpcklbw {dx}, {src}, {src}"] + spread
            else:
                mem = memory_operand_text(md, ops[1], 16 if wide else 8, X86_OP_MEM, rsp_adjust=0, rip_reg=rip_reg)[0]
                lines = [f"vpxor {dx}, {dx}, {dx}", f"{'vpinsrw' if wide else 'vpinsrb'} {dx}, {dx}, {mem}, 0"]
                lines += spread if wide else [f"vpunpcklbw {dx}, {dx}, {dx}"] + spread
            return emit(lines + tail)

    # VPMOVSX/ZX to YMM: direct memory forms for the high half
    _pm = re.fullmatch(r"vpmov[sz]x(bw|wd|dq|bd|wq|bq)", mnemonic)
    if (_pm and len(ops) == 2 and is_register_operand(ops[0], X86_OP_REG) and reg_name(md, ops[0]).startswith("ymm")
            and ops[1].type in (X86_OP_REG, X86_OP_MEM)):
        half_bits, half_bytes = {"bw": (64, 8), "wd": (64, 8), "dq": (64, 8),
                                 "bd": (32, 4), "wq": (32, 4), "bq": (16, 2)}[_pm.group(1)]
        dst = reg_name(md, ops[0])
        dx = "xmm" + dst[3:]
        src = reg_name(md, ops[1]) if ops[1].type == X86_OP_REG else None
        if src is None or src.startswith("xmm"):
            regs, pro, epi, sp = pick_vec(1, {int(dst[3:])} | ({int(src[3:])} if src else set()))
            T = f"xmm{regs[0]}"
            if src:
                lines = [f"vpsrldq {T}, {src}, {half_bytes}", f"{mnemonic} {T}, {T}", f"{mnemonic} {dx}, {src}"]
            else:
                lo = memory_operand_text(md, ops[1], half_bits, X86_OP_MEM, rsp_adjust=sp, rip_reg=rip_reg)[0]
                hi = memory_operand_text(md, ops[1], half_bits, X86_OP_MEM, rsp_adjust=sp,
                                         extra_disp=half_bytes, rip_reg=rip_reg)[0]
                lines = [f"{mnemonic} {T}, {hi}", f"{mnemonic} {dx}, {lo}"]
            lines.append(f"vinsertf128 {dst}, {dst}, {T}, 1")
            return emit(pro + lines + epi)

    # VPERMQ / VPERMPD: 1-3 AVX1 shuffles instead of 4 scalar loads/stores
    if (mnemonic in {"vpermq", "vpermpd"} and len(ops) == 3 and is_register_operand(ops[0], X86_OP_REG)
            and ops[1].type in (X86_OP_REG, X86_OP_MEM) and ops[2].type == X86_OP_IMM
            and reg_name(md, ops[0]).startswith("ymm")
            and (ops[1].type == X86_OP_MEM or reg_name(md, ops[1]).startswith("ymm"))):
        dst = reg_name(md, ops[0])
        src = reg_name(md, ops[1]) if ops[1].type == X86_OP_REG else None
        ix = [((int(ops[2].imm) & 0xFF) >> (2 * k)) & 3 for k in range(4)]
        sw = [int((ix[k] >> 1) != (k >> 1)) for k in range(4)]  # destination qword k needs the other source lane
        par = sum((ix[k] & 1) << k for k in range(4))

        def mem256(adj: int) -> str:
            return memory_operand_text(md, ops[1], 256, X86_OP_MEM, rsp_adjust=adj, rip_reg=rip_reg)[0]

        if ix[0] % 2 == 0 and ix[1] == ix[0] + 1 and ix[2] % 2 == 0 and ix[3] == ix[2] + 1:  # whole-lane moves
            a, b = ix[0] >> 1, ix[2] >> 1
            if src:
                return emit([f"vperm2f128 {dst}, {src}, {src}, 0x{a | (b << 4):X}"])
            return emit([f"vperm2f128 {dst}, {dst}, {mem256(0)}, 0x{(2 + a) | ((2 + b) << 4):X}"])
        if not any(sw):  # in-lane only
            return emit([f"vpermilpd {dst}, {src or mem256(0)}, 0x{par:X}"])
        if all(sw):  # swap lanes, then in-lane
            first = f"vperm2f128 {dst}, {src}, {src}, 1" if src else f"vperm2f128 {dst}, {dst}, {mem256(0)}, 0x23"
            return emit([first, f"vpermilpd {dst}, {dst}, 0x{par:X}"])
        uniform = sw[0] == sw[2] and sw[1] == sw[3]  # VSHUFPD: even qwords from SRC1, odd qwords from SRC2
        if uniform and src and src != dst:
            return emit([f"vperm2f128 {dst}, {src}, {src}, 1",
                         f"vshufpd {dst}, {dst if sw[0] else src}, {dst if sw[1] else src}, 0x{par:X}"])
        if uniform and not src and not sw[1]:
            return emit([f"vperm2f128 {dst}, {dst}, {mem256(0)}, 0x23",
                         f"vshufpd {dst}, {dst}, {mem256(0)}, 0x{par:X}"])
        regs, pro, epi, sp = pick_vec(1, {int(dst[3:])} | ({int(src[3:])} if src else set()))
        T = f"ymm{regs[0]}"
        lines = []
        if src:
            cur = src
        else:
            lines.append(f"vmovups {dst}, {mem256(sp)}")
            cur = dst
        lines.append(f"vperm2f128 {T}, {cur}, {cur}, 1")
        if uniform:
            lines.append(f"vshufpd {dst}, {T if sw[0] else cur}, {T if sw[1] else cur}, 0x{par:X}")
        else:
            lines += [f"vpermilpd {T}, {T}, 0x{par:X}", f"vpermilpd {dst}, {cur}, 0x{par:X}",
                      f"vblendpd {dst}, {dst}, {T}, 0x{sum(sw[k] << k for k in range(4)):X}"]
        return emit(pro + lines + epi)

    # VPERMD / VPERMPS: lane-duplicate + variable in-lane VPERMILPS + blend on index bit 2 (9 instructions)
    if (mnemonic in {"vpermps", "vpermd"} and len(ops) == 3 and is_register_operand(ops[0], X86_OP_REG)
            and is_register_operand(ops[1], X86_OP_REG) and ops[2].type in (X86_OP_REG, X86_OP_MEM)):
        dst, idx = reg_name(md, ops[0]), reg_name(md, ops[1])
        src = reg_name(md, ops[2]) if ops[2].type == X86_OP_REG else None
        if dst.startswith("ymm") and idx.startswith("ymm") and (src is None or src.startswith("ymm")):
            didx = int(dst[3:])
            forb = {int(idx[3:])} | ({int(src[3:])} if src else set())
            use_dst = didx not in forb  # dst is a pure output: it can serve as one of the temporaries
            regs, pro, epi, sp = pick_vec(2 if use_dst else 3, forb | {didx})
            A, B, M = (f"ymm{i}" for i in ([didx] if use_dst else []) + regs)
            Ax, Mx = "xmm" + A[3:], "xmm" + M[3:]
            lines = [f"vextractf128 {Ax}, {idx}, 1", f"vpslld {Ax}, {Ax}, 0x1D",
                     f"vpslld {Mx}, {'xmm' + idx[3:]}, 0x1D", f"vinsertf128 {M}, {M}, {Ax}, 1"]
            if src:
                lines += [f"vperm2f128 {A}, {src}, {src}, 0x00", f"vperm2f128 {B}, {src}, {src}, 0x11"]
            else:
                mem = memory_operand_text(md, ops[2], 256, X86_OP_MEM, rsp_adjust=sp, rip_reg=rip_reg)[0]
                lines += [f"vperm2f128 {A}, {A}, {mem}, 0x22", f"vperm2f128 {B}, {B}, {mem}, 0x33"]
            lines += [f"vpermilps {A}, {A}, {idx}", f"vpermilps {B}, {B}, {idx}", f"vblendvps {dst}, {A}, {B}, {M}"]
            return emit(pro + lines + epi)

    # VPSLLVQ / VPSRLVQ: one saturating VPSLLQ/VPSRLQ per qword count (counts >= 64 give 0, as required)
    if (mnemonic in {"vpsllvq", "vpsrlvq"} and len(ops) == 3 and is_register_operand(ops[0], X86_OP_REG)
            and is_register_operand(ops[1], X86_OP_REG) and ops[2].type in (X86_OP_REG, X86_OP_MEM)):
        dst, x = reg_name(md, ops[0]), reg_name(md, ops[1])
        c = reg_name(md, ops[2]) if ops[2].type == X86_OP_REG else None
        is_y = dst.startswith("ymm")
        cls = "ymm" if is_y else "xmm"
        if x.startswith(cls) and (c is None or c.startswith(cls)):
            sh = "vpsllq" if mnemonic == "vpsllvq" else "vpsrlq"
            dx, xx = "xmm" + dst[3:], "xmm" + x[3:]
            cx = ("xmm" + c[3:]) if c else None
            forb = {int(dst[3:]), int(x[3:])} | ({int(c[3:])} if c else set())
            regs, pro, epi, sp = pick_vec(3 if is_y else 1, forb)

            def cm(width: int, disp: int) -> str:
                return memory_operand_text(md, ops[2], width, X86_OP_MEM, rsp_adjust=sp, extra_disp=disp, rip_reg=rip_reg)[0]
            if not is_y:
                T = f"xmm{regs[0]}"
                if c:
                    lines = [f"vpunpckhqdq {T}, {c}, {c}", f"{sh} {T}, {x}, {T}", f"{sh} {dst}, {x}, {c}",
                             f"vblendpd {dst}, {dst}, {T}, 2"]
                else:
                    lines = [f"vmovq {T}, {cm(64, 8)}", f"{sh} {T}, {x}, {T}", f"{sh} {dst}, {x}, {cm(128, 0)}",
                             f"vblendpd {dst}, {dst}, {T}, 2"]
            else:
                X2, C2, U = (f"xmm{i}" for i in regs)
                if c:
                    lines = [f"vextractf128 {X2}, {x}, 1", f"vextractf128 {C2}, {c}, 1",
                             f"{sh} {U}, {X2}, {C2}", f"vpunpckhqdq {C2}, {C2}, {C2}", f"{sh} {X2}, {X2}, {C2}",
                             f"vblendpd {X2}, {U}, {X2}, 2",
                             f"vpunpckhqdq {C2}, {cx}, {cx}", f"{sh} {U}, {xx}, {C2}", f"{sh} {dx}, {xx}, {cx}",
                             f"vblendpd {dx}, {dx}, {U}, 2", f"vinsertf128 {dst}, {dst}, {X2}, 1"]
                else:
                    lines = [f"vextractf128 {X2}, {x}, 1", f"{sh} {U}, {X2}, {cm(128, 16)}",
                             f"vmovq {C2}, {cm(64, 24)}", f"{sh} {X2}, {X2}, {C2}", f"vblendpd {X2}, {U}, {X2}, 2",
                             f"vmovq {C2}, {cm(64, 8)}", f"{sh} {U}, {xx}, {C2}", f"{sh} {dx}, {xx}, {cm(128, 0)}",
                             f"vblendpd {dx}, {dx}, {U}, 2", f"vinsertf128 {dst}, {dst}, {X2}, 1"]
            return emit(pro + lines + epi)

    # 2. 256-bit lane-split vector detours (and 128/256-bit broadcasts)
    if mnemonic == "vpbroadcastb":
        if len(ops) != 2 or not is_register_operand(ops[0], X86_OP_REG) or ops[1].type not in (X86_OP_REG, X86_OP_MEM):
            raise PatchError("VPBROADCASTB requires XMM/YMM destination and XMM/memory source")
        dst = reg_name(md, ops[0])
        if not dst.startswith(("xmm", "ymm")):
            raise PatchError("VPBROADCASTB requires XMM/YMM destination")
        dst_xmm = dst if dst.startswith("xmm") else ("xmm" + dst[3:])
        if ops[1].type == X86_OP_REG:
            src = reg_name(md, ops[1])
            if not src.startswith("xmm"):
                raise PatchError("VPBROADCASTB register source must be XMM")
            sc = next(r for r in [f"xmm{i}" for i in range(15, -1, -1)] if r not in {dst_xmm, src})
            sc_ymm = "ymm" + sc[3:]
            lines = [
                "lea rsp, [rsp - 0x20]",
                f"vmovups [rsp], {sc_ymm}",
                f"vpxor {sc}, {sc}, {sc}",
                f"vpshufb {dst_xmm}, {src}, {sc}",
            ]
            if dst.startswith("ymm"):
                lines.append(f"vinsertf128 {dst}, {dst}, {dst_xmm}, 1")
            lines.extend([
                f"vmovups {sc_ymm}, [rsp]",
                "lea rsp, [rsp + 0x20]",
            ])
            return emit(lines)

        mem_op, mem_regs = memory_operand_text(md, ops[1], 8, X86_OP_MEM, rsp_adjust=40, rip_reg=rip_reg)
        scratch_candidates = ["r11", "r10", "r9", "r8", "rdi", "rsi", "rbp",
                              "rbx", "rdx", "rax", "r12", "r13", "r14", "r15"]
        forbidden_gpr = {"rsp"} | mem_regs | ({canonical_gpr(rip_reg)} if rip_reg else set())
        scratch = next((r for r in scratch_candidates if r not in forbidden_gpr), None)
        if scratch is None:
            raise PatchError("VPBROADCASTB has no non-aliasing scratch GPR")
        scratch32 = reg32_alias(scratch)
        sc = "xmm14" if dst_xmm == "xmm15" else "xmm15"
        sc_ymm = "ymm" + sc[3:]
        lines = [
            f"push {scratch}",
            "lea rsp, [rsp - 0x20]",
            f"vmovups [rsp], {sc_ymm}",
            f"movzx {scratch32}, {mem_op}",
            f"vmovd {dst_xmm}, {scratch32}",
            f"vpxor {sc}, {sc}, {sc}",
            f"vpshufb {dst_xmm}, {dst_xmm}, {sc}",
        ]
        if dst.startswith("ymm"):
            lines.append(f"vinsertf128 {dst}, {dst}, {dst_xmm}, 1")
        lines.extend([
            f"vmovups {sc_ymm}, [rsp]",
            "lea rsp, [rsp + 0x20]",
            f"pop {scratch}",
        ])
        return emit(lines)

    if mnemonic == "vpbroadcastw":
        if len(ops) != 2 or not is_register_operand(ops[0], X86_OP_REG) or ops[1].type not in (X86_OP_REG, X86_OP_MEM):
            raise PatchError("VPBROADCASTW requires XMM/YMM destination and XMM/memory source")
        dst = reg_name(md, ops[0])
        if not dst.startswith(("xmm", "ymm")):
            raise PatchError("VPBROADCASTW requires XMM/YMM destination")
        dst_xmm = dst if dst.startswith("xmm") else ("xmm" + dst[3:])
        if ops[1].type == X86_OP_REG:
            src = reg_name(md, ops[1])
            if not src.startswith("xmm"):
                raise PatchError("VPBROADCASTW register source must be XMM")
            lines = [
                f"vpshuflw {dst_xmm}, {src}, 0",
                f"vpshufd {dst_xmm}, {dst_xmm}, 0",
            ]
            if dst.startswith("ymm"):
                lines.append(f"vinsertf128 {dst}, {dst}, {dst_xmm}, 1")
            return emit(lines)

        mem_op, mem_regs = memory_operand_text(md, ops[1], 16, X86_OP_MEM, rsp_adjust=8, rip_reg=rip_reg)
        scratch_candidates = ["r11", "r10", "r9", "r8", "rdi", "rsi", "rbp",
                              "rbx", "rdx", "rax", "r12", "r13", "r14", "r15"]
        forbidden_gpr = {"rsp"} | mem_regs | ({canonical_gpr(rip_reg)} if rip_reg else set())
        scratch = next((r for r in scratch_candidates if r not in forbidden_gpr), None)
        if scratch is None:
            raise PatchError("VPBROADCASTW has no non-aliasing scratch GPR")
        scratch32 = reg32_alias(scratch)
        lines = [
            f"push {scratch}",
            f"movzx {scratch32}, {mem_op}",
            f"vmovd {dst_xmm}, {scratch32}",
            f"pop {scratch}",
            f"vpshuflw {dst_xmm}, {dst_xmm}, 0",
            f"vpshufd {dst_xmm}, {dst_xmm}, 0",
        ]
        if dst.startswith("ymm"):
            lines.append(f"vinsertf128 {dst}, {dst}, {dst_xmm}, 1")
        return emit(lines)

    if mnemonic == "vpbroadcastd":
        if len(ops) != 2 or not is_register_operand(ops[0], X86_OP_REG) or ops[1].type not in (X86_OP_REG, X86_OP_MEM):
            raise PatchError("VPBROADCASTD requires XMM/YMM destination and XMM/memory source")
        if ops[1].type == X86_OP_MEM:
            return assemble_inline_avx1("vbroadcastss", ins.op_str)
        dst = reg_name(md, ops[0])
        src = reg_name(md, ops[1])
        if not src.startswith("xmm"):
            raise PatchError("VPBROADCASTD register source must be XMM")
        if dst.startswith("xmm"):
            return assemble(ks, f"vpshufd {dst}, {src}, 0", stub_va)
        if not dst.startswith("ymm"):
            raise PatchError("VPBROADCASTD requires XMM/YMM destination")
        dst_xmm = "xmm" + dst[3:]
        return assemble(ks, "\n".join([
            f"vpshufd {dst_xmm}, {src}, 0",
            f"vinsertf128 {dst}, {dst}, {dst_xmm}, 1",
        ]), stub_va)

    if mnemonic == "vpbroadcastq":
        if len(ops) != 2 or not is_register_operand(ops[0], X86_OP_REG):
            raise PatchError("VPBROADCASTQ requires XMM/YMM destination")
        dst = reg_name(md, ops[0])
        src = reg_name(md, ops[1]) if ops[1].type == X86_OP_REG else None
        if not dst.startswith(("xmm", "ymm")):
            raise PatchError("VPBROADCASTQ requires XMM/YMM destination")
        src_op = src if src else memory_operand_text(md, ops[1], 64, X86_OP_MEM, rip_reg=rip_reg)[0]
        if dst.startswith("xmm"):
            return emit([f"vmovddup {dst}, {src_op}"])
        dst_xmm = "xmm" + dst[3:]
        lines = [
            f"vmovddup {dst_xmm}, {src_op}",
            f"vinsertf128 {dst}, {dst}, {dst_xmm}, 1",
        ]
        return emit(lines)

    in_lane_3op = {
        "vpshufb", "vpcmpgtq", "vpcmpeqq",
        "vpcmpgtb", "vpcmpgtw", "vpcmpgtd",
        "vpcmpeqb", "vpcmpeqw", "vpcmpeqd",
        "vpaddb", "vpaddw", "vpaddd", "vpaddq",
        "vpsubb", "vpsubw", "vpsubd", "vpsubq",
        "vpaddsb", "vpaddsw", "vpaddusb", "vpaddusw",
        "vpsubsb", "vpsubsw", "vpsubusb", "vpsubusw",
        "vpminsb", "vpminsw", "vpminsd", "vpminub", "vpminuw", "vpminud",
        "vpmaxsb", "vpmaxsw", "vpmaxsd", "vpmaxub", "vpmaxuw", "vpmaxud",
        "vpmulld", "vpmullw", "vpmulhw", "vpmulhuw", "vpmuludq", "vpmuldq", "vpmulhrsw",
        "vpmaddwd", "vpmaddubsw", "vpavgb", "vpavgw",
        "vpsignb", "vpsignw", "vpsignd",
        "vphaddw", "vphaddd", "vphaddsw", "vphsubw", "vphsubd", "vphsubsw",
        "vpsadbw",
        "vpunpckhbw", "vpunpcklbw", "vpunpckhwd", "vpunpcklwd",
        "vpunpckhdq", "vpunpckldq", "vpunpckhqdq", "vpunpcklqdq",
        "vpackuswb", "vpackusdw", "vpacksswb", "vpackssdw",
    }
    # Fast path: YMM self-equality comparison.
    # Every element compares equal to itself, producing all bits set.
    # Avoids the generic lane-split implementation, temporary stack
    # allocation, and scratch-register preservation.
    if mnemonic == "vpcmpeqd" and len(ops) == 3:
        if all(is_register_operand(op, X86_OP_REG) for op in ops):
            dst, src1, src2 = (reg_name(md, op) for op in ops)

            if dst.startswith("ymm") and dst == src1 == src2:
                dst_xmm = "xmm" + dst[3:]
                return assemble(
                    ks,
                    "\n".join([
                        f"vpcmpeqd {dst_xmm}, {dst_xmm}, {dst_xmm}",
                        f"vinsertf128 {dst}, {dst}, {dst_xmm}, 1",
                    ]),
                    stub_va,
                )

    # Lane-split 3-operand ops (+ VPBLENDW/VPALIGNR with a non-pairable mask): 0-2 scratch registers
    _has_imm = mnemonic in {"vpblendw", "vpalignr"}
    if ((mnemonic in in_lane_3op or _has_imm) and len(ops) == (4 if _has_imm else 3)
            and is_register_operand(ops[0], X86_OP_REG) and is_register_operand(ops[1], X86_OP_REG)
            and ops[2].type in (X86_OP_REG, X86_OP_MEM) and (not _has_imm or ops[3].type == X86_OP_IMM)):
        dst, s1 = reg_name(md, ops[0]), reg_name(md, ops[1])
        s2 = reg_name(md, ops[2]) if ops[2].type == X86_OP_REG else None
        if dst.startswith("ymm") and s1.startswith("ymm") and (s2 is None or s2.startswith("ymm")):
            tail = f", 0x{int(ops[3].imm) & 0xFF:X}" if _has_imm else ""
            di, si = int(dst[3:]), int(s1[3:])
            dx, sx = "xmm" + dst[3:], "xmm" + s1[3:]
            if s2:
                s2i, s2x = int(s2[3:]), "xmm" + s2[3:]
                pure = di not in (si, s2i)  # dst is a pure output: its low half can hold src1's upper lane
                regs, pro, epi, sp = pick_vec(1 if pure else 2, {di, si, s2i})
                T1 = f"xmm{regs[0]}"
                if pure:
                    lines = [f"vextractf128 {dx}, {s1}, 1", f"vextractf128 {T1}, {s2}, 1",
                             f"{mnemonic} {T1}, {dx}, {T1}{tail}", f"{mnemonic} {dx}, {sx}, {s2x}{tail}",
                             f"vinsertf128 {dst}, {dst}, {T1}, 1"]
                else:
                    T2 = f"xmm{regs[1]}"
                    lines = [f"vextractf128 {T1}, {s1}, 1", f"vextractf128 {T2}, {s2}, 1",
                             f"{mnemonic} {T1}, {T1}, {T2}{tail}", f"{mnemonic} {dx}, {sx}, {s2x}{tail}",
                             f"vinsertf128 {dst}, {dst}, {T1}, 1"]
            else:
                regs, pro, epi, sp = pick_vec(1, {di, si})
                T1 = f"xmm{regs[0]}"
                lo = memory_operand_text(md, ops[2], 128, X86_OP_MEM, rsp_adjust=sp, rip_reg=rip_reg)[0]
                hi = memory_operand_text(md, ops[2], 128, X86_OP_MEM, rsp_adjust=sp, extra_disp=16, rip_reg=rip_reg)[0]
                lines = [f"vextractf128 {T1}, {s1}, 1", f"{mnemonic} {T1}, {T1}, {hi}{tail}",
                         f"{mnemonic} {dx}, {sx}, {lo}{tail}", f"vinsertf128 {dst}, {dst}, {T1}, 1"]
            return emit(pro + lines + epi)

    # VPSHUFHW / VPSHUFLW (YMM)
    if (mnemonic in {"vpshufhw", "vpshuflw"} and len(ops) == 3 and is_register_operand(ops[0], X86_OP_REG)
            and ops[1].type in (X86_OP_REG, X86_OP_MEM) and ops[2].type == X86_OP_IMM
            and reg_name(md, ops[0]).startswith("ymm")):
        dst = reg_name(md, ops[0])
        src = reg_name(md, ops[1]) if ops[1].type == X86_OP_REG else None
        if src is None or src.startswith("ymm"):
            imm, dx = int(ops[2].imm) & 0xFF, "xmm" + dst[3:]
            regs, pro, epi, sp = pick_vec(1, {int(dst[3:])} | ({int(src[3:])} if src else set()))
            T = f"xmm{regs[0]}"
            if src:
                lines = [f"vextractf128 {T}, {src}, 1", f"{mnemonic} {T}, {T}, 0x{imm:X}",
                         f"{mnemonic} {dx}, {'xmm' + src[3:]}, 0x{imm:X}"]
            else:
                lo = memory_operand_text(md, ops[1], 128, X86_OP_MEM, rsp_adjust=sp, rip_reg=rip_reg)[0]
                hi = memory_operand_text(md, ops[1], 128, X86_OP_MEM, rsp_adjust=sp, extra_disp=16, rip_reg=rip_reg)[0]
                lines = [f"{mnemonic} {T}, {hi}, 0x{imm:X}", f"{mnemonic} {dx}, {lo}, 0x{imm:X}"]
            lines.append(f"vinsertf128 {dst}, {dst}, {T}, 1")
            return emit(pro + lines + epi)

    # Shifts of YMM by immediate / XMM count / memory count
    if (mnemonic in {"vpsrlw", "vpsrld", "vpsrlq", "vpsllw", "vpslld", "vpsllq", "vpsraw", "vpsrad"} and len(ops) == 3
            and is_register_operand(ops[0], X86_OP_REG) and is_register_operand(ops[1], X86_OP_REG)
            and ops[2].type in (X86_OP_IMM, X86_OP_REG, X86_OP_MEM)
            and reg_name(md, ops[0]).startswith("ymm") and reg_name(md, ops[1]).startswith("ymm")
            and (ops[2].type != X86_OP_REG or reg_name(md, ops[2]).startswith("xmm"))):
        dst, src = reg_name(md, ops[0]), reg_name(md, ops[1])
        forb = {int(dst[3:]), int(src[3:])} | ({int(reg_name(md, ops[2])[3:])} if ops[2].type == X86_OP_REG else set())
        regs, pro, epi, sp = pick_vec(1, forb)
        T = f"xmm{regs[0]}"
        if ops[2].type == X86_OP_IMM:
            cnt = f"0x{int(ops[2].imm) & 0xFF:X}"
        elif ops[2].type == X86_OP_REG:
            cnt = reg_name(md, ops[2])
        else:
            cnt = memory_operand_text(md, ops[2], 128, X86_OP_MEM, rsp_adjust=sp, rip_reg=rip_reg)[0]
        return emit(pro + [f"vextractf128 {T}, {src}, 1", f"{mnemonic} {T}, {T}, {cnt}",
                           f"{mnemonic} {'xmm' + dst[3:]}, {'xmm' + src[3:]}, {cnt}",
                           f"vinsertf128 {dst}, {dst}, {T}, 1"] + epi)

    if mnemonic in in_lane_3op:
        if (len(ops) != 3 or not is_register_operand(ops[0], X86_OP_REG)
                or not is_register_operand(ops[1], X86_OP_REG)
                or ops[2].type not in (X86_OP_REG, X86_OP_MEM)):
            raise PatchError(f"{mnemonic.upper()} requires YMM destination, YMM src1, and YMM/memory src2")
        dst, src1 = reg_name(md, ops[0]), reg_name(md, ops[1])
        if not (dst.startswith("ymm") and src1.startswith("ymm")):
            raise PatchError(f"{mnemonic.upper()} destination and first source must be YMM")
        src2 = reg_name(md, ops[2]) if ops[2].type == X86_OP_REG else None
        if src2 and not src2.startswith("ymm"):
            raise PatchError(f"{mnemonic.upper()} register second source must be YMM")
        dst_xmm, s1_xmm = "xmm" + dst[3:], "xmm" + src1[3:]
        s2_xmm = ("xmm" + src2[3:]) if src2 else None
        forbidden = {dst_xmm, s1_xmm}
        if s2_xmm:
            forbidden.add(s2_xmm)
        xmm_avail = [r for r in [f"xmm{i}" for i in range(15, -1, -1)] if r not in forbidden]
        sc1, sc2 = xmm_avail[0], xmm_avail[1]
        sc1_ymm, sc2_ymm = "ymm" + sc1[3:], "ymm" + sc2[3:]
        mem_hi, mem_lo = None, None
        if ops[2].type == X86_OP_MEM:
            mem_lo, _ = memory_operand_text(md, ops[2], 128, X86_OP_MEM, rsp_adjust=64, rip_reg=rip_reg)
            mem_hi, _ = memory_operand_text(md, ops[2], 128, X86_OP_MEM, rsp_adjust=64, extra_disp=16, rip_reg=rip_reg)

        lines = [
            "lea rsp, [rsp - 0x40]",
            f"vmovups [rsp], {sc1_ymm}",
            f"vmovups [rsp + 0x20], {sc2_ymm}",
            f"vextractf128 {sc1}, {src1}, 1",
        ]
        if src2:
            lines.append(f"vextractf128 {sc2}, {src2}, 1")
            lines.append(f"{mnemonic} {sc1}, {sc1}, {sc2}")
            lines.append(f"{mnemonic} {dst_xmm}, {s1_xmm}, {s2_xmm}")
        else:
            lines.append(f"{mnemonic} {sc1}, {sc1}, {mem_hi}")
            lines.append(f"{mnemonic} {dst_xmm}, {s1_xmm}, {mem_lo}")
        lines.extend([
            f"vinsertf128 {dst}, {dst}, {sc1}, 1",
            f"vmovups {sc1_ymm}, [rsp]",
            f"vmovups {sc2_ymm}, [rsp + 0x20]",
            "lea rsp, [rsp + 0x40]",
        ])
        return emit(lines)

    if mnemonic in {"vpshufhw", "vpshuflw", "vpshufd"}:
        if (len(ops) != 3 or not is_register_operand(ops[0], X86_OP_REG)
                or ops[1].type not in (X86_OP_REG, X86_OP_MEM)
                or ops[2].type != X86_OP_IMM):
            raise PatchError(f"{mnemonic.upper()} requires YMM destination, YMM/memory source, and immediate")
        dst = reg_name(md, ops[0])
        if not dst.startswith("ymm"):
            raise PatchError(f"{mnemonic.upper()} requires YMM destination (XMM form is native AVX1)")
        src = reg_name(md, ops[1]) if ops[1].type == X86_OP_REG else None
        if src and not src.startswith("ymm"):
            raise PatchError(f"{mnemonic.upper()} register source must be YMM")
        imm = int(ops[2].imm) & 0xFF
        dst_xmm = "xmm" + dst[3:]
        src_xmm = ("xmm" + src[3:]) if src else None
        forbidden = {dst_xmm}
        if src_xmm:
            forbidden.add(src_xmm)
        sc_xmm = next(r for r in [f"xmm{i}" for i in range(15, -1, -1)] if r not in forbidden)
        sc_ymm = "ymm" + sc_xmm[3:]
        lines = [
            "lea rsp, [rsp - 0x20]",
            f"vmovups [rsp], {sc_ymm}",
        ]
        if src:
            lines.extend([
                f"vextractf128 {sc_xmm}, {src}, 1",
                f"{mnemonic} {sc_xmm}, {sc_xmm}, 0x{imm:X}",
                f"{mnemonic} {dst_xmm}, {src_xmm}, 0x{imm:X}",
            ])
        else:
            mem_lo, _ = memory_operand_text(md, ops[1], 128, X86_OP_MEM, rsp_adjust=32, rip_reg=rip_reg)
            mem_hi, _ = memory_operand_text(md, ops[1], 128, X86_OP_MEM, rsp_adjust=32, extra_disp=16, rip_reg=rip_reg)
            lines.extend([
                f"{mnemonic} {sc_xmm}, {mem_hi}, 0x{imm:X}",
                f"{mnemonic} {dst_xmm}, {mem_lo}, 0x{imm:X}",
            ])
        lines.extend([
            f"vinsertf128 {dst}, {dst}, {sc_xmm}, 1",
            f"vmovups {sc_ymm}, [rsp]",
            "lea rsp, [rsp + 0x20]",
        ])
        return emit(lines)

    if mnemonic in {"vpblendw", "vpalignr"}:
        if (len(ops) != 4 or not is_register_operand(ops[0], X86_OP_REG)
                or not is_register_operand(ops[1], X86_OP_REG)
                or ops[2].type not in (X86_OP_REG, X86_OP_MEM)
                or ops[3].type != X86_OP_IMM):
            raise PatchError(f"{mnemonic.upper()} requires YMM destination, YMM src1, YMM/memory src2, and immediate")
        dst, src1 = reg_name(md, ops[0]), reg_name(md, ops[1])
        if not (dst.startswith("ymm") and src1.startswith("ymm")):
            raise PatchError(f"{mnemonic.upper()} destination and first source must be YMM")
        src2 = reg_name(md, ops[2]) if ops[2].type == X86_OP_REG else None
        if src2 and not src2.startswith("ymm"):
            raise PatchError(f"{mnemonic.upper()} register second source must be YMM")
        imm = int(ops[3].imm) & 0xFF
        dst_xmm, s1_xmm = "xmm" + dst[3:], "xmm" + src1[3:]
        s2_xmm = ("xmm" + src2[3:]) if src2 else None
        forbidden = {dst_xmm, s1_xmm}
        if s2_xmm:
            forbidden.add(s2_xmm)
        xmm_avail = [r for r in [f"xmm{i}" for i in range(15, -1, -1)] if r not in forbidden]
        sc1, sc2 = xmm_avail[0], xmm_avail[1]
        sc1_ymm, sc2_ymm = "ymm" + sc1[3:], "ymm" + sc2[3:]
        lines = [
            "lea rsp, [rsp - 0x40]",
            f"vmovups [rsp], {sc1_ymm}",
            f"vmovups [rsp + 0x20], {sc2_ymm}",
            f"vextractf128 {sc1}, {src1}, 1",
        ]
        if src2:
            lines.extend([
                f"vextractf128 {sc2}, {src2}, 1",
                f"{mnemonic} {sc1}, {sc1}, {sc2}, 0x{imm:X}",
                f"{mnemonic} {dst_xmm}, {s1_xmm}, {s2_xmm}, 0x{imm:X}",
            ])
        else:
            mem_lo, _ = memory_operand_text(md, ops[2], 128, X86_OP_MEM, rsp_adjust=64, rip_reg=rip_reg)
            mem_hi, _ = memory_operand_text(md, ops[2], 128, X86_OP_MEM, rsp_adjust=64, extra_disp=16, rip_reg=rip_reg)
            lines.extend([
                f"{mnemonic} {sc1}, {sc1}, {mem_hi}, 0x{imm:X}",
                f"{mnemonic} {dst_xmm}, {s1_xmm}, {mem_lo}, 0x{imm:X}",
            ])
        lines.extend([
            f"vinsertf128 {dst}, {dst}, {sc1}, 1",
            f"vmovups {sc1_ymm}, [rsp]",
            f"vmovups {sc2_ymm}, [rsp + 0x20]",
            "lea rsp, [rsp + 0x40]",
        ])
        return emit(lines)

    if mnemonic in {"vpsrlw", "vpsrld", "vpsrlq", "vpsllw", "vpslld", "vpsllq", "vpsraw", "vpsrad"}:
        if (len(ops) != 3 or not is_register_operand(ops[0], X86_OP_REG)
                or not is_register_operand(ops[1], X86_OP_REG)
                or ops[2].type not in (X86_OP_IMM, X86_OP_REG, X86_OP_MEM)):
            raise PatchError(f"{mnemonic.upper()} requires YMM destination, YMM source, and shift count")
        dst, src = reg_name(md, ops[0]), reg_name(md, ops[1])
        if not (dst.startswith("ymm") and src.startswith("ymm")):
            raise PatchError(f"{mnemonic.upper()} destination and first source must be YMM")
        dst_xmm, src_xmm = "xmm" + dst[3:], "xmm" + src[3:]
        forbidden = {dst_xmm, src_xmm}
        if ops[2].type == X86_OP_REG:
            cnt_reg = reg_name(md, ops[2])
            if not cnt_reg.startswith("xmm"):
                raise PatchError(f"{mnemonic.upper()} register count must be XMM")
            forbidden.add(cnt_reg)
            count_op = cnt_reg
        elif ops[2].type == X86_OP_IMM:
            count_op = f"0x{int(ops[2].imm) & 0xFF:X}"
        else:
            count_op, _ = memory_operand_text(md, ops[2], 128, X86_OP_MEM, rsp_adjust=32, rip_reg=rip_reg)
        scratch = next(r for r in [f"xmm{i}" for i in range(15, -1, -1)] if r not in forbidden)
        scratch_ymm = "ymm" + scratch[3:]
        lines = [
            "lea rsp, [rsp - 0x20]",
            f"vmovups [rsp], {scratch_ymm}",
            f"vextractf128 {scratch}, {src}, 1",
            f"{mnemonic} {scratch}, {scratch}, {count_op}",
            f"{mnemonic} {dst_xmm}, {src_xmm}, {count_op}",
            f"vinsertf128 {dst}, {dst}, {scratch}, 1",
            f"vmovups {scratch_ymm}, [rsp]",
            "lea rsp, [rsp + 0x20]",
        ]
        return emit(lines)

    if mnemonic in {"vpsllvd", "vpsrlvd", "vpsravd", "vpsllvq", "vpsrlvq"}:
        if (len(ops) != 3 or not is_register_operand(ops[0], X86_OP_REG)
                or not is_register_operand(ops[1], X86_OP_REG)
                or ops[2].type not in (X86_OP_REG, X86_OP_MEM)):
            raise PatchError(f"{mnemonic.upper()} requires XMM/YMM destination, source-1, and register/memory counts")
        dst, src1 = reg_name(md, ops[0]), reg_name(md, ops[1])
        if dst.startswith("xmm") and src1.startswith("xmm"):
            is_ymm = False
        elif dst.startswith("ymm") and src1.startswith("ymm"):
            is_ymm = True
        else:
            raise PatchError(f"{mnemonic.upper()} destination and source-1 must both be XMM or both be YMM")
        src2 = reg_name(md, ops[2]) if ops[2].type == X86_OP_REG else None
        if src2 and not src2.startswith("ymm" if is_ymm else "xmm"):
            raise PatchError(f"{mnemonic.upper()} register count width must match destination")

        is_qword = mnemonic.endswith("q")
        mem_width = 256 if is_ymm else 128
        lane_bytes = 8 if is_qword else 4
        n_lanes = (4 if is_ymm else 2) if is_qword else (8 if is_ymm else 4)
        ptr_kw = "qword ptr" if is_qword else "dword ptr"
        reg_a = "rax" if is_qword else "eax"
        reg_c = "rcx" if is_qword else "ecx"
        reg_d = "rdx" if is_qword else "edx"
        shift_ins = {
            "vpsllvd": "shl",
            "vpsllvq": "shl",
            "vpsrlvd": "shr",
            "vpsrlvq": "shr",
            "vpsravd": "sar",
        }[mnemonic]

        lines = [
            "lea rsp, [rsp - 0x40]",
            f"vmovups [rsp], {src1}",
        ]
        if src2:
            lines.append(f"vmovups [rsp + 0x20], {src2}")
        else:
            mem_op, _ = memory_operand_text(md, ops[2], mem_width, X86_OP_MEM, rsp_adjust=0x40, rip_reg=rip_reg)
            lines.append(f"vmovups {dst}, {mem_op}")
            lines.append(f"vmovups [rsp + 0x20], {dst}")

        lines.extend([
            *([] if flags_dead else ["pushfq"]),
            "push rax",
            "push rcx",
            "push rdx",
            "mov edx, 0x1F" if mnemonic == "vpsravd" else "xor edx, edx",
        ])
        pb = 0x18 if flags_dead else 0x20  # bytes pushed above the spilled operands
        for k in range(n_lanes):
            src1_off = pb + k * lane_bytes
            src2_off = pb + 0x20 + k * lane_bytes
            lines.append(f"mov {reg_a}, {ptr_kw} [rsp + 0x{src1_off:X}]")
            lines.append(f"mov {reg_c}, {ptr_kw} [rsp + 0x{src2_off:X}]")
            if mnemonic == "vpsravd":
                lines.extend([
                    "cmp ecx, edx",
                    "cmova ecx, edx",
                    f"{shift_ins} {reg_a}, cl",
                ])
            else:
                max_shift = 64 if is_qword else 32
                lines.extend([
                    f"{shift_ins} {reg_a}, cl",
                    f"cmp {reg_c}, 0x{max_shift:X}",
                    f"cmovae {reg_a}, {reg_d}",
                ])
            lines.append(f"mov {ptr_kw} [rsp + 0x{src1_off:X}], {reg_a}")
        lines.extend([
            "pop rdx",
            "pop rcx",
            "pop rax",
            *([] if flags_dead else ["popfq"]),
            f"vmovups {dst}, [rsp]",
            "lea rsp, [rsp + 0x40]",
        ])
        return emit(lines)

    if mnemonic in {"vgatherdps", "vpgatherdd", "vgatherqpd", "vpgatherqq",
                    "vgatherdpd", "vpgatherdq", "vgatherqps", "vpgatherqd"}:
        if (len(ops) != 3 or not is_register_operand(ops[0], X86_OP_REG)
                or ops[1].type != X86_OP_MEM or not is_register_operand(ops[2], X86_OP_REG)):
            raise PatchError(f"{mnemonic.upper()} requires register destination, VSIB memory operand, and mask register")
        dst = reg_name(md, ops[0])
        mask = reg_name(md, ops[2])
        mem = ops[1].mem
        if mem.segment:
            raise PatchError(f"{mnemonic.upper()} segment-overridden VSIB memory is not supported")
        if not mem.index:
            raise PatchError(f"{mnemonic.upper()} requires a VSIB index vector register")
        vindex = md.reg_name(mem.index).lower()

        data_bits = 64 if mnemonic in {"vgatherqpd", "vpgatherqq", "vgatherdpd", "vpgatherdq"} else 32
        idx_bits = 64 if mnemonic in {"vgatherqpd", "vpgatherqq", "vgatherqps", "vpgatherqd"} else 32
        data_bytes = data_bits // 8
        idx_bytes = idx_bits // 8

        if mnemonic in {"vgatherqps", "vpgatherqd"}:
            if not (dst.startswith("xmm") and mask.startswith("xmm") and vindex.startswith(("xmm", "ymm"))):
                raise PatchError(f"{mnemonic.upper()} requires XMM dst/mask and XMM/YMM VSIB index")
            n_lanes = 4 if vindex.startswith("ymm") else 2
        elif mnemonic in {"vgatherdpd", "vpgatherdq"}:
            if not (vindex.startswith("xmm") and ((dst.startswith("xmm") and mask.startswith("xmm"))
                                                 or (dst.startswith("ymm") and mask.startswith("ymm")))):
                raise PatchError(f"{mnemonic.upper()} requires matching XMM/YMM dst/mask and XMM VSIB index")
            n_lanes = 4 if dst.startswith("ymm") else 2
        else:
            if dst.startswith("xmm") and vindex.startswith("xmm") and mask.startswith("xmm"):
                n_lanes = 2 if data_bits == 64 else 4
            elif dst.startswith("ymm") and vindex.startswith("ymm") and mask.startswith("ymm"):
                n_lanes = 4 if data_bits == 64 else 8
            else:
                raise PatchError(f"{mnemonic.upper()} dst, index, and mask must all be XMM or all be YMM")

        base_name = md.reg_name(mem.base).lower() if mem.base else None
        if base_name == "rip":
            raise PatchError(f"{mnemonic.upper()} RIP-relative VSIB is invalid")
        base_canon = canonical_gpr(base_name) if base_name else None

        scratch_candidates = ["r11", "r10", "r9", "r8", "rdi", "rsi", "rbp",
                              "rbx", "rdx", "rax", "r12", "r13", "r14", "r15"]
        forbidden = {"rsp"} | ({base_canon} if base_canon else set())
        avail = [r for r in scratch_candidates if r not in forbidden]
        if len(avail) < 2:
            raise PatchError(f"{mnemonic.upper()} has insufficient scratch GPRs")
        idx_reg, val_gpr = avail[0], avail[1]

        disp = mem.disp + (0x78 if base_canon == "rsp" else 0)
        if not (-0x80000000 <= disp <= 0x7FFFFFFF):
            raise PatchError(f"{mnemonic.upper()} displacement overflow after adjustment: {disp}")

        components: list[str] = []
        if base_name:
            components.append(base_name)
        scale_str = f"*{mem.scale}" if mem.scale > 1 else ""
        components.append(f"{idx_reg}{scale_str}")
        expr = " + ".join(components)
        if disp > 0:
            expr = f"{expr} + 0x{disp:X}"
        elif disp < 0:
            expr = f"{expr} - 0x{abs(disp):X}"

        ptr_kw = "qword ptr" if data_bits == 64 else "dword ptr"
        val_op = val_gpr if data_bits == 64 else reg32_alias(val_gpr)
        mask_xmm = mask if mask.startswith("xmm") else ("xmm" + mask[3:])

        lines = [
            "lea rsp, [rsp - 0x60]",
            f"vmovups [rsp], {dst}",
            f"vmovups [rsp + 0x20], {vindex}",
            f"vmovups [rsp + 0x40], {mask}",
            "pushfq",
            f"push {idx_reg}",
            f"push {val_gpr}",
        ]
        for k in range(n_lanes):
            skip_lbl = f"{mnemonic}_skip_{k}_{stub_va:x}"
            dst_off = 0x18 + k * data_bytes
            idx_off = 0x38 + k * idx_bytes
            mask_off = 0x58 + k * data_bytes
            lines.extend([
                f"mov {val_op}, {ptr_kw} [rsp + 0x{mask_off:X}]",
                f"test {val_op}, {val_op}",
                f"jns {skip_lbl}",
                (f"mov {idx_reg}, qword ptr [rsp + 0x{idx_off:X}]"
                 if idx_bits == 64 else
                 f"movsxd {idx_reg}, dword ptr [rsp + 0x{idx_off:X}]"),
                f"mov {val_op}, {ptr_kw} [{expr}]",
                f"mov {ptr_kw} [rsp + 0x{dst_off:X}], {val_op}",
                f"{skip_lbl}:",
            ])
        lines.extend([
            f"pop {val_gpr}",
            f"pop {idx_reg}",
            "popfq",
        ])
        if n_lanes == 2 and data_bits == 32:
            lines.append("mov qword ptr [rsp + 8], 0")
        lines.extend([
            f"vmovups {dst}, [rsp]",
            f"vpxor {mask_xmm}, {mask_xmm}, {mask_xmm}",
            "lea rsp, [rsp + 0x60]",
        ])
        return emit(lines)

    if mnemonic in {"vpmovsxbw", "vpmovzxbw", "vpmovsxwd", "vpmovzxwd", "vpmovsxdq", "vpmovzxdq"}:
        if len(ops) != 2 or not is_register_operand(ops[0], X86_OP_REG) or ops[1].type not in (X86_OP_REG, X86_OP_MEM):
            raise PatchError(f"{mnemonic.upper()} requires YMM destination and XMM/memory source")
        dst = reg_name(md, ops[0])
        if not dst.startswith("ymm"):
            raise PatchError(f"{mnemonic.upper()} requires YMM destination")
        src = reg_name(md, ops[1]) if ops[1].type == X86_OP_REG else None
        if src and not src.startswith("xmm"):
            raise PatchError(f"{mnemonic.upper()} register source must be XMM")
        dst_xmm = "xmm" + dst[3:]
        forbidden = {dst_xmm}
        if src:
            forbidden.add(src)
        scratch = next(r for r in [f"xmm{i}" for i in range(15, -1, -1)] if r not in forbidden)
        scratch_ymm = "ymm" + scratch[3:]
        lines = [
            "lea rsp, [rsp - 0x20]",
            f"vmovups [rsp], {scratch_ymm}",
        ]
        if src:
            lines.extend([
                f"vpsrldq {scratch}, {src}, 8",
                f"{mnemonic} {scratch}, {scratch}",
                f"{mnemonic} {dst_xmm}, {src}",
            ])
        else:
            mem_op, _ = memory_operand_text(md, ops[1], 128, X86_OP_MEM, rsp_adjust=32, rip_reg=rip_reg)
            lines.extend([
                f"vmovdqu {scratch}, {mem_op}",
                f"{mnemonic} {dst_xmm}, {scratch}",
                f"vpsrldq {scratch}, {scratch}, 8",
                f"{mnemonic} {scratch}, {scratch}",
            ])
        lines.extend([
            f"vinsertf128 {dst}, {dst}, {scratch}, 1",
            f"vmovups {scratch_ymm}, [rsp]",
            "lea rsp, [rsp + 0x20]",
        ])
        return emit(lines)

    if mnemonic in {"vpmovsxbd", "vpmovzxbd", "vpmovsxwq", "vpmovzxwq", "vpmovsxbq", "vpmovzxbq"}:
        if len(ops) != 2 or not is_register_operand(ops[0], X86_OP_REG) or ops[1].type not in (X86_OP_REG, X86_OP_MEM):
            raise PatchError(f"{mnemonic.upper()} requires YMM destination and XMM/memory source")
        dst = reg_name(md, ops[0])
        if not dst.startswith("ymm"):
            raise PatchError(f"{mnemonic.upper()} requires YMM destination (XMM form is native AVX1)")
        src = reg_name(md, ops[1]) if ops[1].type == X86_OP_REG else None
        if src and not src.startswith("xmm"):
            raise PatchError(f"{mnemonic.upper()} register source must be XMM")
        dst_xmm = "xmm" + dst[3:]
        forbidden = {dst_xmm}
        if src:
            forbidden.add(src)
        scratch = next(r for r in [f"xmm{i}" for i in range(15, -1, -1)] if r not in forbidden)
        scratch_ymm = "ymm" + scratch[3:]
        is_bq = mnemonic in {"vpmovsxbq", "vpmovzxbq"}
        mem_bits = 32 if is_bq else 64
        shift_bytes = 2 if is_bq else 4
        load_ins = "vmovd" if is_bq else "vmovq"
        lines = [
            "lea rsp, [rsp - 0x20]",
            f"vmovups [rsp], {scratch_ymm}",
        ]
        if src:
            lines.append(f"vmovdqa {scratch}, {src}")
        else:
            mem_op = memory_operand_text(md, ops[1], mem_bits, X86_OP_MEM, rsp_adjust=32, rip_reg=rip_reg)[0]
            lines.append(f"{load_ins} {scratch}, {mem_op}")
        lines.extend([
            f"{mnemonic} {dst_xmm}, {scratch}",
            f"vpsrldq {scratch}, {scratch}, {shift_bytes}",
            f"{mnemonic} {scratch}, {scratch}",
            f"vinsertf128 {dst}, {dst}, {scratch}, 1",
            f"vmovups {scratch_ymm}, [rsp]",
            "lea rsp, [rsp + 0x20]",
        ])
        return emit(lines)

    if mnemonic in {"vpermq", "vpermpd"}:
        if (len(ops) != 3 or not is_register_operand(ops[0], X86_OP_REG)
                or ops[1].type not in (X86_OP_REG, X86_OP_MEM)
                or ops[2].type != X86_OP_IMM):
            raise PatchError(f"{mnemonic.upper()} requires YMM destination, YMM/memory source, and immediate control")
        dst = reg_name(md, ops[0])
        if not dst.startswith("ymm"):
            raise PatchError(f"{mnemonic.upper()} requires YMM destination")
        src = reg_name(md, ops[1]) if ops[1].type == X86_OP_REG else None
        if src and not src.startswith("ymm"):
            raise PatchError(f"{mnemonic.upper()} register source must be YMM")
        imm = int(ops[2].imm) & 0xFF
        idxs = [(imm >> (2 * k)) & 3 for k in range(4)]
        lines = []
        if ops[1].type == X86_OP_MEM:
            mem_256, _ = memory_operand_text(md, ops[1], 256, X86_OP_MEM, rsp_adjust=0, rip_reg=rip_reg)
            lines.append(f"vmovups {dst}, {mem_256}")
            src_ymm = dst
        else:
            src_ymm = src
        lines.extend([
            "lea rsp, [rsp - 0x40]",
            f"vmovups [rsp], {src_ymm}",
            "push rax",
        ])
        for k, idx in enumerate(idxs):
            lines.append(f"mov rax, qword ptr [rsp + 0x{8 + idx * 8:X}]")
            lines.append(f"mov qword ptr [rsp + 0x{0x28 + k * 8:X}], rax")
        lines.extend([
            "pop rax",
            f"vmovups {dst}, [rsp + 0x20]",
            "lea rsp, [rsp + 0x40]",
        ])
        return emit(lines)

    if mnemonic in {"vpermps", "vpermd"}:
        if (len(ops) != 3 or not is_register_operand(ops[0], X86_OP_REG)
                or not is_register_operand(ops[1], X86_OP_REG)
                or ops[2].type not in (X86_OP_REG, X86_OP_MEM)):
            raise PatchError(f"{mnemonic.upper()} requires YMM destination, YMM index, and YMM/memory source")
        dst = reg_name(md, ops[0])
        idx = reg_name(md, ops[1])
        if not (dst.startswith("ymm") and idx.startswith("ymm")):
            raise PatchError(f"{mnemonic.upper()} destination and index must be YMM")
        src2 = reg_name(md, ops[2]) if ops[2].type == X86_OP_REG else None
        if src2 and not src2.startswith("ymm"):
            raise PatchError(f"{mnemonic.upper()} register source must be YMM")
        lines = ["lea rsp, [rsp - 0x60]", f"vmovups [rsp + 0x20], {idx}"]
        if src2:
            lines.append(f"vmovups [rsp], {src2}")
        else:
            mem_256, _ = memory_operand_text(md, ops[2], 256, X86_OP_MEM, rsp_adjust=0x60, rip_reg=rip_reg)
            if dst != idx:
                lines.append(f"vmovups {dst}, {mem_256}")
                lines.append(f"vmovups [rsp], {dst}")
            else:
                tmp_ymm = "ymm15" if idx != "ymm15" else "ymm14"
                lines.append(f"vmovups [rsp + 0x40], {tmp_ymm}")
                lines.append(f"vmovups {tmp_ymm}, {mem_256}")
                lines.append(f"vmovups [rsp], {tmp_ymm}")
                lines.append(f"vmovups {tmp_ymm}, [rsp + 0x40]")
        lines.extend(["pushfq", "push rax", "push rcx"])
        for k in range(8):
            lines.append(f"mov eax, dword ptr [rsp + 0x{0x38 + k * 4:X}]")
            lines.append("and eax, 7")
            lines.append(f"mov ecx, dword ptr [rsp + rax*4 + 0x18]")
            lines.append(f"mov dword ptr [rsp + 0x{0x58 + k * 4:X}], ecx")
        lines.extend([
            "pop rcx",
            "pop rax",
            "popfq",
            f"vmovups {dst}, [rsp + 0x40]",
            "lea rsp, [rsp + 0x60]",
        ])
        return emit(lines)

    if ins.size < 5 and not allow_short:
        raise PatchError(f"Instruction is only {ins.size} bytes; cannot fit a 5-byte detour")

    # TZCNT / LZCNT when the flags are dead: no flag fix-up code
    if (flags_dead and mnemonic in {"tzcnt", "lzcnt"} and len(ops) == 2 and is_register_operand(ops[0], X86_OP_REG)
            and ops[1].type in (X86_OP_REG, X86_OP_MEM)):
        dst = reg_name(md, ops[0])
        src = reg_name(md, ops[1]) if ops[1].type == X86_OP_REG else None
        width = ops[0].size * 8
        if (width in ((32, 64) if mnemonic == "tzcnt" else (16, 32, 64)) and canonical_gpr(dst) != "rsp"
                and not (src and canonical_gpr(src) == "rsp")):
            src_op = src or memory_operand_text(md, ops[1], width, X86_OP_MEM, rsp_adjust=0, rip_reg=rip_reg)[0]
            nz = f"{mnemonic}_nz_{stub_va:x}"
            if mnemonic == "tzcnt":
                return emit([f"bsf {dst}, {src_op}", f"jnz {nz}", f"mov {dst}, 0x{width:X}", f"{nz}:"])
            # zero input: preload 2w-1 so the common 'xor w-1' yields w
            return emit([f"bsr {dst}, {src_op}", f"jnz {nz}", f"mov {dst}, 0x{2 * width - 1:X}", f"{nz}:",
                         f"xor {dst}, 0x{width - 1:X}"])

    # BZHI: operate in the destination, 1 scratch (free if dead), no value copy, no redundant TEST
    if (mnemonic == "bzhi" and len(ops) == 3 and is_register_operand(ops[0], X86_OP_REG)
            and is_register_operand(ops[2], X86_OP_REG) and ops[1].type in (X86_OP_REG, X86_OP_MEM)):
        dst, index = reg_name(md, ops[0]), reg_name(md, ops[2])
        src = reg_name(md, ops[1]) if ops[1].type == X86_OP_REG else None
        width = ops[0].size * 8
        dc, ic = canonical_gpr(dst), canonical_gpr(index)
        sc = canonical_gpr(src) if src else None
        if width in (32, 64) and "rsp" not in (dc, ic, sc) and dc not in ("rcx", ic):
            src_op = src or memory_operand_text(md, ops[1], width, X86_OP_MEM, rsp_adjust=0, rip_reg=rip_reg)[0]
            (m,), m_pro, m_epi, _ = pick_gpr({dc, "rcx"}, 1)
            rcx_save = "rcx" not in free_gprs
            mw = m if width == 64 else reg32_alias(m)
            done, big = f"bzhi_done_{stub_va:x}", f"bzhi_big_{stub_va:x}"
            lines = []
            if width == 32 or sc != dc:
                lines.append(f"mov {dst}, {src_op}")
            if rcx_save:
                lines.append("push rcx")
            lines += m_pro
            lines += [f"movzx ecx, {reg8_alias(ic)}", f"cmp ecx, 0x{width:X}",
                      f"jae {done if flags_dead else big}",
                      f"mov {mw}, 1", f"shl {mw}, cl", f"dec {mw}", f"and {dst}, {mw}"]  # AND already sets ZF/SF, CF=OF=0
            if not flags_dead:
                lines += [f"jmp {done}", f"{big}:", f"test {dst}, {dst}", "stc"]
            lines.append(f"{done}:")
            lines += m_epi
            if rcx_save:
                lines.append("pop rcx")
            return emit(lines)

    # RORX: flags guard only when needed (and none at all for a zero rotate)
    if (mnemonic == "rorx" and len(ops) == 3 and is_register_operand(ops[0], X86_OP_REG)
            and ops[1].type in (X86_OP_REG, X86_OP_MEM) and ops[2].type == X86_OP_IMM):
        dst = reg_name(md, ops[0])
        src = reg_name(md, ops[1]) if ops[1].type == X86_OP_REG else None
        width = ops[0].size * 8
        dc, sc = canonical_gpr(dst), (canonical_gpr(src) if src else None)
        if width in (32, 64) and dc != "rsp" and sc != "rsp":
            imm = int(ops[2].imm) & (63 if width == 64 else 31)
            avoid = {dc} | ({sc} if sc else set()) | (set() if src else mem_regs_of(ops[1], width))
            pre, post, gb, _u = ([], [], 0, set()) if imm == 0 else flag_guard(avoid)
            src_op = src or memory_operand_text(md, ops[1], width, X86_OP_MEM, rsp_adjust=gb, rip_reg=rip_reg)[0]
            if imm == 0:
                lines = [f"mov {dst}, {src_op}"]  # 'ror x, 0' would not zero-extend a 32-bit dst
            elif src and dc == sc:
                lines = pre + [f"ror {dst}, 0x{imm:X}"] + post
            else:
                lines = pre + [f"mov {dst}, {src_op}", f"ror {dst}, 0x{imm:X}"] + post
            return emit(lines)

    # SHLX / SHRX / SARX: shift the destination in place (needs dst != count and dst != RCX)
    if (mnemonic in {"shlx", "shrx", "sarx"} and len(ops) == 3 and is_register_operand(ops[0], X86_OP_REG)
            and is_register_operand(ops[2], X86_OP_REG) and ops[1].type in (X86_OP_REG, X86_OP_MEM)):
        dst, count = reg_name(md, ops[0]), reg_name(md, ops[2])
        src = reg_name(md, ops[1]) if ops[1].type == X86_OP_REG else None
        width = ops[0].size * 8
        dc, cc = canonical_gpr(dst), canonical_gpr(count)
        sc = canonical_gpr(src) if src else None
        if width in (32, 64) and "rsp" not in (dc, cc, sc) and dc != cc and dc != "rcx":
            need_rcx = cc != "rcx"
            rcx_save = need_rcx and "rcx" not in free_gprs
            avoid = {dc, cc} | ({sc} if sc else set()) | (set() if src else mem_regs_of(ops[1], width))
            pre, post, gb, _u = flag_guard(avoid)
            src_op = src or memory_operand_text(md, ops[1], width, X86_OP_MEM, rsp_adjust=gb, rip_reg=rip_reg)[0]
            lines = list(pre)
            if width == 32 or sc != dc:
                lines.append(f"mov {dst}, {src_op}")  # read the source before RCX is touched
            if need_rcx:
                if rcx_save:
                    lines.append("push rcx")
                lines.append(f"mov ecx, {reg32_alias(cc)}")
            lines.append(f"{ {'shlx': 'shl', 'shrx': 'shr', 'sarx': 'sar'}[mnemonic] } {dst}, cl")
            if rcx_save:
                lines.append("pop rcx")
            return emit(lines + post)

    # ANDN: three instructions, no scratch (AND already gives the exact ANDN flags)
    if (mnemonic == "andn" and len(ops) == 3 and all(is_register_operand(ops[i], X86_OP_REG) for i in (0, 1))
            and ops[2].type in (X86_OP_REG, X86_OP_MEM)):
        dst, s1 = reg_name(md, ops[0]), reg_name(md, ops[1])
        s2 = reg_name(md, ops[2]) if ops[2].type == X86_OP_REG else None
        width = ops[0].size * 8
        dc, s1c = canonical_gpr(dst), canonical_gpr(s1)
        s2c = canonical_gpr(s2) if s2 else None
        if width in (32, 64) and "rsp" not in (dc, s1c, s2c):
            if s2:
                s2_op, s2_regs = s2, {s2c}
            else:
                s2_op, s2_regs = memory_operand_text(md, ops[2], width, X86_OP_MEM, rsp_adjust=0, rip_reg=rip_reg)
            if dc not in s2_regs:
                return emit(([] if dc == s1c else [f"mov {dst}, {s1}"]) + [f"not {dst}", f"and {dst}, {s2_op}"])

    # BLSR / BLSI / BLSMSK when the flags are dead: LEA-based, branch-free
    if (flags_dead and mnemonic in {"blsr", "blsi", "blsmsk"} and len(ops) == 2
            and is_register_operand(ops[0], X86_OP_REG) and ops[1].type == X86_OP_REG):
        dst, src = reg_name(md, ops[0]), reg_name(md, ops[1])
        width = ops[0].size * 8
        dc, sc = canonical_gpr(dst), canonical_gpr(src)
        if width in (32, 64) and "rsp" not in (dc, sc):
            if dc != sc:
                return emit({"blsr": [f"lea {dst}, [{sc} - 1]", f"and {dst}, {src}"],
                             "blsmsk": [f"lea {dst}, [{sc} - 1]", f"xor {dst}, {src}"],
                             "blsi": [f"mov {dst}, {src}", f"neg {dst}", f"and {dst}, {src}"]}[mnemonic])
            (t,), pro, epi, _ = pick_gpr({dc}, 1)
            tw = t if width == 64 else reg32_alias(t)
            return emit(pro + {"blsr": [f"lea {tw}, [{sc} - 1]", f"and {dst}, {tw}"],
                               "blsmsk": [f"lea {tw}, [{sc} - 1]", f"xor {dst}, {tw}"],
                               "blsi": [f"mov {tw}, {dst}", f"neg {tw}", f"and {dst}, {tw}"]}[mnemonic] + epi)

    # MOVBE store (64-bit): BSWAP, store, BSWAP back: no scratch, no stack
    if (mnemonic == "movbe" and len(ops) == 2 and ops[0].type == X86_OP_MEM
            and is_register_operand(ops[1], X86_OP_REG) and ops[1].size == 8):
        r = reg_name(md, ops[1])
        mem_text, m_regs = memory_operand_text(md, ops[0], 64, X86_OP_MEM, rsp_adjust=0, rip_reg=rip_reg)
        if canonical_gpr(r) != "rsp" and canonical_gpr(r) not in m_regs:
            return emit([f"bswap {r}", f"mov {mem_text}, {r}", f"bswap {r}"])

    if mnemonic == "tzcnt":
        if len(ops) != 2 or not is_register_operand(ops[0], X86_OP_REG) or ops[1].type not in (X86_OP_REG, X86_OP_MEM):
            raise PatchError("TZCNT requires register destination and register/memory source")
        dst = reg_name(md, ops[0])
        src = reg_name(md, ops[1]) if ops[1].type == X86_OP_REG else None
        width = ops[0].size * 8
        dcanon = canonical_gpr(dst)
        src_canon = canonical_gpr(src) if src else None
        if width not in (32, 64) or dcanon == "rsp" or (src and src_canon == "rsp"):
            raise PatchError("TZCNT width or RSP operand is unsupported")
        mem_text = None
        if ops[1].type == X86_OP_MEM:
            mem_text, _ = memory_operand_text(md, ops[1], width, X86_OP_MEM, rsp_adjust=0, rip_reg=rip_reg)
        src_op = src if src is not None else mem_text
        nz_label = f"tzcnt_nz_{stub_va:x}"
        done_label = f"tzcnt_done_{stub_va:x}"
        lines = [
            f"bsf {dst}, {src_op}",
            f"jnz {nz_label}",
            f"mov {dst}, 0x{width:X}",
            f"test {dst}, {dst}",
            "stc",
            f"jmp {done_label}",
            f"{nz_label}:",
            f"test {dst}, {dst}",
            f"{done_label}:",
        ]
        return emit(lines)

    if mnemonic == "lzcnt":
        if len(ops) != 2 or not is_register_operand(ops[0], X86_OP_REG) or ops[1].type not in (X86_OP_REG, X86_OP_MEM):
            raise PatchError("LZCNT requires register destination and register/memory source")
        dst = reg_name(md, ops[0])
        src = reg_name(md, ops[1]) if ops[1].type == X86_OP_REG else None
        width = ops[0].size * 8
        dcanon = canonical_gpr(dst)
        src_canon = canonical_gpr(src) if src else None
        if width not in (16, 32, 64) or dcanon == "rsp" or (src and src_canon == "rsp"):
            raise PatchError("LZCNT width or RSP operand is unsupported")
        mem_text = None
        if ops[1].type == X86_OP_MEM:
            mem_text, _ = memory_operand_text(md, ops[1], width, X86_OP_MEM, rsp_adjust=0, rip_reg=rip_reg)
        src_op = src if src is not None else mem_text
        zero_label = f"lzcnt_zero_{stub_va:x}"
        done_label = f"lzcnt_done_{stub_va:x}"
        lines = [
            f"bsr {dst}, {src_op}",
            f"jz {zero_label}",
            f"xor {dst}, 0x{width - 1:X}",
            f"jmp {done_label}",
            f"{zero_label}:",
            f"mov {dst}, 0x{width:X}",
            f"test {dst}, {dst}",
            "stc",
            f"{done_label}:",
        ]
        return emit(lines)

    if mnemonic == "movbe":
        if len(ops) != 2:
            raise PatchError("MOVBE requires two operands")
        is_load = is_register_operand(ops[0], X86_OP_REG) and ops[1].type == X86_OP_MEM
        is_store = ops[0].type == X86_OP_MEM and is_register_operand(ops[1], X86_OP_REG)
        if not (is_load or is_store):
            raise PatchError("MOVBE requires register+memory or memory+register operands")
        reg_op, mem_op_cs = (ops[0], ops[1]) if is_load else (ops[1], ops[0])
        rname = reg_name(md, reg_op)
        rcanon = canonical_gpr(rname)
        width = reg_op.size * 8
        if width not in (16, 32, 64) or rcanon == "rsp":
            raise PatchError("MOVBE width or RSP operand is unsupported")

        if is_load:
            if width in (32, 64):
                mem_text, _ = memory_operand_text(md, mem_op_cs, width, X86_OP_MEM, rsp_adjust=0, rip_reg=rip_reg)
                return emit([f"mov {rname}, {mem_text}", f"bswap {rname}"])
            mem_text, _ = memory_operand_text(md, mem_op_cs, 16, X86_OP_MEM, rsp_adjust=8, rip_reg=rip_reg)
            return emit(["pushfq", f"mov {rname}, {mem_text}", f"rol {rname}, 8", "popfq"])

        rsp_adjust = 8 if width in (32, 64) else 16
        mem_text, mem_regs = memory_operand_text(md, mem_op_cs, width, X86_OP_MEM,
                                                 rsp_adjust=rsp_adjust, rip_reg=rip_reg)
        scratch_candidates = ["r11", "r10", "r9", "r8", "rdi", "rsi", "rbp",
                              "rbx", "rdx", "rax", "r12", "r13", "r14", "r15"]
        forbidden = {"rsp", rcanon} | mem_regs | ({canonical_gpr(rip_reg)} if rip_reg else set())
        scratch = next((r for r in scratch_candidates if r not in forbidden), None)
        if scratch is None:
            raise PatchError("MOVBE has no non-aliasing scratch register")
        if width in (32, 64):
            scratch_w = scratch if width == 64 else reg32_alias(scratch)
            return emit([
                f"push {scratch}",
                f"mov {scratch_w}, {rname}",
                f"bswap {scratch_w}",
                f"mov {mem_text}, {scratch_w}",
                f"pop {scratch}",
            ])
        scratch16 = reg16_alias(scratch)
        return emit([
            "pushfq",
            f"push {scratch}",
            f"mov {scratch16}, {rname}",
            f"rol {scratch16}, 8",
            f"mov {mem_text}, {scratch16}",
            f"pop {scratch}",
            "popfq",
        ])

    if mnemonic == "rorx":
        if len(ops) != 3 or not is_register_operand(ops[0], X86_OP_REG) or ops[1].type not in (X86_OP_REG, X86_OP_MEM) or ops[2].type != X86_OP_IMM:
            raise PatchError("RORX requires register destination, register/memory source, and immediate count")
        dst = reg_name(md, ops[0])
        src = reg_name(md, ops[1]) if ops[1].type == X86_OP_REG else None
        width = ops[0].size * 8
        dcanon = canonical_gpr(dst)
        src_canon = canonical_gpr(src) if src else None
        if width not in (32, 64) or dcanon == "rsp" or (src and src_canon == "rsp"):
            raise PatchError("RORX width or RSP operand is unsupported")
        imm = int(ops[2].imm) & (63 if width == 64 else 31)

        mem_text = None
        if ops[1].type == X86_OP_MEM:
            mem_text, _ = memory_operand_text(md, ops[1], width, X86_OP_MEM, rsp_adjust=8, rip_reg=rip_reg)

        if ops[1].type == X86_OP_REG and dst == src:
            lines = ["pushfq", f"ror {dst}, 0x{imm:X}", "popfq"]
        else:
            source_op = src if src is not None else mem_text
            lines = ["pushfq", f"mov {dst}, {source_op}", f"ror {dst}, 0x{imm:X}", "popfq"]
        return emit(lines)

    if mnemonic in {"shlx", "shrx", "sarx"}:
        if len(ops) != 3 or not all(is_register_operand(ops[i], X86_OP_REG) for i in (0, 2)) or ops[1].type not in (X86_OP_REG, X86_OP_MEM):
            raise PatchError(f"{mnemonic.upper()} requires register destination/count and register/memory source")
        dst, count = reg_name(md, ops[0]), reg_name(md, ops[2])
        src = reg_name(md, ops[1]) if ops[1].type == X86_OP_REG else None
        width = ops[0].size * 8
        dcanon, ccanon = canonical_gpr(dst), canonical_gpr(count)
        src_canon = canonical_gpr(src) if src else None
        if width not in (32, 64) or dcanon == "rsp" or ccanon == "rsp" or (src and src_canon == "rsp"):
            raise PatchError(f"{mnemonic.upper()} has unsupported width or RSP operand")

        save_rcx = dcanon != "rcx" and ccanon != "rcx"
        rsp_adjust = 24 if save_rcx else 16

        mem_text = None
        mem_regs: set[str] = set()
        if ops[1].type == X86_OP_MEM:
            mem_text, mem_regs = memory_operand_text(md, ops[1], width, X86_OP_MEM, rsp_adjust=rsp_adjust, rip_reg=rip_reg)

        scratch_candidates = ["r11", "r10", "r9", "r8", "rdi", "rsi", "rbp",
                              "rbx", "rdx", "rax", "r12", "r13", "r14", "r15"]
        forbidden = {dcanon, ccanon, "rcx", "rsp"} | mem_regs
        if src_canon:
            forbidden.add(src_canon)
        scratch = next((r for r in scratch_candidates if r not in forbidden), None)
        if scratch is None:
            raise PatchError(f"{mnemonic.upper()} has no non-aliasing scratch register")

        temp = scratch if width == 64 else reg32_alias(scratch)
        count_reg = "ecx" if width == 32 else "rcx"
        shift = {"shlx": "shl", "shrx": "shr", "sarx": "sar"}[mnemonic]

        lines = ["pushfq", f"push {scratch}"]
        if save_rcx:
            lines.append("push rcx")
        lines.append(f"mov {temp}, {src if src is not None else mem_text}")
        if ccanon != "rcx":
            lines.append(f"mov {count_reg}, {count}")
        lines.append(f"{shift} {temp}, cl")
        lines.append(f"mov {dst}, {temp}")
        if save_rcx:
            lines.append("pop rcx")
        lines.extend([f"pop {scratch}", "popfq"])
        return emit(lines)

    if mnemonic == "bzhi":
        if len(ops) != 3 or not all(is_register_operand(ops[i], X86_OP_REG) for i in (0, 2)) or ops[1].type not in (X86_OP_REG, X86_OP_MEM):
            raise PatchError("BZHI requires register destination/index and register/memory source")
        dst, index = reg_name(md, ops[0]), reg_name(md, ops[2])
        src = reg_name(md, ops[1]) if ops[1].type == X86_OP_REG else None
        width = ops[0].size * 8
        dcanon, icanon = canonical_gpr(dst), canonical_gpr(index)
        src_canon = canonical_gpr(src) if src else None
        if width not in (32, 64) or dcanon == "rsp" or icanon == "rsp" or (src and src_canon == "rsp"):
            raise PatchError("BZHI has unsupported width or RSP operand")

        save_rcx = dcanon != "rcx"
        rsp_adjust = 24 if save_rcx else 16

        mem_text = None
        mem_regs: set[str] = set()
        if ops[1].type == X86_OP_MEM:
            mem_text, mem_regs = memory_operand_text(md, ops[1], width, X86_OP_MEM, rsp_adjust=rsp_adjust, rip_reg=rip_reg)

        candidates = ["r11", "r10", "r9", "r8", "rdi", "rsi", "rbp",
                      "rbx", "rdx", "rax", "r12", "r13", "r14", "r15"]
        forbidden = {dcanon, icanon, "rcx", "rsp"} | mem_regs
        if src_canon:
            forbidden.add(src_canon)
        available = [r for r in candidates if r not in forbidden]
        if len(available) < 2:
            raise PatchError("BZHI has fewer than two non-aliasing scratch registers")
        value_reg, mask_reg = available[:2]
        value_w = value_reg if width == 64 else reg32_alias(value_reg)
        mask_w = mask_reg if width == 64 else reg32_alias(mask_reg)
        index32 = reg32_alias(icanon)

        too_large_label = f"bzhi_too_large_{stub_va:x}"
        flags_done_label = f"bzhi_flags_done_{stub_va:x}"

        lines = [f"push {value_reg}", f"push {mask_reg}"]
        if save_rcx:
            lines.append("push rcx")
        lines.append(f"mov {value_w}, {src if src is not None else mem_text}")
        if icanon != "rcx":
            lines.append(f"mov ecx, {index32}")
        lines.extend([
            "and ecx, 0xff",
            f"cmp ecx, 0x{width:X}",
            f"jae {too_large_label}",
            f"mov {mask_w}, 0",
            f"not {mask_w}",
            f"shl {mask_w}, cl",
            f"not {mask_w}",
            f"and {value_w}, {mask_w}",
            f"test {value_w}, {value_w}",
            f"jmp {flags_done_label}",
            f"{too_large_label}:",
            f"test {value_w}, {value_w}",
            "stc",
            f"{flags_done_label}:",
            f"mov {dst}, {value_w}",
        ])
        if save_rcx:
            lines.append("pop rcx")
        lines.extend([f"pop {mask_reg}", f"pop {value_reg}"])
        return emit(lines)

    if mnemonic == "mulx":
        if (len(ops) != 3 or not is_register_operand(ops[0], X86_OP_REG)
                or not is_register_operand(ops[1], X86_OP_REG)
                or ops[2].type not in (X86_OP_REG, X86_OP_MEM)):
            raise PatchError("MULX requires register dst_hi, register dst_lo, and register/memory source")

        dst_hi = reg_name(md, ops[0])
        dst_lo = reg_name(md, ops[1])
        src = reg_name(md, ops[2]) if ops[2].type == X86_OP_REG else None
        width = ops[0].size * 8
        hi_canon = canonical_gpr(dst_hi)
        lo_canon = canonical_gpr(dst_lo)
        src_canon = canonical_gpr(src) if src else None

        if width not in (32, 64) or hi_canon == "rsp" or lo_canon == "rsp" or (src and src_canon == "rsp"):
            raise PatchError("MULX width or RSP operand is unsupported")

        rsp_adjust = 16 if flags_dead else 24
        mem_text = None
        if ops[2].type == X86_OP_MEM:
            mem_text, _ = memory_operand_text(md, ops[2], width, X86_OP_MEM, rsp_adjust=rsp_adjust, rip_reg=rip_reg)

        source_op = src if src is not None else mem_text
        ax = "rax" if width == 64 else "eax"
        dx = "rdx" if width == 64 else "edx"

        lines = [
            *([] if flags_dead else ["pushfq"]),
            "push rax",
            "push rdx",
        ]

        if ops[2].type == X86_OP_MEM:
            lines.append(f"mov {ax}, {source_op}")
            lines.append(f"mul {dx}")
        elif src_canon == "rax":
            lines.append(f"mul {dx}")
        else:
            lines.append(f"mov {ax}, {dx}")
            lines.append(f"mul {source_op}")

        # Write dst_lo before dst_hi so dst_hi == dst_lo yields the high half (per Intel SDM)
        if lo_canon not in ("rax", "rdx"):
            lines.append(f"mov {dst_lo}, {ax}")
        if lo_canon == "rdx":
            lines.append(f"mov qword ptr [rsp], {ax}" if width == 64 else "mov qword ptr [rsp], rax")
        if lo_canon == "rax":
            lines.append(f"mov qword ptr [rsp + 8], {ax}" if width == 64 else "mov qword ptr [rsp + 8], rax")

        if hi_canon not in ("rax", "rdx"):
            lines.append(f"mov {dst_hi}, {dx}")
        if hi_canon == "rdx":
            lines.append(f"mov qword ptr [rsp], {dx}" if width == 64 else "mov qword ptr [rsp], rdx")
        if hi_canon == "rax":
            lines.append(f"mov qword ptr [rsp + 8], {dx}" if width == 64 else "mov qword ptr [rsp + 8], rdx")

        lines.extend([
            "pop rdx",
            "pop rax",
            *([] if flags_dead else ["popfq"]),
        ])
        return emit(lines)

    if mnemonic in {"blsr", "blsi", "blsmsk"}:
        if len(ops) != 2 or not is_register_operand(ops[0], X86_OP_REG) or ops[1].type not in (X86_OP_REG, X86_OP_MEM):
            raise PatchError(f"{mnemonic.upper()} requires register destination and register/memory source")
        dst = reg_name(md, ops[0])
        src = reg_name(md, ops[1]) if ops[1].type == X86_OP_REG else None
        width = ops[0].size * 8
        dcanon = canonical_gpr(dst)
        src_canon = canonical_gpr(src) if src else None
        if width not in (32, 64) or dcanon == "rsp" or (src and src_canon == "rsp"):
            raise PatchError(f"{mnemonic.upper()} width or RSP operand is unsupported")

        mem_text = None
        mem_regs: set[str] = set()
        if ops[1].type == X86_OP_MEM:
            mem_text, mem_regs = memory_operand_text(md, ops[1], width, X86_OP_MEM, rsp_adjust=8, rip_reg=rip_reg)

        candidates = ["r11", "r10", "r9", "r8", "rdi", "rsi", "rbp",
                      "rbx", "rdx", "rax", "r12", "r13", "r14", "r15"]
        forbidden = {dcanon, "rsp"} | mem_regs | ({canonical_gpr(rip_reg)} if rip_reg else set())
        if src_canon:
            forbidden.add(src_canon)
        scratch = next((r for r in candidates if r not in forbidden), None)
        if scratch is None:
            raise PatchError(f"{mnemonic.upper()} has no non-aliasing scratch register")

        tmp = scratch if width == 64 else reg32_alias(scratch)
        src_op = src if src is not None else mem_text
        zero_lbl = f"{mnemonic}_zero_{stub_va:x}"
        done_lbl = f"{mnemonic}_done_{stub_va:x}"

        lines = [
            f"push {scratch}",
            f"mov {tmp}, {src_op}",
            f"test {tmp}, {tmp}",
            f"jz {zero_lbl}",
        ]
        if mnemonic == "blsr":
            lines.extend([
                f"mov {dst}, {tmp}",
                f"dec {dst}",
                f"and {dst}, {tmp}",
                f"jmp {done_lbl}",
                f"{zero_lbl}:",
                f"xor {dst}, {dst}",
                "stc",
                f"{done_lbl}:",
            ])
        elif mnemonic == "blsi":
            lines.extend([
                f"mov {dst}, {tmp}",
                f"neg {dst}",
                f"and {dst}, {tmp}",
                "stc",
                f"jmp {done_lbl}",
                f"{zero_lbl}:",
                f"xor {dst}, {dst}",
                f"{done_lbl}:",
            ])
        else:  # blsmsk
            lines.extend([
                f"mov {dst}, {tmp}",
                f"dec {dst}",
                f"xor {dst}, {tmp}",
                f"jmp {done_lbl}",
                f"{zero_lbl}:",
                f"xor {dst}, {dst}",
                f"dec {dst}",
                f"test {dst}, {dst}",
                "stc",
                f"{done_lbl}:",
            ])
        lines.append(f"pop {scratch}")
        return emit(lines)

    if mnemonic == "andn":
        if (len(ops) != 3 or not all(is_register_operand(ops[i], X86_OP_REG) for i in (0, 1))
                or ops[2].type not in (X86_OP_REG, X86_OP_MEM)):
            raise PatchError("ANDN requires register destination, register src1, and register/memory src2")

        dst, src1 = reg_name(md, ops[0]), reg_name(md, ops[1])
        src2 = reg_name(md, ops[2]) if ops[2].type == X86_OP_REG else None
        width = ops[0].size * 8
        dcanon, s1canon = canonical_gpr(dst), canonical_gpr(src1)
        s2canon = canonical_gpr(src2) if src2 else None

        if width not in (32, 64) or dcanon == "rsp" or s1canon == "rsp" or (src2 and s2canon == "rsp"):
            raise PatchError("ANDN has unsupported width or RSP operand")

        rsp_adjust = 8
        mem_text = None
        mem_regs: set[str] = set()
        if ops[2].type == X86_OP_MEM:
            mem_text, mem_regs = memory_operand_text(md, ops[2], width, X86_OP_MEM, rsp_adjust=rsp_adjust, rip_reg=rip_reg)

        candidates = ["r11", "r10", "r9", "r8", "rdi", "rsi", "rbp",
                      "rbx", "rdx", "rax", "r12", "r13", "r14", "r15"]
        forbidden = {dcanon, s1canon, "rsp"} | mem_regs
        if s2canon:
            forbidden.add(s2canon)
        scratch = next((r for r in candidates if r not in forbidden), None)
        if scratch is None:
            raise PatchError("ANDN has no non-aliasing scratch register")

        temp = scratch if width == 64 else reg32_alias(scratch)
        source2_op = src2 if src2 is not None else mem_text

        lines = [
            f"push {scratch}",
            f"mov {temp}, {src1}",
            f"not {temp}",
            f"and {temp}, {source2_op}",
            f"mov {dst}, {temp}",
            f"pop {scratch}",
        ]
        return emit(lines)

    # FMA3 (fmadd/fmsub/fnmadd/fmaddsub): the product goes straight into dst whenever the addend is not dst
    _fm = re.fullmatch(r"v(fmadd|fmsub|fnmadd|fmaddsub)(132|213|231)(ps|pd|ss|sd)", mnemonic)
    if (_fm and len(ops) == 3 and all(is_register_operand(ops[i], X86_OP_REG) for i in (0, 1))
            and ops[2].type in (X86_OP_REG, X86_OP_MEM)):
        fop, order, suf = _fm.groups()
        scalar = suf in ("ss", "sd")
        dst, s2 = reg_name(md, ops[0]), reg_name(md, ops[1])
        s3 = reg_name(md, ops[2]) if ops[2].type == X86_OP_REG else None
        cls = "xmm" if scalar else ("ymm" if dst.startswith("ymm") else "xmm")
        zreg = {"132": s2, "213": s3, "231": dst}[order]  # None: the addend is the memory operand
        if (not (fop == "fmaddsub" and scalar) and dst.startswith(cls) and s2.startswith(cls)
                and (s3 is None or s3.startswith(cls)) and not (fop == "fnmadd" and scalar and zreg is None)):
            z_is_dst = zreg == dst
            if scalar:
                need = 0 if (not z_is_dst and fop != "fnmadd") else 1
            elif fop == "fnmadd":
                need = 1 if (z_is_dst or zreg is None) else 0
            else:
                need = 1 if z_is_dst else 0
            forb = {int(dst[3:]), int(s2[3:])} | ({int(s3[3:])} if s3 else set())
            regs, pro, epi, sp = pick_vec(need, forb) if need else ([], [], [], 0)
            mem_bits = (32 if suf == "ss" else 64) if scalar else (256 if cls == "ymm" else 128)
            s3op = s3 or memory_operand_text(md, ops[2], mem_bits, X86_OP_MEM, rsp_adjust=sp, rip_reg=rip_reg)[0]
            X = dst if order == "132" else s2
            Y = dst if order == "213" else s3op
            Zs = {"132": s2, "213": s3op, "231": dst}[order]
            mul, add, sub = f"vmul{suf}", f"vadd{suf}", f"vsub{suf}"
            if scalar:
                mov = "vmovss" if suf == "ss" else "vmovsd"
                if need == 0:
                    lines = [f"{mul} {dst}, {dst}, {Y if order == '132' else X}",
                             f"{add if fop == 'fmadd' else sub} {dst}, {dst}, {Zs}"]
                else:
                    P = f"xmm{regs[0]}"
                    lines = [f"{mul} {P}, {X}, {Y}"]
                    if fop == "fmadd":
                        lines.append(f"{add} {dst}, {dst}, {P}")
                    elif fop == "fmsub":
                        lines += [f"{sub} {P}, {P}, {dst}", f"{mov} {dst}, {dst}, {P}"]
                    elif z_is_dst:
                        lines.append(f"{sub} {dst}, {dst}, {P}")
                    else:
                        lines += [f"{sub} {P}, {Zs}, {P}", f"{mov} {dst}, {dst}, {P}"]
            elif need == 0:
                lines = [f"{mul} {dst}, {X}, {Y}",
                         {"fmadd": f"{add} {dst}, {dst}, {Zs}", "fmsub": f"{sub} {dst}, {dst}, {Zs}",
                          "fnmadd": f"{sub} {dst}, {Zs}, {dst}",
                          "fmaddsub": f"vaddsub{suf} {dst}, {dst}, {Zs}"}[fop]]
            elif zreg is None:  # fnmadd with a memory addend
                S2 = f"{cls}{regs[0]}"
                lines = [f"{mul} {dst}, {X}, {Y}", f"vmovups {S2}, {Zs}", f"{sub} {dst}, {S2}, {dst}"]
            else:  # the addend is dst itself: the product goes to a scratch register
                P = f"{cls}{regs[0]}"
                lines = [f"{mul} {P}, {X}, {Y}",
                         {"fmadd": f"{add} {dst}, {P}, {dst}", "fmsub": f"{sub} {dst}, {P}, {dst}",
                          "fnmadd": f"{sub} {dst}, {dst}, {P}",
                          "fmaddsub": f"vaddsub{suf} {dst}, {P}, {dst}"}[fop]]
            return emit(pro + lines + epi)

    fma_match = re.fullmatch(r"v(f(?:n)?m(?:add|sub|addsub|subadd))(132|213|231)(ps|pd|ss|sd)", mnemonic)
    if fma_match:
        fma_op, order, suffix = fma_match.groups()
        if fma_op in ("fmaddsub", "fmsubadd") and suffix in ("ss", "sd"):
            raise PatchError(f"{mnemonic.upper()} is invalid for scalar suffix {suffix}")
        if (len(ops) != 3 or not is_register_operand(ops[0], X86_OP_REG)
                or not is_register_operand(ops[1], X86_OP_REG)
                or ops[2].type not in (X86_OP_REG, X86_OP_MEM)):
            raise PatchError(f"{mnemonic.upper()} requires vector destination, source-2, and register/memory source-3")

        dst = reg_name(md, ops[0])
        src2 = reg_name(md, ops[1])
        src3 = reg_name(md, ops[2]) if ops[2].type == X86_OP_REG else None

        if suffix in ("ss", "sd"):
            if not (dst.startswith("xmm") and src2.startswith("xmm") and (src3 is None or src3.startswith("xmm"))):
                raise PatchError(f"{mnemonic.upper()} operands must be XMM registers")
            is_ymm = False
            mem_width = 32 if suffix == "ss" else 64
        else:
            if dst.startswith("xmm"):
                if not (src2.startswith("xmm") and (src3 is None or src3.startswith("xmm"))):
                    raise PatchError(f"{mnemonic.upper()} operands must all be XMM")
                is_ymm = False
                mem_width = 128
            elif dst.startswith("ymm"):
                if not (src2.startswith("ymm") and (src3 is None or src3.startswith("ymm"))):
                    raise PatchError(f"{mnemonic.upper()} operands must all be YMM")
                is_ymm = True
                mem_width = 256
            else:
                raise PatchError(f"{mnemonic.upper()} requires XMM or YMM operands")

        if fma_op in ("fmadd", "fmsub"):
            n_scratch = 1
        elif fma_op in ("fnmadd", "fnmsub"):
            n_scratch = 2
        else:
            n_scratch = 3

        forbidden = {"xmm" + dst[3:], "xmm" + src2[3:]}
        if src3:
            forbidden.add("xmm" + src3[3:])
        avail_idxs = [i for i in range(15, -1, -1) if f"xmm{i}" not in forbidden]
        if len(avail_idxs) < n_scratch:
            raise PatchError(f"{mnemonic.upper()} has insufficient vector scratch registers")
        scratch_idxs = avail_idxs[:n_scratch]

        stack_bytes = 32 * n_scratch
        mem_text = None
        if ops[2].type == X86_OP_MEM:
            mem_text, _ = memory_operand_text(md, ops[2], mem_width, X86_OP_MEM,
                                             rsp_adjust=stack_bytes, rip_reg=rip_reg)
        source3_op = src3 if src3 is not None else mem_text

        if order == "132":
            op_a, op_b, op_c = dst, source3_op, src2
        elif order == "213":
            op_a, op_b, op_c = src2, dst, source3_op
        else:  # "231"
            op_a, op_b, op_c = src2, source3_op, dst

        vprefix = "ymm" if is_ymm else "xmm"
        sc1 = f"{vprefix}{scratch_idxs[0]}"
        mul_ins = f"vmul{suffix}"
        add_ins = f"vadd{suffix}"
        sub_ins = f"vsub{suffix}"
        xor_ins = "vxorps" if suffix in ("ss", "ps") else "vxorpd"
        mov_scalar_ins = "vmovss" if suffix == "ss" else "vmovsd"

        lines = [f"lea rsp, [rsp - 0x{stack_bytes:X}]"]
        for k, idx in enumerate(scratch_idxs):
            off_str = "" if k == 0 else f" + 0x{k * 32:X}"
            lines.append(f"vmovups [rsp{off_str}], ymm{idx}")

        lines.append(f"{mul_ins} {sc1}, {op_a}, {op_b}")

        if fma_op == "fmadd":
            if suffix in ("ss", "sd"):
                if order == "231":
                    lines.append(f"{add_ins} {dst}, {dst}, {sc1}")
                else:
                    lines.append(f"{add_ins} {sc1}, {sc1}, {op_c}")
                    lines.append(f"{mov_scalar_ins} {dst}, {dst}, {sc1}")
            else:
                lines.append(f"{add_ins} {dst}, {sc1}, {op_c}")
        elif fma_op == "fmsub":
            if suffix in ("ss", "sd"):
                lines.append(f"{sub_ins} {sc1}, {sc1}, {op_c}")
                lines.append(f"{mov_scalar_ins} {dst}, {dst}, {sc1}")
            else:
                lines.append(f"{sub_ins} {dst}, {sc1}, {op_c}")
        elif fma_op in ("fnmadd", "fnmsub"):
            sc2 = f"{vprefix}{scratch_idxs[1]}"
            sc2_xmm = f"xmm{scratch_idxs[1]}"
            lines.append(f"vpcmpeqd {sc2_xmm}, {sc2_xmm}, {sc2_xmm}")
            if suffix in ("ss", "ps"):
                lines.append(f"vpslld {sc2_xmm}, {sc2_xmm}, 0x1F")
            else:
                lines.append(f"vpsllq {sc2_xmm}, {sc2_xmm}, 0x3F")
            if is_ymm:
                lines.append(f"vinsertf128 {sc2}, {sc2}, {sc2_xmm}, 1")
            lines.append(f"{xor_ins} {sc1}, {sc1}, {sc2}")
            comb_ins = add_ins if fma_op == "fnmadd" else sub_ins
            if suffix in ("ss", "sd"):
                lines.append(f"{comb_ins} {sc1}, {sc1}, {op_c}")
                lines.append(f"{mov_scalar_ins} {dst}, {dst}, {sc1}")
            else:
                lines.append(f"{comb_ins} {dst}, {sc1}, {op_c}")
        else:  # fmaddsub / fmsubadd
            sc2 = f"{vprefix}{scratch_idxs[1]}"
            sc2_xmm = f"xmm{scratch_idxs[1]}"
            sc3 = f"{vprefix}{scratch_idxs[2]}"
            sc3_xmm = f"xmm{scratch_idxs[2]}"
            lines.append(f"vpcmpeqd {sc2_xmm}, {sc2_xmm}, {sc2_xmm}")
            lines.append(f"vpxor {sc3_xmm}, {sc3_xmm}, {sc3_xmm}")
            if suffix == "ps":
                lines.append(f"vpslld {sc2_xmm}, {sc2_xmm}, 0x1F")
                imm_mask = 0x5 if fma_op == "fmaddsub" else 0xA
                lines.append(f"vblendps {sc2_xmm}, {sc3_xmm}, {sc2_xmm}, 0x{imm_mask:X}")
            else:
                lines.append(f"vpsllq {sc2_xmm}, {sc2_xmm}, 0x3F")
                imm_mask = 0x1 if fma_op == "fmaddsub" else 0x2
                lines.append(f"vblendpd {sc2_xmm}, {sc3_xmm}, {sc2_xmm}, 0x{imm_mask:X}")
            if is_ymm:
                lines.append(f"vinsertf128 {sc2}, {sc2}, {sc2_xmm}, 1")
            if ops[2].type == X86_OP_MEM and order == "213":
                lines.append(f"vmovups {sc3}, {op_c}")
                lines.append(f"{xor_ins} {sc2}, {sc3}, {sc2}")
            else:
                lines.append(f"{xor_ins} {sc2}, {op_c}, {sc2}")
            lines.append(f"{add_ins} {dst}, {sc1}, {sc2}")

        for k in range(len(scratch_idxs) - 1, -1, -1):
            idx = scratch_idxs[k]
            off_str = "" if k == 0 else f" + 0x{k * 32:X}"
            lines.append(f"vmovups ymm{idx}, [rsp{off_str}]")
        lines.append(f"lea rsp, [rsp + 0x{stack_bytes:X}]")
        return emit(lines)

    raise PatchError(f"No code generator for {mnemonic.upper()}")


def emit_tail_insn(md, ks, t_ins, t_va: int, cur_stub_va: int,
                   X86_OP_REG: int, X86_OP_IMM: int, X86_OP_MEM: int,
                   is_last: bool, pe: PEImage | None = None,
                   as_head: bool = False) -> bytes:
    from capstone import (
        CS_GRP_JUMP, CS_GRP_CALL, CS_GRP_RET, CS_GRP_IRET, CS_GRP_INT, CS_GRP_PRIVILEGE,
    )
    mnem = t_ins.mnemonic.lower()
    base_mnem = mnem.split()[-1] if mnem else ""
    if _is_native_avx1_site(md, t_ins, X86_OP_REG):
        pass
    elif mnem in SUPPORTED:
        return build_stub(md, ks, t_ins, t_va, cur_stub_va,
                          X86_OP_REG, X86_OP_IMM, X86_OP_MEM, allow_short=True)
    elif mnem in BMI2_ALL or base_mnem in BMI2_ALL:
        raise PatchError(f"Unsupported trailing instruction {mnem.upper()}")

    if t_ins.group(CS_GRP_RET) and is_last and base_mnem in {"ret", "retn"}:
        return bytes(t_ins.bytes)

    if any(t_ins.group(g) for g in (CS_GRP_CALL, CS_GRP_RET, CS_GRP_IRET, CS_GRP_INT, CS_GRP_PRIVILEGE)):
        raise PatchError(f"Cannot steal control-flow/system trailing instruction {mnem.upper()}")

    unsafe_prefixes = ("ret", "call", "int", "iret", "sys", "ud", "hlt", "loop", "xbegin", "xend", "xabort")
    if mnem.startswith(unsafe_prefixes) or base_mnem.startswith(unsafe_prefixes):
        raise PatchError(f"Cannot steal control-flow/system trailing instruction {mnem.upper()}")

    if t_ins.group(CS_GRP_JUMP) or base_mnem == "jmp" or base_mnem.startswith("j"):
        # A conditional branch used as a stolen HEAD falls through into the emulated site, so it is safe mid-stub.
        if not is_last and not (as_head and base_mnem != "jmp"):
            raise PatchError(f"Branch trailing instruction {mnem.upper()} must be last")
        if base_mnem in {"jcxz", "jecxz", "jrcxz"}:
            raise PatchError(f"Short-only branch {mnem.upper()} cannot be relocated")
        if len(t_ins.operands) != 1 or t_ins.operands[0].type != X86_OP_IMM:
            raise PatchError(f"Indirect branch {mnem.upper()} cannot be stolen")
        target_va = int(t_ins.operands[0].imm) & 0xFFFFFFFFFFFFFFFF
        if pe is not None and _rva_in_avx2fx(pe, target_va - pe.image_base):
            raise PatchError("Trailing instruction is an existing .avx2fx detour")
        if base_mnem == "jmp":
            return rel32_jump(cur_stub_va, target_va)
        disp = target_va - (cur_stub_va + 6)
        if not -(1 << 31) <= disp < (1 << 31):
            raise PatchError(f"Stolen tail branch {mnem.upper()} out of rel32 range")
        far_addr = (target_va - 0x10000) if target_va >= 0x10000 else (target_va + 0x10000)
        near_bytes = assemble(ks, f"{base_mnem} 0x{target_va:X}", far_addr)
        if len(near_bytes) != 6:
            raise PatchError(f"Unexpected near branch size ({len(near_bytes)}B) for {mnem.upper()}")
        return near_bytes[:2] + struct.pack("<i", disp)

    rip_op = next(
        (op for op in t_ins.operands if op.type == X86_OP_MEM and op.mem.base and md.reg_name(op.mem.base).lower() == "rip"),
        None,
    )
    if rip_op is not None:
        if rip_op.mem.segment or rip_op.mem.index:
            raise PatchError("Cannot relocate segment/indexed RIP-relative trailing instruction")
        mem_target = (t_va + t_ins.size + rip_op.mem.disp) & 0xFFFFFFFFFFFFFFFF
        est_len = t_ins.size
        for _ in range(3):
            new_disp = mem_target - (cur_stub_va + est_len)
            if not -(1 << 31) <= new_disp < (1 << 31):
                raise PatchError("Stolen tail RIP displacement out of rel32 range")
            disp_expr = f"[rip + 0x{new_disp:X}]" if new_disp >= 0 else f"[rip - 0x{abs(new_disp):X}]"
            patched_op_str = re.sub(
                r"\[rip(?:\s*[+-]\s*0x[0-9a-fA-F]+|\s*[+-]\s*\d+)?\]",
                disp_expr, t_ins.op_str, count=1,
            )
            encoded = assemble(ks, f"{t_ins.mnemonic} {patched_op_str}", cur_stub_va)
            if len(encoded) == est_len:
                return encoded
            est_len = len(encoded)
        raise PatchError("Stolen tail RIP relocation did not converge")

    return bytes(t_ins.bytes)


def generate_plan_body(p: dict, md, ks, site_va: int, target_va: int,
                       X86_OP_REG: int, X86_OP_IMM: int, X86_OP_MEM: int,
                       pe: PEImage | None = None) -> bytes:
    """Generate assembly body for a single, coalesced, head-stolen, or tail-stolen patch plan."""
    if _OVERRIDES["active"]:
        _ov = _override_stub(ks, site_va, target_va)
        if _ov is not None:
            return _ov
    stolen_head = p.get("stolen_head") or []
    stolen_tail = p.get("stolen_tail") or []
    if len(p["cluster"]) == 1 and not stolen_head and not stolen_tail:
        return build_stub(md, ks, p["instruction"], site_va, target_va,
                          X86_OP_REG, X86_OP_IMM, X86_OP_MEM,
                          allow_short=bool(p.get("cave_rva") is not None))

    chunks = bytearray()
    cur_stub_va = target_va
    for h_ins in stolen_head:
        h_bytes = emit_tail_insn(
            md, ks, h_ins, h_ins.address, cur_stub_va,
            X86_OP_REG, X86_OP_IMM, X86_OP_MEM, is_last=False, pe=pe, as_head=True,
        )
        chunks.extend(h_bytes)
        cur_stub_va += len(h_bytes)

    for item in p["cluster"]:
        sub_ins = item["instruction"]
        sub_site_va = site_va + (item["hotspot"].rva - p["hotspot"].rva)
        sub_bytes = build_stub(md, ks, sub_ins, sub_site_va, cur_stub_va,
                               X86_OP_REG, X86_OP_IMM, X86_OP_MEM, allow_short=True)
        chunks.extend(sub_bytes)
        cur_stub_va += len(sub_bytes)

    for idx, t_ins in enumerate(stolen_tail):
        t_bytes = emit_tail_insn(
            md, ks, t_ins, t_ins.address, cur_stub_va,
            X86_OP_REG, X86_OP_IMM, X86_OP_MEM, is_last=(idx == len(stolen_tail) - 1), pe=pe,
        )
        chunks.extend(t_bytes)
        cur_stub_va += len(t_bytes)
    return bytes(chunks)


def rel32_jump(source_va: int, target_va: int) -> bytes:
    disp = target_va - (source_va + 5)
    if not -(1 << 31) <= disp < (1 << 31):
        raise PatchError(f"JMP rel32 out of range: 0x{source_va:X} -> 0x{target_va:X}")
    return b"\xE9" + struct.pack("<i", disp)


def collect_rel32_targets(pe: PEImage, md=None, pdata_funcs: list[tuple[int, int]] | None = None,
                          needed_targets: list[tuple[int, int]] | None = None,
                          fn_cache: "FnCache | None" = None) -> set[int]:
    """needed_targets is a list of (lo, hi) RVA intervals; only branch targets inside them are kept."""
    try:
        import numpy as np
    except ImportError:
        np = None
    starts: list[int] = []
    ends: list[int] = []
    ivs = needed_targets is not None
    if ivs:
        merged: list[list[int]] = []
        for a, b in sorted(needed_targets):
            if merged and a <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], b)
            else:
                merged.append([a, b])
        if not merged:
            return set()
        starts = [a for a, _ in merged]
        ends = [b for _, b in merged]
    fn_cache = fn_cache or FnCache(pe, pdata_funcs or [])
    targets: set[int] = set()
    exec_secs = [s for s in pe.sections if (s["characteristics"] & IMAGE_SCN_MEM_EXECUTE) and s["raw_size"]]
    for sec in exec_secs:
        sec_bytes = bytes(pe.data[sec["raw_ptr"]:sec["raw_ptr"] + sec["raw_size"]])
        base_rva = sec["virtual_address"]
        limit = len(sec_bytes)
        for ins_len, dpos in ((5, 1), (6, 2)):
            positions: list[int] = []
            tl: list[int] = []
            if np is not None:
                arr = np.frombuffer(sec_bytes, dtype=np.uint8)
                if ins_len == 5:
                    cand = np.flatnonzero((arr == 0xE8) | (arr == 0xE9))
                else:
                    cand = np.flatnonzero((arr[:-1] == 0x0F) & (arr[1:] >= 0x80) & (arr[1:] <= 0x8F))
                cand = cand[cand + ins_len <= limit]
                if cand.size == 0:
                    continue
                raw = (arr[cand + dpos].astype(np.uint32)
                       | (arr[cand + dpos + 1].astype(np.uint32) << 8)
                       | (arr[cand + dpos + 2].astype(np.uint32) << 16)
                       | (arr[cand + dpos + 3].astype(np.uint32) << 24))
                disp = raw.view(np.int32).astype(np.int64)
                tgt = cand.astype(np.int64) + (base_rva + ins_len) + disp
                mask = (tgt >= 0) & (tgt < pe.size_of_image)
                if ivs:
                    sa = np.array(starts, dtype=np.int64)
                    ea = np.array(ends, dtype=np.int64)
                    k = np.searchsorted(sa, tgt, side="right") - 1
                    mask &= (k >= 0) & (tgt < ea[np.maximum(k, 0)])
                positions = cand[mask].tolist()
                tl = tgt[mask].tolist()
            else:
                pat = rb"[\xe8\xe9]" if ins_len == 5 else rb"\x0f[\x80-\x8f]"
                for m in re.finditer(pat, sec_bytes):
                    pos = m.start()
                    if pos + ins_len > limit:
                        continue
                    t = base_rva + pos + ins_len + struct.unpack_from("<i", sec_bytes, pos + dpos)[0]
                    if not (0 <= t < pe.size_of_image):
                        continue
                    if ivs:
                        k = bisect.bisect_right(starts, t) - 1
                        if k < 0 or t >= ends[k]:
                            continue
                    positions.append(pos)
                    tl.append(t)
            prog = Progress(f"branches {sec['name']}/{ins_len}", len(positions))
            for n, (pos, t) in enumerate(zip(positions, tl)):
                prog.update(n)
                if fn_cache.is_real_branch(sec_bytes, base_rva, pos, ins_len, md):
                    targets.add(t)
            prog.done()
    return targets


def _collect_rel32_targets_old(pe: PEImage, md=None, pdata_funcs: list[tuple[int, int]] | None = None,
                               needed_targets: set[int] | None = None) -> set[int]:
    from capstone import CS_GRP_CALL, CS_GRP_JUMP
    targets: set[int] = set()

    def _is_real_branch_at(sec_bytes: bytes, base_rva: int, pos: int, ins_len: int) -> bool:
        if md is None:
            return True
        src_rva = base_rva + pos
        fn_range = _pdata_contains(pdata_funcs or [], src_rva)
        if fn_range is not None:
            fn_b, fn_e = fn_range
            try:
                fn_off, _ = pe.rva_to_offset(fn_b, min(fn_e, src_rva + ins_len) - fn_b)
                for ins in md.disasm(bytes(pe.data[fn_off:fn_off + (min(fn_e, src_rva + ins_len) - fn_b)]),
                                     pe.image_base + fn_b):
                    if (ins.address - pe.image_base) == src_rva:
                        return ins.size == ins_len and (ins.group(CS_GRP_CALL) or ins.group(CS_GRP_JUMP))
                return False
            except PatchError:
                pass
        decoded = list(md.disasm(sec_bytes[pos:pos + ins_len], pe.image_base + src_rva, count=1))
        if not decoded or decoded[0].size != ins_len:
            return False
        if not (decoded[0].group(CS_GRP_CALL) or decoded[0].group(CS_GRP_JUMP)):
            return False
        win_start = max(0, pos - 32)
        src_va = pe.image_base + src_rva
        for back in range(win_start, pos):
            stream = list(md.disasm(sec_bytes[back:pos], base_rva + back + pe.image_base))
            if len(stream) >= 2 and (stream[-1].address + stream[-1].size) == src_va:
                return True
        return False

    for sec in pe.sections:
        if not (sec["characteristics"] & IMAGE_SCN_MEM_EXECUTE) or not sec["raw_size"]:
            continue
        sec_bytes = bytes(pe.data[sec["raw_ptr"]:sec["raw_ptr"] + sec["raw_size"]])
        base_rva = sec["virtual_address"]
        limit = len(sec_bytes)
        for m in re.finditer(rb"[\xe8\xe9]", sec_bytes):
            pos = m.start()
            if pos + 5 <= limit:
                disp = struct.unpack_from("<i", sec_bytes, pos + 1)[0]
                target = base_rva + pos + 5 + disp
                if (needed_targets is None or target in needed_targets) and 0 <= target < pe.size_of_image:
                    if _is_real_branch_at(sec_bytes, base_rva, pos, 5):
                        targets.add(target)
        for m in re.finditer(rb"\x0f[\x80-\x8f]", sec_bytes):
            pos = m.start()
            if pos + 6 <= limit:
                disp = struct.unpack_from("<i", sec_bytes, pos + 2)[0]
                target = base_rva + pos + 6 + disp
                if (needed_targets is None or target in needed_targets) and 0 <= target < pe.size_of_image:
                    if _is_real_branch_at(sec_bytes, base_rva, pos, 6):
                        targets.add(target)
    return targets


def collect_table_targets(pe: PEImage, needed_targets: list[tuple[int, int]]) -> set[int]:
    """RVAs inside `needed_targets` that are referenced from data (jump tables: 32-bit RVAs, 64-bit VAs)."""
    import numpy as np
    merged: list[list[int]] = []
    for a, b in sorted(needed_targets):
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    if not merged:
        return set()
    sa = np.array([a for a, _ in merged], dtype=np.int64)
    ea = np.array([b for _, b in merged], dtype=np.int64)
    targets: set[int] = set()
    CH = 1 << 24
    for sec in pe.sections:
        if (sec["characteristics"] & IMAGE_SCN_MEM_EXECUTE) or not sec["raw_size"]:
            continue
        for width, dt, bias in ((4, "<u4", 0), (8, "<u8", pe.image_base)):
            n = sec["raw_size"] // width
            if not n:
                continue
            arr = np.frombuffer(pe.data, dtype=dt, count=n, offset=sec["raw_ptr"])
            step = CH // width
            for st in range(0, n, step):
                vals = arr[st:st + step].astype(np.int64) - bias
                k = np.searchsorted(sa, vals, side="right") - 1
                hit = (k >= 0) & (vals < ea[np.maximum(k, 0)])
                if hit.any():
                    targets.update(vals[hit].tolist())
            del arr
    return targets


def _is_native_avx1_site(md, ins, X86_OP_REG: int) -> bool:
    mnem = ins.mnemonic.lower()
    if mnem in {"vbroadcastss", "vbroadcastsd"}:
        return len(ins.operands) == 2 and ins.operands[1].type != X86_OP_REG
    if mnem in {"vpxor", "vpor", "vpand", "vpandn", "vpblendd", "vpblendw", "vpalignr",
                "vpshufb", "vpshufhw", "vpshuflw", "vpshufd", "vpcmpgtq", "vpcmpeqq", "vpcmpgtb", "vpcmpgtw", "vpcmpgtd",
                "vpcmpeqb", "vpcmpeqw", "vpcmpeqd", "vpsrlw", "vpsrld", "vpsrlq",
                "vpsllw", "vpslld", "vpsllq", "vpsraw", "vpsrad",
                "vpmovsxbw", "vpmovzxbw", "vpmovsxwd", "vpmovzxwd", "vpmovsxdq", "vpmovzxdq",
                "vpmovsxbd", "vpmovzxbd", "vpmovsxwq", "vpmovzxwq", "vpmovsxbq", "vpmovzxbq",
                "vpaddb", "vpaddw", "vpaddd", "vpaddq", "vpsubb", "vpsubw", "vpsubd", "vpsubq",
                "vpaddsb", "vpaddsw", "vpaddusb", "vpaddusw", "vpsubsb", "vpsubsw", "vpsubusb", "vpsubusw",
                "vpminsb", "vpminsw", "vpminsd", "vpminub", "vpminuw", "vpminud",
                "vpmaxsb", "vpmaxsw", "vpmaxsd", "vpmaxub", "vpmaxuw", "vpmaxud",
                "vpmulld", "vpmullw", "vpmulhw", "vpmulhuw", "vpmuludq", "vpmuldq", "vpmulhrsw",
                "vpmaddwd", "vpmaddubsw", "vpavgb", "vpavgw",
                "vpsignb", "vpsignw", "vpsignd",
                "vphaddw", "vphaddd", "vphaddsw", "vphsubw", "vphsubd", "vphsubsw",
                "vpsadbw", "vpunpckhbw", "vpunpcklbw", "vpunpckhwd", "vpunpcklwd",
                "vpunpckhdq", "vpunpckldq", "vpunpckhqdq", "vpunpcklqdq",
                "vpackuswb", "vpackusdw", "vpacksswb", "vpackssdw"}:
        if mnem == "vpblendd":
            return False
        return not any(
            op.type == X86_OP_REG and md.reg_name(op.reg).lower().startswith("ymm")
            for op in ins.operands
        )
    return False


_FLAG_BITS: list[tuple[int, int]] | None = None
_LIVE_STOP = {"pushf", "pushfq", "pushfw", "popf", "popfq", "popfw", "lahf", "sahf", "cmc", "syscall", "sysenter",
              "int", "int1", "int3", "into", "ud0", "ud1", "ud2", "hlt", "xbegin", "xend", "xabort",
              "cpuid", "xgetbv", "xsetbv", "rdtsc", "rdtscp", "rdpmc", "emms", "vzeroupper", "vzeroall",
              "xsave", "xsavec", "xsaveopt", "xsaves", "xrstor", "xrstors", "fxsave", "fxrstor",
              "xsave64", "xsavec64", "xsaveopt64", "xrstor64", "fxsave64", "fxrstor64", "ldmxcsr", "vldmxcsr"}
_SHIFT_ROT = {"shl", "sal", "shr", "sar", "rol", "ror", "rcl", "rcr", "shld", "shrd"}
_ZERO_IDIOMS = {"xor", "sub", "vxorps", "vxorpd", "vpxor", "vpsubb", "vpsubw", "vpsubd", "vpsubq",
                "vpcmpeqb", "vpcmpeqw", "vpcmpeqd", "vpcmpeqq", "vpandn"}
_GPR64 = ("rax", "rcx", "rdx", "rbx", "rsi", "rdi", "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15")
_GPR32_NAMES = {"eax": "rax", "ecx": "rcx", "edx": "rdx", "ebx": "rbx", "esi": "rsi", "edi": "rdi"}


def _flag_bits() -> list[tuple[int, int]]:
    """(read_mask, write_mask) for CF PF AF ZF SF OF, resolved from the installed Capstone."""
    global _FLAG_BITS
    if _FLAG_BITS is None:
        try:
            from capstone import x86_const as xc
        except Exception:
            xc = None
        bits = []
        for fl in ("CF", "PF", "AF", "ZF", "SF", "OF"):
            rd = wr = 0
            if xc is not None:
                for pre in ("TEST", "PRIOR"):
                    rd |= getattr(xc, f"X86_EFLAGS_{pre}_{fl}", 0)
                for pre in ("MODIFY", "RESET", "SET", "UNDEFINED"):
                    wr |= getattr(xc, f"X86_EFLAGS_{pre}_{fl}", 0)
            bits.append((rd, wr))
        _FLAG_BITS = bits
    return _FLAG_BITS


def _gpr_full_write(name: str) -> str | None:
    """Canonical GPR when `name` is a 32/64-bit register (a write to it replaces the whole 64-bit register)."""
    if name in _GPR64:
        return name
    if name in _GPR32_NAMES:
        return _GPR32_NAMES[name]
    m = re.fullmatch(r"(r(?:8|9|1[0-5]))d", name)
    return m.group(1) if m else None


def reg8_alias(name: str) -> str:
    aliases = {"rax": "al", "rbx": "bl", "rcx": "cl", "rdx": "dl", "rsi": "sil", "rdi": "dil", "rbp": "bpl"}
    if name in aliases:
        return aliases[name]
    m = re.fullmatch(r"r(8|9|1[0-5])", name)
    if m:
        return f"r{m.group(1)}b"
    raise PatchError(f"Cannot determine 8-bit alias for register {name}")


def analyze_liveness(pe: PEImage, md, rva: int, limit: int = 24) -> tuple[bool, frozenset, tuple]:
    """Straight-line forward scan after `rva`. A resource is reported dead only when it is completely overwritten
    before anything can read it. Control flow, prefixes, x87, unknown instructions or missing Capstone data end the
    scan, and everything not yet proven dead stays live.  Returns (flags_dead, dead GPRs, dead vector indices)."""
    flags_dead = False
    g_open, g_dead = set(_GPR64), set()
    v_open, v_dead = set(range(16)), []
    try:
        from capstone import CS_GRP_JUMP, CS_GRP_CALL, CS_GRP_RET, CS_GRP_IRET, CS_GRP_INT, CS_GRP_PRIVILEGE
        from capstone.x86_const import X86_OP_REG, X86_OP_IMM
        bits = _flag_bits()
        f_pending = set(range(len(bits))) if any(r or w for r, w in bits) else set()
        f_open = bool(f_pending)
        off, sec = pe.rva_to_offset(rva, 1)
        avail = min(192, sec["raw_ptr"] + sec["raw_size"] - off)
        if avail <= 0:
            return False, frozenset(), ()
        for n, ins in enumerate(md.disasm(bytes(pe.data[off:off + avail]), pe.image_base + rva)):
            if n >= limit or not (g_open or v_open or f_open):
                break
            mn = ins.mnemonic.lower()
            base = mn.split()[-1]
            if (mn != base or base in _LIVE_STOP or base.startswith("f")
                    or any(ins.group(g) for g in (CS_GRP_JUMP, CS_GRP_CALL, CS_GRP_RET,
                                                  CS_GRP_IRET, CS_GRP_INT, CS_GRP_PRIVILEGE))):
                break
            iops = ins.operands
            zr: set[str] = set()
            if (base in _ZERO_IDIOMS and len(iops) >= 2 and all(o.type == X86_OP_REG for o in iops)
                    and len({o.reg for o in iops}) == 1):
                zn = md.reg_name(iops[0].reg).lower()
                if zn.startswith(("xmm", "ymm")):
                    if ins.bytes[0] in (0xC4, 0xC5):
                        zr = {zn}
                elif _gpr_full_write(zn):
                    zr = {zn}
            if f_open:
                ef = getattr(ins, "eflags", None)
                if (ef is None or base.startswith(("cmov", "set", "adc", "sbb", "rcl", "rcr", "adox"))
                        or any(ef & bits[i][0] for i in f_pending)):
                    f_open = False
                else:
                    skip = False
                    if base in _SHIFT_ROT and len(iops) >= 2:
                        cnt = iops[-1]  # a CL count may be zero: flags then stay untouched
                        skip = (cnt.type != X86_OP_IMM
                                or (int(cnt.imm) & (0x3F if iops[0].size == 8 else 0x1F)) == 0)
                    if not skip:
                        f_pending -= {i for i in f_pending if ef & bits[i][1]}
                        if not f_pending:
                            f_open, flags_dead = False, True
            rd, wr = ins.regs_access()
            rn = {md.reg_name(r).lower() for r in rd} - zr
            wn = {md.reg_name(r).lower() for r in wr}
            gr = {canonical_gpr(x) for x in rn}
            gw_full = {c for c in (_gpr_full_write(x) for x in wn) if c}
            gw_part = {canonical_gpr(x) for x in wn if _gpr_full_write(x) is None}
            vr = {int(x[3:]) for x in rn if x.startswith(("xmm", "ymm", "zmm")) and x[3:].isdigit()}
            vw = {int(x[3:]) for x in wn if x.startswith(("xmm", "ymm", "zmm")) and x[3:].isdigit()}
            vex = ins.bytes[0] in (0xC4, 0xC5)  # VEX writes zero the whole YMM; legacy SSE writes do not
            for g in list(g_open):
                if g in gr or g in gw_part:
                    g_open.discard(g)
                elif g in gw_full:
                    g_open.discard(g)
                    g_dead.add(g)
            for v in list(v_open):
                if v in vr or (v in vw and not vex):
                    v_open.discard(v)
                elif v in vw:
                    v_open.discard(v)
                    v_dead.append(v)
    except Exception:
        pass  # whatever was proven before the failure is still valid
    return flags_dead, frozenset(g_dead), tuple(v_dead)


def discover_pdata_hotspots(pe: PEImage, md, existing_rvas: set[int], X86_OP_REG: int,
                            ranges: list[tuple[int, int]] | None = None,
                            module_name: str = "MAIN") -> list[Hotspot]:
    if pe.num_dirs <= 3 or pe.opt_size < 112 + 4 * 8:
        return []
    exc_rva = pe._u32(pe.data_dirs_off + 3 * 8)
    exc_size = pe._u32(pe.data_dirs_off + 3 * 8 + 4)
    if not exc_rva or exc_size < 12:
        return []
    try:
        exc_off, _ = pe.rva_to_offset(exc_rva, exc_size)
    except PatchError:
        return []

    found: list[Hotspot] = []
    seen = set(existing_rvas)
    count = exc_size // 12
    fast_md = make_fast_md()
    prog = Progress("scan .pdata", count)
    for idx in range(count):
        prog.update(idx, extra=f"| {len(found)} sites")
        begin_rva, end_rva, _unwind = struct.unpack_from("<III", pe.data, exc_off + idx * 12)
        if end_rva <= begin_rva or end_rva - begin_rva > 0x100000:
            continue
        if ranges is not None and not any(lo <= begin_rva and end_rva <= hi for lo, hi in ranges):
            continue
        try:
            func_off, sec = pe.rva_to_offset(begin_rva, end_rva - begin_rva)
        except PatchError:
            continue
        if not (sec["characteristics"] & IMAGE_SCN_MEM_EXECUTE):
            continue
        func_bytes = bytes(pe.data[func_off:func_off + (end_rva - begin_rva)])
        if not _SCAN_PREFILTER.search(func_bytes):
            continue
        expected_va = pe.image_base + begin_rva
        end_pos = 0
        cands = []
        for addr, size, mn, _ops in fast_md.disasm_lite(func_bytes, expected_va):
            end_pos = addr + size - expected_va
            if mn in SUPPORTED:
                cands.append((addr, size, mn))
        if end_pos != (end_rva - begin_rva):
            continue
        for addr, size, mnem in cands:
            rva = addr - pe.image_base
            if rva in seen:
                continue
            pos = addr - expected_va
            raw = func_bytes[pos:pos + size]
            ins = next(md.disasm(raw, addr, count=1), None)  # detail decode only for candidates
            if ins is None or ins.size != size or _is_native_avx1_site(md, ins, X86_OP_REG):
                continue
            seen.add(rva)
            found.append(Hotspot(rva, addr, 0, "SCAN_PDATA", mnem, size, bytes(raw), module=module_name))
    prog.done()
    return found


def _pdata_ranges(pe: PEImage) -> list[tuple[int, int]]:
    if pe.num_dirs <= 3 or pe.opt_size < 112 + 4 * 8:
        return []
    exc_rva = pe._u32(pe.data_dirs_off + 3 * 8)
    exc_size = pe._u32(pe.data_dirs_off + 3 * 8 + 4)
    if not exc_rva or exc_size < 12:
        return []
    try:
        exc_off, _ = pe.rva_to_offset(exc_rva, exc_size)
    except PatchError:
        return []
    ranges = []
    for idx in range(exc_size // 12):
        begin_rva, end_rva, _unwind = struct.unpack_from("<III", pe.data, exc_off + idx * 12)
        if end_rva > begin_rva:
            ranges.append((begin_rva, end_rva))
    ranges.sort()
    return ranges


def _pdata_contains(pdata: list[tuple[int, int]], rva: int) -> tuple[int, int] | None:
    import bisect
    if not pdata:
        return None
    idx = bisect.bisect_right(pdata, (rva, 0xFFFFFFFF)) - 1
    if idx >= 0:
        b, e = pdata[idx]
        if b <= rva < e:
            return b, e
    return None


def _exec_gaps(pe: PEImage, pdata: list[tuple[int, int]], skip_name: str) -> list[tuple[int, int]]:
    """Executable RVA ranges NOT covered by any .pdata RUNTIME_FUNCTION (leaf functions, packer code...)."""
    covered: list[tuple[int, int]] = []
    for b, e in sorted(pdata):
        if covered and b <= covered[-1][1]:
            covered[-1] = (covered[-1][0], max(covered[-1][1], e))
        else:
            covered.append((b, e))
    gaps: list[tuple[int, int]] = []
    for sec in pe.sections:
        if not (sec["characteristics"] & IMAGE_SCN_MEM_EXECUTE) or not sec["raw_size"] or sec["name"] == skip_name:
            continue
        lo = sec["virtual_address"]
        hi = lo + (min(sec["raw_size"], sec["virtual_size"]) if sec["virtual_size"] else sec["raw_size"])
        k = max(0, bisect.bisect_left(covered, (lo, 0)) - 1)
        cur = lo
        while k < len(covered) and covered[k][0] < hi:
            b, e = covered[k]
            if e > cur:
                if b > cur:
                    gaps.append((cur, min(b, hi)))
                cur = max(cur, e)
            k += 1
        if cur < hi:
            gaps.append((cur, hi))
    return gaps


def discover_gap_hotspots(pe: PEImage, md, existing_rvas: set[int], X86_OP_REG: int,
                          gaps: list[tuple[int, int]], min_run: int = 4, chunk: int = 0x10000,
                          module_name: str = "MAIN") -> list[Hotspot]:
    """Linear sweep (with resync on undecodable bytes) over executable ranges that .pdata does not describe.
    A site is accepted only after `min_run` clean instructions before it and 3 clean ones after it."""
    fast = make_fast_md()
    bad = {"in", "out", "insb", "insw", "insd", "outsb", "outsw", "outsd",
           "hlt", "cli", "sti", "sldt", "str", "lldt", "ltr", "verr", "verw",
           "arpl", "int", "into", "icebp", "ud2", "ud0", "ud1"}
    seen = set(existing_rvas)
    found: list[Hotspot] = []
    total = sum(b - a for a, b in gaps)
    prog = Progress("scan gaps", total)
    done = 0
    for lo, hi in gaps:
        try:
            off, _ = pe.rva_to_offset(lo, hi - lo)
        except PatchError:
            done += hi - lo
            continue
        data = bytes(pe.data[off:off + (hi - lo)])
        n = len(data)
        if not _SCAN_PREFILTER.search(data):
            done += n
            continue
        pos, run = 0, 0
        while pos < n:
            prog.update(done + pos, extra=f"| {len(found)} sites")
            win = data[pos:pos + chunk]
            last_end = 0
            for addr, size, mn, ops_s in fast.disasm_lite(win, pe.image_base + lo + pos):
                p = addr - pe.image_base - lo
                last_end = p + size - pos
                if mn in bad or (mn == "add" and ops_s == "byte ptr [rax], al"):
                    run = 0
                    continue
                run += 1
                if mn not in SUPPORTED or run <= min_run:
                    continue
                rva = lo + p
                if rva in seen:
                    continue
                raw = data[p:p + size]
                ins = next(md.disasm(raw, addr, count=1), None)
                if ins is None or ins.size != size or _is_native_avx1_site(md, ins, X86_OP_REG):
                    continue
                fwd = list(fast.disasm_lite(data[p + size:p + size + 48], addr + size))
                if len(fwd) < 3 or any(f[2] in bad for f in fwd[:6]):
                    continue
                seen.add(rva)
                found.append(Hotspot(rva, addr, 0, "SCAN_LINEAR", mn, size, bytes(raw), module=module_name))
            if last_end == 0:
                pos += 1
                run = 0
            elif last_end >= len(win) - 15 or pos + last_end >= n:
                pos += last_end
            else:
                pos += last_end + 1
                run = 0
        done += n
    prog.done()
    return found


def discover_matching_hotspots(pe: PEImage, md, templates: list[Hotspot], existing_rvas: set[int],
                               module_name: str = "MAIN") -> list[Hotspot]:
    unique_patterns: dict[bytes, tuple[str, int]] = {}
    for h in templates:
        if h.mnemonic in SUPPORTED:
            unique_patterns.setdefault(h.raw_bytes, (h.mnemonic, h.length))
    if not unique_patterns:
        return []

    pdata = _pdata_ranges(pe)
    found: list[Hotspot] = []
    seen = set(existing_rvas)
    bad_ctx_mnems = {"in", "out", "insb", "insw", "insd", "outsb", "outsw", "outsd",
                     "hlt", "cli", "sti", "sldt", "str", "lldt", "ltr", "verr", "verw",
                     "arpl", "int", "into", "icebp", "ud2", "ud0", "ud1"}

    for sec in pe.sections:
        if not (sec["characteristics"] & IMAGE_SCN_MEM_EXECUTE) or not sec["raw_size"]:
            continue
        if sec["name"] == SECTION_NAME.decode("ascii"):
            continue
        sec_off = sec["raw_ptr"]
        sec_bytes = bytes(pe.data[sec_off:sec_off + sec["raw_size"]])
        base_rva = sec["virtual_address"]
        limit = len(sec_bytes)

        for pattern, (exp_mnem, exp_len) in unique_patterns.items():
            pos = 0
            while True:
                pos = sec_bytes.find(pattern, pos)
                if pos < 0:
                    break
                cand_rva = base_rva + pos
                pos += 1
                if cand_rva in seen or pos - 1 + exp_len > limit:
                    continue
                cand_va = pe.image_base + cand_rva
                fwd = list(md.disasm(sec_bytes[pos - 1:min(limit, pos - 1 + 64)], cand_va, count=5))
                if not fwd or fwd[0].mnemonic.lower() != exp_mnem or fwd[0].size != exp_len:
                    continue
                if len(fwd) < 3 or any(ins.mnemonic.lower() in bad_ctx_mnems for ins in fwd):
                    continue

                fn_range = _pdata_contains(pdata, cand_rva)
                if fn_range is not None:
                    fn_begin, fn_end = fn_range
                    try:
                        fn_off, _ = pe.rva_to_offset(fn_begin, fn_end - fn_begin)
                        fn_stream = list(md.disasm(bytes(pe.data[fn_off:fn_off + (cand_rva - fn_begin)]),
                                                   pe.image_base + fn_begin))
                        if not fn_stream or (fn_stream[-1].address + fn_stream[-1].size) != cand_va:
                            continue
                    except PatchError:
                        continue
                else:
                    aligned_ok = False
                    win_start = max(0, (pos - 1) - 64)
                    for back in range(win_start, pos - 1):
                        if back > 0 and sec_bytes[back - 1] not in (0xCC, 0x90, 0xC3) and (pos - 1 - back) > 28:
                            continue
                        stream = list(md.disasm(sec_bytes[back:pos - 1], base_rva + back + pe.image_base))
                        if (len(stream) >= 4
                                and (stream[-1].address + stream[-1].size) == cand_va
                                and not any(ins.mnemonic.lower() in bad_ctx_mnems for ins in stream)):
                            aligned_ok = True
                            break
                    if not aligned_ok:
                        continue
                seen.add(cand_rva)
                found.append(Hotspot(cand_rva, cand_va, 0, "SCAN_MATCH", exp_mnem, exp_len, pattern, module=module_name))
    return found


def load_address_log_entries(log_path: Path) -> dict[tuple[str, int], tuple[Hotspot, str, str, str]]:
    entries: dict[tuple[str, int], tuple[Hotspot, str, str, str]] = {}
    with log_path.open("r", newline="", encoding="utf-8-sig") as f:
        first_line = f.readline()
    delimiter = "\t" if ("\t" in first_line and "," not in first_line) else ","
    with log_path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f, delimiter=delimiter)
        if not reader.fieldnames:
            return entries
        for row_num, raw_row in enumerate(reader, start=2):
            row = {k.strip(): (v.strip() if v else "") for k, v in raw_row.items() if k}
            mnemonic = (row.get("Mnemonic") or "").lower()
            if mnemonic not in BMI2_ALL:
                continue
            try:
                rva = parse_int(row.get("RVA"), f"RVA on log line {row_num}")
                length = parse_int(row.get("Length"), f"Length on log line {row_num}")
                raw_bytes = parse_hex_bytes(row.get("Bytes", ""))
                hits = parse_int(row.get("HitCount", "0"), f"HitCount on log line {row_num}")
                va = parse_int(row.get("VA"), f"VA on log line {row_num}") if row.get("VA") else 0
            except PatchError:
                continue
            if len(raw_bytes) < length:
                continue
            module = row.get("Module") or "MAIN"
            patch_type = row.get("PatchType") or "carried_over"
            status = row.get("Status") or "already_patched"
            reason = row.get("Reason") or ""
            h = Hotspot(rva, va, hits, (row.get("Handled") or "").strip(),
                        mnemonic, length, raw_bytes[:length], module, status, reason)
            entries[(module.lower(), rva)] = (h, patch_type, status, reason)
    return entries


def write_address_log(log_path: Path, image_base: int,
                      entries: dict[tuple[str, int], tuple[Hotspot, str, str, str]]) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "HitCount", "RVA", "VA", "Handled", "Mnemonic", "Length", "Bytes",
            "Module", "PatchType", "Status", "Reason",
        ])
        for key in sorted(entries, key=lambda k: (k[0] != "main", k[0], k[1])):
            h, patch_type, status, reason = entries[key]
            va = h.va if h.va else (image_base + h.rva)
            is_done = status in ("patched", "already_patched", "external patch done")
            handled_val = "PATCHED" if is_done else (h.handled if h.handled and h.handled != "PATCHED" else "UNPATCHED")
            writer.writerow([
                h.hits,
                f"0x{h.rva:X}",
                f"0x{va:X}",
                handled_val,
                h.mnemonic,
                h.length,
                h.raw_bytes.hex(" ").upper(),
                h.module or "MAIN",
                patch_type,
                status,
                reason,
            ])


def build_manual_patch_entries(pe: PEImage, md, ks, X86_OP_REG: int, X86_OP_IMM: int, X86_OP_MEM: int,
                               items: list[dict], pdata_funcs: list[tuple[int, int]],
                               fn_cache: FnCache) -> tuple[list[dict], str]:
    items = [
        it for it in items
        if it.get("reason") != "excluded by --exclude-range"
        and not str(it.get("reason", "")).startswith("already native AVX1")
    ]
    if not items:
        return [], ""

    try:
        import numpy as np
    except ImportError:
        np = None

    watch_intervals: list[tuple[int, int]] = []
    parsed: list[tuple[dict, int | None, object | None, int | None, dict | None]] = []
    for it in items:
        rva = int(it["rva"], 16) if "rva" in it else None
        ins = None
        off = None
        sec = None
        if rva is not None:
            try:
                off, sec = pe.rva_to_offset(rva, 1)
                avail = min(15, sec["raw_ptr"] + sec["raw_size"] - off)
                decoded = list(md.disasm(bytes(pe.data[off:off + avail]), pe.image_base + rva, count=1))
                if decoded:
                    ins = decoded[0]
                    if ins.size < 5:
                        watch_intervals.append((max(0, rva - 130), rva + 135))
                    else:
                        watch_intervals.append((max(0, rva - 32), rva + ins.size + 32))
            except PatchError:
                pass
        parsed.append((it, rva, ins, off, sec))

    merged_intervals: list[tuple[int, int]] = []
    for a, b in sorted(watch_intervals):
        if merged_intervals and a <= merged_intervals[-1][1]:
            merged_intervals[-1] = (merged_intervals[-1][0], max(merged_intervals[-1][1], b))
        else:
            merged_intervals.append((a, b))

    rel_srcs: dict[int, list[dict]] = {}
    seen_br: dict[int, set[int]] = {}

    def _add_branch(tgt: int, info: dict) -> None:
        src_rva = int(info["rva"], 16)
        s = seen_br.setdefault(tgt, set())
        if src_rva not in s:
            s.add(src_rva)
            rel_srcs.setdefault(tgt, []).append(info)

    if merged_intervals:
        starts = [a for a, _ in merged_intervals]
        ends = [b for _, b in merged_intervals]
        sa = np.array(starts, dtype=np.int64) if np is not None else None
        ea = np.array(ends, dtype=np.int64) if np is not None else None

        for sec in pe.sections:
            if not (sec["characteristics"] & IMAGE_SCN_MEM_EXECUTE) or not sec["raw_size"]:
                continue
            sb = bytes(pe.data[sec["raw_ptr"]:sec["raw_ptr"] + sec["raw_size"]])
            base_rva = sec["virtual_address"]
            limit = len(sb)
            for ins_len, dpos in ((5, 1), (6, 2)):
                if np is not None:
                    arr = np.frombuffer(sb, dtype=np.uint8)
                    if ins_len == 5:
                        cand = np.flatnonzero((arr == 0xE8) | (arr == 0xE9))
                    else:
                        cand = np.flatnonzero((arr[:-1] == 0x0F) & (arr[1:] >= 0x80) & (arr[1:] <= 0x8F))
                    cand = cand[cand + ins_len <= limit]
                    if cand.size == 0:
                        continue
                    raw = (arr[cand + dpos].astype(np.uint32)
                           | (arr[cand + dpos + 1].astype(np.uint32) << 8)
                           | (arr[cand + dpos + 2].astype(np.uint32) << 16)
                           | (arr[cand + dpos + 3].astype(np.uint32) << 24))
                    tgt = cand.astype(np.int64) + (base_rva + ins_len) + raw.view(np.int32).astype(np.int64)
                    k = np.searchsorted(sa, tgt, side="right") - 1
                    hit = (k >= 0) & (tgt < ea[np.maximum(k, 0)])
                    pairs = zip(cand[hit].tolist(), tgt[hit].tolist())
                else:
                    pat = rb"[\xe8\xe9]" if ins_len == 5 else rb"\x0f[\x80-\x8f]"
                    pairs = []
                    for m in re.finditer(pat, sb):
                        pos = m.start()
                        if pos + ins_len <= limit:
                            t = base_rva + pos + ins_len + struct.unpack_from("<i", sb, pos + dpos)[0]
                            k = bisect.bisect_right(starts, t) - 1
                            if k >= 0 and t < ends[k]:
                                pairs.append((pos, t))
                for pos, tgt in pairs:
                    if fn_cache.is_real_branch(sb, base_rva, pos, ins_len, md):
                        src_rva = base_rva + pos
                        src_off = sec["raw_ptr"] + pos
                        d = next(md.disasm(sb[pos:pos + ins_len], pe.image_base + src_rva, count=1), None)
                        _add_branch(tgt, {
                            "section": sec["name"],
                            "rva": f"0x{src_rva:X}",
                            "va": f"0x{pe.image_base + src_rva:X}",
                            "file_offset": f"0x{src_off:X}",
                            "target_rva": f"0x{tgt:X}",
                            "size": ins_len,
                            "disp_offset": dpos,
                            "disp_size": 4,
                            "mnemonic": d.mnemonic.lower() if d else ("jmp/call" if ins_len == 5 else "jcc"),
                            "is_short": False,
                            "bytes": sb[pos:pos + ins_len].hex(" ").upper(),
                        })

            sec_end_rva = base_rva + limit
            for lo, hi in merged_intervals:
                w_lo_rva = max(base_rva, lo - 135)
                w_hi_rva = min(sec_end_rva, hi + 135)
                if w_hi_rva <= w_lo_rva:
                    continue
                w_pos = w_lo_rva - base_rva
                window = sb[w_pos:w_hi_rva - base_rva]
                for m in re.finditer(rb"[\x70-\x7f\xe0-\xe3\xeb]", window):
                    pos = m.start()
                    if pos + 2 > len(window):
                        continue
                    src_rva = w_lo_rva + pos
                    tgt = src_rva + 2 + struct.unpack_from("<b", window, pos + 1)[0]
                    if not (lo <= tgt < hi):
                        continue
                    fn_r = _pdata_contains(pdata_funcs, src_rva)
                    d2 = next(md.disasm(window[pos:pos + 2], pe.image_base + src_rva, count=1), None)
                    if not d2 or d2.size != 2 or not d2.mnemonic.lower().startswith(("j", "loop")):
                        continue
                    if fn_r is not None:
                        try:
                            if fn_cache.starts(*fn_r).get(src_rva) != 2:
                                continue
                        except PatchError:
                            continue
                    elif pos > 0:
                        src_va = pe.image_base + src_rva
                        aligned = False
                        for back in range(max(0, pos - 32), pos):
                            stream = list(fn_cache.fast.disasm_lite(window[back:pos], pe.image_base + w_lo_rva + back))
                            if len(stream) >= 2 and (stream[-1][0] + stream[-1][1]) == src_va:
                                aligned = True
                                break
                        if not aligned:
                            continue
                    src_off = sec["raw_ptr"] + (src_rva - base_rva)
                    _add_branch(tgt, {
                        "section": sec["name"],
                        "rva": f"0x{src_rva:X}",
                        "va": f"0x{pe.image_base + src_rva:X}",
                        "file_offset": f"0x{src_off:X}",
                        "target_rva": f"0x{tgt:X}",
                        "size": 2,
                        "disp_offset": 1,
                        "disp_size": 1,
                        "mnemonic": d2.mnemonic.lower(),
                        "is_short": True,
                        "bytes": bytes(d2.bytes).hex(" ").upper(),
                    })

    table_targets = collect_table_targets(pe, merged_intervals) if (np is not None and merged_intervals) else set()

    entries: list[dict] = []
    text_lines: list[str] = []
    bmi2_sec_name = SECTION_NAME.decode("ascii")
    for it, rva, ins, off, sec in parsed:
        entry: dict = {
            "status": "NEED_MANUAL_PATCH",
            "rva": it.get("rva", "?"),
            "hits": it.get("hits", 0),
            "mnemonic": it.get("mnemonic", "?"),
            "reason": it.get("reason", "?"),
        }
        if rva is not None and ins is not None and off is not None and sec is not None:
            site_va = pe.image_base + rva
            ret_rva = rva + ins.size
            ret_va = site_va + ins.size
            fn = _pdata_contains(pdata_funcs, rva)
            is_rip_rel = any(
                op.type == X86_OP_MEM and op.mem.base and md.reg_name(op.mem.base).lower() == "rip"
                for op in ins.operands
            )
            entry["rip_target_vas"] = rip_target_vas(md, [ins], X86_OP_MEM)
            entry["dead_after_scan"] = dead_after_scan(pe, md, ret_rva)
            nearby_lo, nearby_hi = rva - 20, ret_rva + 20
            nearby_branches: list[dict] = []
            for t_rva in range(max(0, nearby_lo), nearby_hi):
                if t_rva in rel_srcs:
                    nearby_branches.extend(rel_srcs[t_rva])
            nearby_tables = [f"0x{t:X}" for t in sorted(table_targets) if nearby_lo <= t < nearby_hi]

            entry.update({
                "va": f"0x{site_va:X}",
                "file_offset": f"0x{off:X}",
                "section": sec["name"],
                "length": ins.size,
                "original_bytes": bytes(ins.bytes).hex(" ").upper(),
                "operands": ins.op_str,
                "is_rip_relative": is_rip_rel,
                "return_rva": f"0x{ret_rva:X}",
                "return_va": f"0x{ret_va:X}",
                "pdata_function": f"0x{fn[0]:X}-0x{fn[1]:X}" if fn else "NONE",
                "incoming_branches_to_site": list(rel_srcs.get(rva, [])),
                "incoming_branches_to_next": list(rel_srcs.get(ret_rva, [])),
                "incoming_branches_nearby": nearby_branches,
                "table_targets_nearby": nearby_tables,
            })
            try:
                stub_body = build_stub(md, ks, ins, site_va, site_va,
                                       X86_OP_REG, X86_OP_IMM, X86_OP_MEM, allow_short=True)
                stub_asm = [f"{x.mnemonic} {x.op_str}".strip() for x in md.disasm(stub_body, site_va)]
                stub_asm.append(f"jmp 0x{ret_va:X}")
                entry["stub_body_bytes"] = stub_body.hex(" ").upper()
                entry["stub_asm"] = stub_asm
            except PatchError as exc:
                entry["stub_error"] = str(exc)

            sec_base = sec["virtual_address"]
            sec_off = sec["raw_ptr"]
            sec_end_rva = sec_base + sec["raw_size"]

            win_lo_rva = max(sec_base, rva - 24)
            win_hi_rva = min(sec_end_rva, ret_rva + 24)
            win_off = sec_off + (win_lo_rva - sec_base)
            entry["site_window_rva"] = f"0x{win_lo_rva:X}"
            entry["site_window_file_offset"] = f"0x{win_off:X}"
            entry["site_window_bytes"] = bytes(pe.data[win_off:win_off + (win_hi_rva - win_lo_rva)]).hex(" ").upper()

            ctx = []
            before = []
            after = []
            try:
                if fn:
                    before = fn_cache.decode_before(*fn, rva, md, 6)
                else:
                    back_start_off = max(sec_off, off - 48)
                    best_stream = []
                    for b_off in range(back_start_off, off):
                        b_rva = sec_base + (b_off - sec_off)
                        stream = list(md.disasm(bytes(pe.data[b_off:off]), pe.image_base + b_rva))
                        if stream and (stream[-1].address + stream[-1].size) == site_va:
                            if len(stream) > len(best_stream):
                                best_stream = stream
                    before = best_stream[-6:]
                after_avail = min(48, sec_off + sec["raw_size"] - off)
                after = list(md.disasm(bytes(pe.data[off:off + after_avail]), site_va, count=7))
                for x in before + after:
                    xr = x.address - pe.image_base
                    mark = ">" if xr == rva else " "
                    ctx.append(
                        f"  {mark} 0x{xr:X} (off 0x{off + (xr - rva):X}): "
                        f"{bytes(x.bytes).hex(' '):<26} {x.mnemonic} {x.op_str}".rstrip()
                    )
            except PatchError:
                pass
            entry["before_insns"] = [
                {
                    "rva": f"0x{x.address - pe.image_base:X}",
                    "va": f"0x{x.address:X}",
                    "file_offset": f"0x{sec_off + (x.address - pe.image_base - sec_base):X}",
                    "size": x.size,
                    "bytes": bytes(x.bytes).hex(" ").upper(),
                    "mnemonic": x.mnemonic,
                    "op_str": x.op_str,
                }
                for x in before
            ]
            entry["after_insns"] = [
                {
                    "rva": f"0x{x.address - pe.image_base:X}",
                    "va": f"0x{x.address:X}",
                    "file_offset": f"0x{sec_off + (x.address - pe.image_base - sec_base):X}",
                    "size": x.size,
                    "bytes": bytes(x.bytes).hex(" ").upper(),
                    "mnemonic": x.mnemonic,
                    "op_str": x.op_str,
                }
                for x in after[1:]
            ]
            entry["context"] = ctx

            nearby_caves: list[dict] = []
            if ins.size < 5:
                c_lo = max(sec_base, rva + 2 - 128)
                c_hi = min(sec_end_rva, rva + 2 + 127 + 5)
                if c_hi > c_lo:
                    c_pos = c_lo
                    while c_pos < c_hi:
                        if rva <= c_pos < ret_rva:
                            c_pos = ret_rva
                            continue
                        b0 = pe.data[sec_off + (c_pos - sec_base)]
                        if b0 not in (0xCC, 0x90):
                            c_pos += 1
                            continue
                        run_end = c_pos + 1
                        while run_end < c_hi and not (rva <= run_end < ret_rva):
                            if pe.data[sec_off + (run_end - sec_base)] != b0:
                                break
                            run_end += 1
                        run_len = run_end - c_pos
                        if run_len >= 5:
                            usable_rva = None
                            for sub in range(c_pos, run_end - 4):
                                disp8 = sub - (rva + 2)
                                if not (-128 <= disp8 <= 127):
                                    continue
                                if any(k in rel_srcs or k in table_targets for k in range(sub, sub + 5)):
                                    continue
                                usable_rva = sub
                                break
                            in_pdata = bool(_pdata_contains(pdata_funcs, c_pos) or _pdata_contains(pdata_funcs, run_end - 1))
                            has_br = any(k in rel_srcs or k in table_targets for k in range(c_pos, run_end))
                            nearby_caves.append({
                                "rva": f"0x{c_pos:X}",
                                "file_offset": f"0x{sec_off + (c_pos - sec_base):X}",
                                "length": run_len,
                                "fill": f"0x{b0:02X}",
                                "in_pdata": in_pdata,
                                "has_branch_target": has_br,
                                "usable_rva": f"0x{usable_rva:X}" if usable_rva is not None else None,
                            })
                        c_pos = run_end
            entry["nearby_caves"] = nearby_caves

            bmi2_refs = [x for x in entry["incoming_branches_to_site"] if x["section"] == bmi2_sec_name]
            if bmi2_refs:
                refs = ", ".join(f"{x['rva']} (file_off {x['file_offset']})" for x in bmi2_refs)
                entry["manual_hint"] = (
                    f"Prior {bmi2_sec_name} stub returns to this site via 5-byte jmp at {refs}. "
                    f"Place stub_asm at a free VA, retarget that jmp to your new stub, "
                    f"and end the stub with jmp {entry['return_va']}."
                )
            else:
                entry["manual_hint"] = (
                    f"Place stub_asm at a free VA, retarget any branches at {entry['return_rva']} "
                    f"if stealing tail bytes, or redirect callers of {entry['rva']}."
                )

        entries.append(entry)

    entries.sort(key=lambda e: (-int(e.get("hits", 0)),
                                parse_int(e["rva"], "rva") if str(e.get("rva", "")).startswith("0x") else 0))

    by_reason: dict[str, int] = {}
    by_mnem: dict[str, int] = {}
    for e in entries:
        r_key = e.get("reason", "?")
        m_key = str(e.get("mnemonic", "?")).upper()
        by_reason[r_key] = by_reason.get(r_key, 0) + 1
        by_mnem[m_key] = by_mnem.get(m_key, 0) + 1

    text_lines.append("=" * 88)
    text_lines.append(f"MANUAL PATCH GUIDE  (total={len(entries)})")
    text_lines.append("=" * 88)
    text_lines.append("")
    text_lines.append("[SUMMARY BY MNEMONIC]")
    for k, v in sorted(by_mnem.items(), key=lambda kv: (-kv[1], kv[0])):
        text_lines.append(f"  {k:<16} : {v}")
    text_lines.append("")
    text_lines.append("[SUMMARY BY REASON]")
    for k, v in sorted(by_reason.items(), key=lambda kv: (-kv[1], kv[0])):
        text_lines.append(f"  {v:>4}x  {k}")
    text_lines.append("")
    text_lines.append("[INDEX (sorted by HitCount desc, RVA asc)]")
    text_lines.append(f"  {'#':>4}  {'Hits':>10}  {'RVA':<12}  {'FileOff':<10}  {'Len':>3}  {'Mnemonic':<14}  Reason")
    text_lines.append("  " + "-" * 84)
    for idx, e in enumerate(entries, start=1):
        text_lines.append(
            f"  {idx:>4}  {int(e.get('hits', 0)):>10}  {e.get('rva', '?'):<12}  "
            f"{e.get('file_offset', '?'):<10}  {str(e.get('length', '?')):>3}  "
            f"{str(e.get('mnemonic', '?')).upper():<14}  {e.get('reason', '?')}"
        )

    for idx, entry in enumerate(entries, start=1):
        text_lines.append("")
        text_lines.append("=" * 88)
        text_lines.append(
            f"[MANUAL PATCH #{idx:03d}] RVA={entry['rva']}  VA={entry.get('va', '?')}  "
            f"OFF={entry.get('file_offset', '?')}  SEC={entry.get('section', '?')}  HITS={entry['hits']}"
        )
        text_lines.append("-" * 88)
        text_lines.append(f"instruction      : {entry['mnemonic']} {entry.get('operands', '')}".rstrip())
        text_lines.append(
            f"original_bytes   : {entry.get('original_bytes', '?')} ({entry.get('length', '?')}B)"
            + (" [RIP-RELATIVE]" if entry.get("is_rip_relative") else "")
        )
        text_lines.append(f"return_target    : RVA={entry.get('return_rva', '?')}  VA={entry.get('return_va', '?')}")
        text_lines.append(f"pdata_function   : {entry.get('pdata_function', '?')}")
        text_lines.append(f"reason           : {entry['reason']}")
        if entry.get("incoming_branches_to_site"):
            text_lines.append("branches_to_site : " + ", ".join(
                f"{b['section']}@{b['rva']}[{b['mnemonic']} {'short' if b['is_short'] else 'rel32'}](off {b['file_offset']})"
                for b in entry["incoming_branches_to_site"]
            ))
        if entry.get("incoming_branches_to_next"):
            text_lines.append("branches_to_next : " + ", ".join(
                f"{b['section']}@{b['rva']}[{b['mnemonic']} {'short' if b['is_short'] else 'rel32'}](off {b['file_offset']})"
                for b in entry["incoming_branches_to_next"]
            ))
        if entry.get("table_targets_nearby"):
            text_lines.append("table_targets    : " + ", ".join(entry["table_targets_nearby"]))
        if entry.get("nearby_caves"):
            text_lines.append("nearby_caves     : " + ", ".join(
                f"{c['rva']}({c['length']}B {c['fill']} pdata={c['in_pdata']} usable={c['usable_rva']})"
                for c in entry["nearby_caves"]
            ))
        if entry.get("stub_asm"):
            text_lines.append(f"stub_body_bytes  : {entry['stub_body_bytes']} (+ 5B E9 rel32 -> {entry.get('return_va', '?')})")
            text_lines.append("stub_asm         :")
            for s_i, s_line in enumerate(entry["stub_asm"], start=1):
                text_lines.append(f"    {s_i:>2}. {s_line}")
        elif entry.get("stub_error"):
            text_lines.append(f"stub_error       : {entry['stub_error']}")
        if entry.get("manual_hint"):
            text_lines.append(f"hint             : {entry['manual_hint']}")
        if entry.get("context"):
            text_lines.append("disasm_context   :")
            text_lines.extend("  " + c for c in entry["context"])

    return entries, "\n".join(text_lines)


def analyze_stub_optimality(md, rec: PatchRecord, p: dict, stub_body: bytes,
                            stub_va: int, return_va: int) -> dict | None:
    if rec.patch_type == "inline":
        return None
    insns = list(md.disasm(stub_body, stub_va))
    insn_count = len(insns)
    uses_pushfq = False
    uses_lahf = False
    ymm_spills = 0
    gpr_spills = 0
    stack_alloc = 0
    internal_branches = 0
    scalar_mem_ops = 0

    for x in insns:
        mn = x.mnemonic.lower()
        op = x.op_str.lower()
        if mn in ("pushfq", "pushf"):
            uses_pushfq = True
        elif mn in ("lahf", "sahf"):
            uses_lahf = True
        elif mn == "push":
            gpr_spills += 1
        elif mn == "lea" and op.startswith("rsp, [rsp -"):
            m = re.search(r"-\s*(0x[0-9a-f]+|\d+)", op)
            if m:
                stack_alloc += int(m.group(1), 0)
        elif mn in ("vmovups", "vmovaps", "vmovdqu", "vmovdqa") and op.startswith("[rsp") and "ymm" in op:
            ymm_spills += 1
        elif mn.startswith("j"):
            internal_branches += 1
        elif mn in ("mov", "movsxd", "movzx") and "[rsp" in op:
            scalar_mem_ops += 1

    stack_bytes = stack_alloc + (8 * gpr_spills) + (8 if uses_pushfq else 0)
    base_mnem = p["instruction"].mnemonic.lower()
    is_simd = base_mnem.startswith("v")
    is_fma = bool(re.match(r"vfn?m(?:add|sub)", base_mnem))
    is_scalar_simd_loop = is_simd and (
        base_mnem in {"vpsllvd", "vpsrlvd", "vpsravd", "vgatherdps", "vpgatherdd", "vgatherqpd",
                      "vpgatherqq", "vgatherdpd", "vpgatherdq", "vgatherqps", "vpgatherqd"}
        or (scalar_mem_ops >= 4 and insn_count >= 14)
    )
    is_fma_heavy_fallback = is_fma and ymm_spills >= 2

    tags: list[str] = []
    hints: list[str] = []
    weight = 0

    if is_scalar_simd_loop:
        tags.append("SCALAR_SIMD_LOOP")
        hints.append("Vector op emulated via scalar GPR/stack loop; high latency if hot.")
        weight += 50 + insn_count
    if is_fma_heavy_fallback:
        tags.append("FMA_HEAVY_FALLBACK")
        hints.append("Uses multi-YMM sign-mask FMA fallback; manual vmul+vadd/vsub with dead YMM can eliminate spills.")
        weight += 40
    if ymm_spills > 0:
        tags.append(f"YMM_SPILL({ymm_spills})")
        hints.append(f"Spills {ymm_spills} YMM register(s) to stack; if an unused YMM is dead at return_va, use it directly.")
        weight += 20 * ymm_spills
    if uses_pushfq:
        tags.append("PUSHFQ_POPFQ")
        hints.append("Preserves EFLAGS with microcoded pushfq/popfq; removable if flags are overwritten before read after return_va.")
        weight += 15
    elif uses_lahf:
        tags.append("LAHF_SAHF")
        weight += 5
    if gpr_spills > 0:
        tags.append(f"GPR_SPILL({gpr_spills})")
        hints.append(f"Pushes/pops {gpr_spills} scratch GPR(s); removable if a dead GPR is available after return_va.")
        weight += 5 * gpr_spills
    if rec.patch_type.startswith("cave_detour"):
        tags.append("CAVE_2HOP")
        hints.append("Uses 2-hop short jump via 0xCC cave.")
        weight += 5
    if p.get("stolen_head") or p.get("stolen_tail") or len(p.get("cluster", [])) > 1:
        tags.append("COALESCED_OR_STOLEN")
        weight += 5
    if internal_branches > 0 and not is_scalar_simd_loop:
        tags.append(f"BRANCHES({internal_branches})")
        weight += 3 * internal_branches

    if not tags:
        return None

    tier = (
        "CRITICAL_SLOW" if weight >= 50 else
        "HIGH_OVERHEAD" if weight >= 25 else
        "MEDIUM_OVERHEAD" if weight >= 15 else
        "LOW_OVERHEAD"
    )
    stub_asm = [f"{x.mnemonic} {x.op_str}".strip() for x in insns]
    stub_asm.append(f"jmp 0x{return_va:X}")

    return {
        "hits": rec.hits,
        "rva": rec.rva,
        "va": rec.va,
        "file_offset": rec.file_offset,
        "mnemonic": rec.mnemonic,
        "operands": rec.operands,
        "patch_type": rec.patch_type,
        "original_bytes": rec.original_bytes,
        "original_length": rec.original_length,
        "stub_rva": rec.stub_rva,
        "stub_va": f"0x{stub_va:X}",
        "stub_file_offset": "?",
        "return_rva": rec.return_rva,
        "return_va": f"0x{return_va:X}",
        "tier": tier,
        "slow_weight": weight,
        "insn_count": insn_count,
        "stub_bytes_len": len(stub_body) + 5,
        "stack_bytes": stack_bytes,
        "ymm_spills": ymm_spills,
        "gpr_spills": gpr_spills,
        "uses_pushfq": uses_pushfq,
        "tags": tags,
        "hint": " ".join(hints),
        "stub_asm": stub_asm,
    }


def format_non_optimal_patches(entries: list[dict], total_patched: int) -> str:
    by_tier: dict[str, int] = {}
    by_tag: dict[str, int] = {}
    by_mnem: dict[str, int] = {}
    for e in entries:
        t = e["tier"]
        by_tier[t] = by_tier.get(t, 0) + 1
        m = e["mnemonic"]
        by_mnem[m] = by_mnem.get(m, 0) + 1
        for tg in e["tags"]:
            base_tg = tg.split("(", 1)[0]
            by_tag[base_tg] = by_tag.get(base_tg, 0) + 1

    lines: list[str] = []
    lines.append("=" * 96)
    lines.append(
        f"NON-OPTIMAL PATCHED ADDRESSES REPORT  "
        f"(non_optimal={len(entries)} / total_patched={total_patched}, "
        f"optimal={total_patched - len(entries)})"
    )
    lines.append("=" * 96)
    lines.append("")
    lines.append("[SUMMARY BY TIER]")
    for k in ("CRITICAL_SLOW", "HIGH_OVERHEAD", "MEDIUM_OVERHEAD", "LOW_OVERHEAD"):
        if k in by_tier:
            lines.append(f"  {k:<18} : {by_tier[k]}")
    lines.append("")
    lines.append("[SUMMARY BY PENALTY TAG]")
    for k, v in sorted(by_tag.items(), key=lambda kv: (-kv[1], kv[0])):
        lines.append(f"  {k:<22} : {v}")
    lines.append("")
    lines.append("[SUMMARY BY MNEMONIC]")
    for k, v in sorted(by_mnem.items(), key=lambda kv: (-kv[1], kv[0])):
        lines.append(f"  {k:<18} : {v}")
    lines.append("")
    lines.append("[INDEX (sorted by HitCount desc, SlowWeight desc, RVA asc)]")
    lines.append(
        f"  {'#':>4}  {'Hits':>9}  {'Tier':<15}  {'Wgt':>3}  {'RVA':<12}  "
        f"{'StubRVA':<11}  {'Stk':>4}  {'Mnemonic':<14}  Tags"
    )
    lines.append("  " + "-" * 92)
    for idx, e in enumerate(entries, start=1):
        lines.append(
            f"  {idx:>4}  {e['hits']:>9}  {e['tier']:<15}  {e['slow_weight']:>3}  "
            f"{e['rva']:<12}  {e['stub_rva']:<11}  {e['stack_bytes']:>3}B  "
            f"{e['mnemonic']:<14}  {', '.join(e['tags'])}"
        )

    for idx, e in enumerate(entries, start=1):
        lines.append("")
        lines.append("=" * 96)
        lines.append(
            f"[NON-OPTIMAL #{idx:04d}] [{e['tier']}] RVA={e['rva']}  VA={e['va']}  "
            f"OFF={e['file_offset']}  HITS={e['hits']}  WEIGHT={e['slow_weight']}"
        )
        lines.append("-" * 96)
        lines.append(f"instruction      : {e['mnemonic']} {e['operands']}".rstrip())
        lines.append(f"original_bytes   : {e['original_bytes']} ({e['original_length']}B)")
        lines.append(f"patch_type       : {e['patch_type']}  (tags: {', '.join(e['tags'])})")
        lines.append(
            f"stub_location    : RVA={e['stub_rva']}  VA={e['stub_va']}  "
            f"OFF={e['stub_file_offset']}  ({e['insn_count']} insns, {e['stub_bytes_len']}B)"
        )
        lines.append(f"return_target    : RVA={e['return_rva']}  VA={e['return_va']}")
        lines.append(
            f"overhead_stats   : stack={e['stack_bytes']}B, ymm_spills={e['ymm_spills']}, "
            f"gpr_spills={e['gpr_spills']}, pushfq={e['uses_pushfq']}"
        )
        if e["hint"]:
            lines.append(f"opt_hint         : {e['hint']}")
        lines.append("stub_asm         :")
        for s_i, s_line in enumerate(e["stub_asm"], start=1):
            lines.append(f"    {s_i:>2}. {s_line}")
        if e.get("dead_after_scan") is not None:
            d = e["dead_after_scan"]
            lines.append(f"dead_after_scan  : flags={d['flags']} gprs={','.join(d['gprs']) or '-'} "
                         f"ymm={','.join(map(str, d['ymm'])) or '-'}  (escaneo lineal, se detiene en el primer salto/call)")
        if e.get("rip_target_vas"):
            lines.append(f"rip_target_vas   : {', '.join(e['rip_target_vas'])}")
        if e.get("after_site"):
            lines.append("after_site       :")
            for a_line in e["after_site"]:
                lines.append(f"    {a_line}")

    return "\n".join(lines)


def write_non_optimal_csv(csv_path: Path, entries: list[dict]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "HitCount", "Tier", "SlowWeight", "RVA", "VA", "FileOffset",
            "Mnemonic", "Operands", "PatchType", "StubRVA", "StubVA", "StubFileOffset",
            "ReturnRVA", "InsnCount", "StubBytesLen", "StackBytes",
            "YmmSpills", "GprSpills", "UsesPushfq", "Tags", "Hint", "StubAsm",
        ])
        for e in entries:
            writer.writerow([
                e["hits"], e["tier"], e["slow_weight"], e["rva"], e["va"], e["file_offset"],
                e["mnemonic"], e["operands"], e["patch_type"], e["stub_rva"], e["stub_va"], e["stub_file_offset"],
                e["return_rva"], e["insn_count"], e["stub_bytes_len"], e["stack_bytes"],
                e["ymm_spills"], e["gpr_spills"], e["uses_pushfq"],
                "|".join(e["tags"]), e["hint"], " ; ".join(e["stub_asm"]),
            ])


def patch_image(input_path: Path, csv_path: Path | None, output_path: Path,
                min_hits: int, dry_run: bool, force: bool = False,
                no_tail_steal: bool = False, scan_pdata: bool = False,
                scan_matching: bool = False, address_log: Path | None = None,
                exclude_ranges: list[str] | None = None,
                scan_ranges: list[str] | None = None, scan_from_log: bool = False,
                partition_gap: int = 0x400000, scan_gaps: bool = False,
                patch_external: bool = False, external_dirs: list[Path] | None = None,
                target_module_override: str | None = None,
                _is_external_subcall: bool = False,
                _shared_log_out: dict[tuple[str, int], tuple[Hotspot, str, str, str]] | None = None) -> dict:
    _OVERRIDES["module"] = input_path.name.lower()
    _OVERRIDES["active"] = _OVERRIDES["by_module"].get(_OVERRIDES["module"], {})
    if input_path.resolve() == output_path.resolve():
        raise PatchError("Output path must differ from input path (refusing to overwrite source binary)")
    if output_path.exists() and not (dry_run or force):
        raise PatchError(f"Output already exists; refusing to overwrite: {output_path} (use --force to overwrite)")

    parsed_excludes: list[tuple[int, int]] = []
    if exclude_ranges:
        for ex in exclude_ranges:
            parts = ex.split("-")
            if len(parts) == 2:
                parsed_excludes.append((parse_int(parts[0], "exclude_start"), parse_int(parts[1], "exclude_end")))

    target_mod = target_module_override or input_path.name
    is_dll_target = bool(target_module_override or input_path.name.lower().endswith(".dll"))
    self_module = target_module_override or (input_path.name if input_path.name.lower().endswith(".dll") else "MAIN")
    original = input_path.read_bytes()
    pe = PEImage(original)
    if csv_path is not None:
        hotspots, external_hotspots, skipped, below_min_hits_count = load_hotspots(
            csv_path, min_hits, target_module=target_mod,
            strict_target_module=bool(target_module_override),
        )
    else:
        hotspots, external_hotspots, skipped, below_min_hits_count = [], [], [], 0
    csv_rvas = {h.rva for h in hotspots}
    ext_csv_keys = {(h.module.lower(), h.rva) for h in external_hotspots}
    log_rvas: set[int] = set()
    ext_log_keys: set[tuple[str, int]] = set()
    if address_log is not None and address_log.is_file():
        logged_hotspots, logged_ext, _, _ = load_hotspots(
            address_log, 0, target_module=target_mod,
            strict_target_module=bool(target_module_override),
        )
        log_rvas = {lh.rva for lh in logged_hotspots}
        ext_log_keys = {(eh.module.lower(), eh.rva) for eh in logged_ext}
        by_rva = {h.rva: h for h in hotspots}
        for lh in logged_hotspots:
            if lh.rva in by_rva:
                by_rva[lh.rva].hits = max(by_rva[lh.rva].hits, lh.hits)
            else:
                by_rva[lh.rva] = lh
        hotspots = sorted(by_rva.values(), key=lambda x: x.rva)

        ext_by_key = {(h.module.lower(), h.rva): h for h in external_hotspots}
        for eh in logged_ext:
            k = (eh.module.lower(), eh.rva)
            if k in ext_by_key:
                ext_by_key[k].hits = max(ext_by_key[k].hits, eh.hits)
            else:
                ext_by_key[k] = eh
        external_hotspots = sorted(ext_by_key.values(), key=lambda x: (x.module.lower(), x.rva))

    md, ks, X86_OP_REG, X86_OP_IMM, X86_OP_MEM = get_capstone_and_keystone()

    discovered_count = 0
    discovered_rvas: set[int] = set()
    existing_rvas = {h.rva for h in hotspots}
    scan_parts: list[tuple[int, int]] | None = None
    if scan_ranges or scan_from_log:
        scan_parts = []
        for sr in (scan_ranges or []):
            lo_s, _, hi_s = sr.partition("-")
            scan_parts.append((parse_int(lo_s, "scan_start"), parse_int(hi_s, "scan_end")))
        if scan_from_log:
            # Derive partitions from RVAs already known (CSV + address log): split where the gap > partition_gap
            known = sorted(h.rva for h in hotspots)
            if known:
                lo = hi = known[0]
                for r in known[1:]:
                    if r - hi > partition_gap:
                        scan_parts.append((max(0, lo - 0x10000), hi + 0x10000))
                        lo = r
                    hi = r
                scan_parts.append((max(0, lo - 0x10000), hi + 0x10000))
    if scan_parts == []:
        scan_parts = None  # no seeds (e.g. no CSV): scan everything
    if scan_pdata:
        extra = discover_pdata_hotspots(pe, md, existing_rvas, X86_OP_REG, ranges=scan_parts, module_name=self_module)
        hotspots.extend(extra)
        existing_rvas.update(h.rva for h in extra)
        discovered_rvas.update(h.rva for h in extra)
        discovered_count += len(extra)
    if scan_gaps:
        gaps = _exec_gaps(pe, _pdata_ranges(pe), SECTION_NAME.decode("ascii"))
        if scan_parts is not None:
            gaps = [(max(a, lo), min(b, hi)) for a, b in gaps for lo, hi in scan_parts
                    if max(a, lo) < min(b, hi)]
        extra = discover_gap_hotspots(pe, md, existing_rvas, X86_OP_REG, gaps, module_name=self_module)
        hotspots.extend(extra)
        existing_rvas.update(h.rva for h in extra)
        discovered_rvas.update(h.rva for h in extra)
        discovered_count += len(extra)
    if scan_matching:
        extra = discover_matching_hotspots(pe, md, hotspots, existing_rvas, module_name=self_module)
        hotspots.extend(extra)
        existing_rvas.update(h.rva for h in extra)
        discovered_rvas.update(h.rva for h in extra)
        discovered_count += len(extra)
    hotspots.sort(key=lambda x: x.rva)
    if not hotspots:
        raise PatchError(f"No supported sites found (CSV empty or below --min-hits {min_hits}, "
                         f"{below_min_hits_count} skipped, and scans found nothing)")

    prior_exe_log = input_path.with_suffix(input_path.suffix + ".patched_addresses.csv")
    log_entries_seed: dict[int, tuple[Hotspot, str, str, str]] = {}
    for seed_path in (prior_exe_log, address_log):
        if seed_path is not None and seed_path.is_file():
            log_entries_seed.update(load_address_log_entries(seed_path))

    plans = []
    already_patched_records = []
    already_patched_hotspots: list[Hotspot] = []
    unsupported = []
    seen_ranges = RangeSet()

    prog_v = Progress("validate sites", len(hotspots))
    for hi_, h in enumerate(hotspots):
        prog_v.update(hi_)
        if parsed_excludes and any(start <= h.rva < end for start, end in parsed_excludes):
            skipped.append({"rva": f"0x{h.rva:X}", "mnemonic": h.mnemonic.upper(),
                            "hits": h.hits, "reason": "excluded by --exclude-range"})
            continue
        try:
            file_off, section = pe.rva_to_offset(h.rva, h.length)
            if not (section["characteristics"] & IMAGE_SCN_MEM_EXECUTE):
                raise PatchError(f"Section {section['name']} is not marked executable")

            already_done, patch_desc, cave_range = is_already_patched(pe, h, file_off)
            disk_bytes = bytes(pe.data[file_off:file_off + h.length])
            if not already_done and disk_bytes != h.raw_bytes:
                log_ent = (
                    log_entries_seed.get(((h.module or "MAIN").lower(), h.rva))
                    or log_entries_seed.get(("main", h.rva))
                )
                if log_ent is not None:
                    _lh, log_patch_type, log_status, _log_reason = log_ent
                    if log_status in ("patched", "already_patched", "external patch done"):
                        sec_rem = section["raw_ptr"] + section["raw_size"] - file_off
                        probe_len = min(15, sec_rem)
                        probe = list(md.disasm(bytes(pe.data[file_off:file_off + probe_len]),
                                               pe.image_base + h.rva, count=1))
                        still_unpatched_bmi2 = (
                            len(probe) == 1
                            and probe[0].mnemonic.lower() in BMI2_ALL
                            and not _is_native_avx1_site(md, probe[0], X86_OP_REG)
                        )
                        if not still_unpatched_bmi2:
                            already_done = True
                            patch_desc = f"{log_patch_type} (from address log)"
                    elif log_status in ("need_manual_patch", "not_implemented"):
                        sec_rem = section["raw_ptr"] + section["raw_size"] - file_off
                        probe_len = min(15, sec_rem)
                        probe = list(md.disasm(bytes(pe.data[file_off:file_off + probe_len]),
                                               pe.image_base + h.rva, count=1))
                        still_unpatched_bmi2 = (
                            len(probe) == 1
                            and probe[0].mnemonic.lower() in BMI2_ALL
                            and not _is_native_avx1_site(md, probe[0], X86_OP_REG)
                        )
                        if not still_unpatched_bmi2:
                            already_done = True
                            patch_desc = f"manually patched on disk (was {log_status})"

            if already_done:
                end = h.rva + max(h.length, 5 if pe.data[file_off] == 0xE9 else h.length)
                seen_ranges.append((h.rva, end))
                if cave_range is not None:
                    seen_ranges.append(cave_range)
                already_patched_hotspots.append(h)
                already_patched_records.append({
                    "rva": f"0x{h.rva:X}",
                    "va": f"0x{pe.image_base + h.rva:X}",
                    "hits": h.hits,
                    "mnemonic": h.mnemonic.upper(),
                    "status": "already_patched",
                    "details": patch_desc,
                })
                continue

            if h.mnemonic not in SUPPORTED and (pe.image_base + h.rva) not in _OVERRIDES["active"]:
                unsupported.append({"rva": f"0x{h.rva:X}", "mnemonic": h.mnemonic.upper(),
                                    "hits": h.hits, "reason": "not implemented in this patcher version"})
                continue

            if disk_bytes != h.raw_bytes:
                raise PatchError(
                    f"Profiler bytes do not match disk at RVA 0x{h.rva:X}: "
                    f"profiler={h.raw_bytes.hex(' ')}, disk={disk_bytes.hex(' ')}"
                )
            decoded = list(md.disasm(disk_bytes, pe.image_base + h.rva, count=1))
            if len(decoded) != 1:
                raise PatchError("Capstone could not decode the instruction")
            ins = decoded[0]
            if ins.size != h.length:
                raise PatchError(f"Decoded length {ins.size} differs from profiler length {h.length}")
            if ins.mnemonic.lower() != h.mnemonic:
                raise PatchError(f"Decoded mnemonic {ins.mnemonic} differs from profiler {h.mnemonic}")
            if _is_native_avx1_site(md, ins, X86_OP_REG):
                skipped.append({"rva": f"0x{h.rva:X}", "mnemonic": h.mnemonic.upper(),
                                "hits": h.hits, "reason": "already native AVX1 (128-bit XMM / memory form)"})
                continue
            end = h.rva + h.length
            if seen_ranges.overlaps(h.rva, end):
                raise PatchError("Hotspot overlaps another selected or already-patched patch site")
            seen_ranges.append((h.rva, end))
            plans.append({"hotspot": h, "file_offset": file_off, "section": section,
                          "instruction": ins, "operands": ins.op_str})
            if _LIVENESS["on"]:
                _LIVENESS["info"][pe.image_base + h.rva] = analyze_liveness(pe, md, h.rva + h.length)
        except PatchError as exc:
            if h.mnemonic not in SUPPORTED:
                unsupported.append({"rva": f"0x{h.rva:X}", "mnemonic": h.mnemonic.upper(),
                                    "hits": h.hits, "reason": "not implemented in this patcher version"})
            else:
                skipped.append({"rva": f"0x{h.rva:X}", "mnemonic": h.mnemonic.upper(),
                                "hits": h.hits, "reason": str(exc)})

    prog_v.done()
    pdata_funcs = _pdata_ranges(pe)
    fn_cache = FnCache(pe, pdata_funcs)
    def _skip_summary() -> str:
        items = skipped + unsupported
        if not items:
            return ""
        lines = [f"  - {s.get('rva', '?')} ({s.get('mnemonic', '?')}): {s.get('reason', '?')}" for s in items[:20]]
        if len(items) > 20:
            lines.append(f"  ... and {len(items) - 20} more")
        return "\nSkipped sites:\n" + "\n".join(lines)

    if not plans and not already_patched_records:
        _manual_entries, manual_text = build_manual_patch_entries(
            pe, md, ks, X86_OP_REG, X86_OP_IMM, X86_OP_MEM,
            skipped + unsupported, pdata_funcs, fn_cache,
        )
        if _manual_entries:
            manual_summary = f"{len(_manual_entries)} address{'es' if len(_manual_entries) != 1 else ''} need a manual patch"
            print(f"{manual_summary}", file=sys.stderr)
            if not dry_run:
                manual_path = output_path.with_suffix(output_path.suffix + ".manual_patches.txt")
                manual_path.parent.mkdir(parents=True, exist_ok=True)
                manual_path.write_text(manual_text + "\n", encoding="utf-8")
                manual_json_path = output_path.with_suffix(output_path.suffix + ".manual_patches.json")
                manual_json_path.write_text(json.dumps({
                    "tool": "bmi2_hotpatcher.py",
                    "version": "0.5.1",
                    "input": str(input_path.resolve()),
                    "output": str(output_path.resolve()),
                    "image_base": f"0x{pe.image_base:X}",
                    "manual_patch_count": len(_manual_entries),
                    "manual_patches": _manual_entries,
                }, indent=2), encoding="utf-8")
                print(f"Manual patch guide written: {manual_path}", file=sys.stderr)
        raise PatchError("No safe patch sites remain after byte, section, and decoder validation" + _skip_summary())

    def try_patch_alone(p: dict) -> tuple[bool, bytes | None, bool, str | None]:
        s_va = pe.image_base + p["hotspot"].rva
        try:
            b = build_stub(md, ks, p["instruction"], s_va, s_va,
                           X86_OP_REG, X86_OP_IMM, X86_OP_MEM)
            is_inline = len(b) <= p["hotspot"].length
            if is_inline or p["hotspot"].length >= 5:
                return True, b, is_inline, None
            return False, None, False, "instruction is < 5 bytes"
        except PatchError as exc:
            return False, None, False, str(exc)

    needed_branch_targets: list[tuple[int, int]] = [
        (max(0, p["hotspot"].rva - 130), p["hotspot"].rva + 140)
        for p in plans if p["hotspot"].length < 5
    ]
    rel32_targets = collect_rel32_targets(pe, md=md, pdata_funcs=pdata_funcs,
                                          needed_targets=needed_branch_targets, fn_cache=fn_cache)
    if needed_branch_targets:
        rel32_targets |= collect_table_targets(pe, needed_branch_targets)

    def has_branch_target_in(rva_lo: int, rva_hi: int) -> bool:
        # Inside a fully decoded .pdata function a real branch can only land on an instruction start;
        # raw E8/E9 byte patterns that land mid-instruction are false positives.
        starts0 = None
        fn0 = _pdata_contains(pdata_funcs, rva_lo)
        if fn0 is not None and rva_hi <= fn0[1]:
            try:
                starts0 = fn_cache.starts(*fn0)
                last0 = next(reversed(starts0), None)
                if last0 is None or last0 + starts0[last0] != fn0[1]:
                    starts0 = None  # decode did not cover the whole function: stay conservative
            except PatchError:
                starts0 = None
        for rva in range(rva_lo, rva_hi):
            if rva in rel32_targets and (starts0 is None or rva in starts0):
                return True
        sec = pe.section_for_rva(rva_lo)
        sec_off = sec["raw_ptr"]
        sec_end = sec_off + sec["raw_size"]
        sec_base = sec["virtual_address"]
        win_lo_rva = max(sec_base, rva_lo - 165)
        win_hi_rva = min(sec_base + sec["raw_size"], rva_hi + 135)
        win_start = sec_off + (win_lo_rva - sec_base)
        win_end = min(sec_end, sec_off + (win_hi_rva - sec_base))
        window = bytes(pe.data[win_start:win_end])
        fn_range = _pdata_contains(pdata_funcs, rva_lo)
        fn_insns = None
        if fn_range is not None:
            try:
                fn_insns = fn_cache.starts(*fn_range)
            except PatchError:
                fn_insns = None
        for m in re.finditer(rb"[\x70-\x7f\xe0-\xe3\xeb]", window):
            pos = m.start()
            if pos + 2 > len(window):
                continue
            src_rva = win_lo_rva + pos
            if fn_insns is not None:
                if src_rva not in fn_insns:
                    continue
            else:
                d2 = list(md.disasm(window[pos:pos + 2], pe.image_base + src_rva, count=1))
                if not d2 or d2[0].size != 2 or not d2[0].mnemonic.lower().startswith(("j", "loop")):
                    continue
                if pos > 0:
                    src_va = pe.image_base + src_rva
                    aligned = False
                    for back in range(max(0, pos - 32), pos):
                        stream = list(fn_cache.fast.disasm_lite(window[back:pos], pe.image_base + win_lo_rva + back))
                        if len(stream) >= 2 and (stream[-1][0] + stream[-1][1]) == src_va:
                            aligned = True
                            break
                    if not aligned:
                        continue
            disp = struct.unpack_from("<b", window, pos + 1)[0]
            target = src_rva + 2 + disp
            if rva_lo <= target < rva_hi:
                return True
        return False

    def _is_inter_pdata_padding(cand_rva: int, cand_off: int, sec: dict) -> bool:
        b5 = bytes(pe.data[cand_off:cand_off + 5])
        if b5 not in (b"\xCC" * 5, b"\x90" * 5):
            return False
        if _pdata_contains(pdata_funcs, cand_rva) or _pdata_contains(pdata_funcs, cand_rva + 4):
            return False
        sec_base = sec["virtual_address"]
        sec_end_rva = sec_base + sec["raw_size"]
        if (cand_off - 2 >= sec["raw_ptr"]
                and cand_off + 7 <= sec["raw_ptr"] + sec["raw_size"]
                and bytes(pe.data[cand_off - 2:cand_off + 7]) == b"\xCC" * 9):
            return True
        if not pdata_funcs:
            return False
        import bisect
        idx = bisect.bisect_right(pdata_funcs, (cand_rva, 0xFFFFFFFF))
        if idx <= 0 or idx >= len(pdata_funcs):
            return False
        prev_b, prev_e = pdata_funcs[idx - 1]
        next_b, next_e = pdata_funcs[idx]
        if prev_b < sec_base or next_e > sec_end_rva:
            return False
        return prev_e <= cand_rva and cand_rva + 5 <= next_b and (next_b - prev_e) <= 64

    def find_cc_cave(p: dict) -> tuple[int, int] | None:
        h_rva = p["hotspot"].rva
        h_len = p["hotspot"].length
        if h_len < 2 or h_len >= 5:
            return None
        sec = p["section"]
        sec_base = sec["virtual_address"]
        sec_off = sec["raw_ptr"]
        sec_end_rva = sec_base + sec["raw_size"]
        min_rva = max(sec_base, h_rva + 2 - 128)
        max_rva = min(sec_end_rva - 5, h_rva + 2 + 127)
        if max_rva < min_rva:
            return None
        for cand_rva in range(min_rva, max_rva + 1):
            if cand_rva + 5 > h_rva and cand_rva < h_rva + h_len:
                continue
            cand_off = sec_off + (cand_rva - sec_base)
            if cand_off < sec_off or cand_off + 5 > sec_off + sec["raw_size"]:
                continue
            if not _is_inter_pdata_padding(cand_rva, cand_off, sec):
                continue
            if seen_ranges.overlaps(cand_rva, cand_rva + 5):
                continue
            if has_branch_target_in(cand_rva, cand_rva + 5):
                continue
            return cand_rva, cand_off
        return None

    # Coalesce contiguous tight instructions (e.g. 4-byte SIMD blocks) into safe detour macro-blocks
    coalesced_plans = []
    i = 0
    prog_c = Progress("plan/coalesce", len(plans))
    while i < len(plans):
        prog_c.update(i, extra=f"| {len(coalesced_plans)} patches")
        curr = plans[i]
        coalesce_with_next = False
        alone, body, is_inline, err_msg = try_patch_alone(curr)
        if alone:
            if curr["hotspot"].length < 5 and i + 1 < len(plans):
                next_p = plans[i + 1]
                if (curr["hotspot"].rva + curr["hotspot"].length == next_p["hotspot"].rva
                        and next_p["hotspot"].length < 5):
                    next_alone, _, _, _ = try_patch_alone(next_p)
                    if (not next_alone and not has_branch_target_in(
                            next_p["hotspot"].rva, next_p["hotspot"].rva + next_p["hotspot"].length)):
                        coalesce_with_next = True
            if not coalesce_with_next:
                curr["body"] = body
                curr["inline"] = is_inline
                curr["cluster"] = [curr]
                coalesced_plans.append(curr)
                i += 1
                continue

        if not alone and curr["hotspot"].length >= 5:
            skipped.append({"rva": f"0x{curr['hotspot'].rva:X}", "mnemonic": curr["hotspot"].mnemonic.upper(),
                            "hits": curr["hotspot"].hits, "reason": err_msg or "stub generation failed"})
            i += 1
            continue

        # Chain-merge: fold a <5B site into the immediately preceding detour (e.g. VPBROADCASTD + VPADDD)
        if not alone and coalesced_plans:
            prev = coalesced_plans[-1]
            ph, ch = prev["hotspot"], curr["hotspot"]
            # safe mode: only fold into ONE inline site (same as stealing a single head instruction)
            if ((not _SAFE_MERGE["on"]
                 or (prev.get("inline") and len(prev["cluster"]) == 1 and not _NO_INLINE_MERGE["on"]))
                    and prev.get("cave_rva") is None and not prev.get("stolen_tail")
                    and ph.rva + ph.length == ch.rva
                    and not has_branch_target_in(ph.rva + 1, ch.rva + ch.length)):
                merged_plan = {
                    "hotspot": Hotspot(
                        rva=ph.rva, va=pe.image_base + ph.rva,
                        hits=max(ph.hits, ch.hits), handled=ph.handled,
                        mnemonic=f"{ph.mnemonic.upper()}+{ch.mnemonic.upper()}",
                        length=ph.length + ch.length,
                        raw_bytes=ph.raw_bytes + ch.raw_bytes,
                        module=ph.module,
                    ),
                    "file_offset": prev["file_offset"],
                    "section": prev["section"],
                    "instruction": prev["instruction"],
                    "operands": prev["operands"] + "; " + curr["operands"],
                    "cluster": prev["cluster"] + [curr],
                    "stolen_head": prev.get("stolen_head"),
                    "inline": False,
                }
                try:
                    generate_plan_body(merged_plan, md, ks, pe.image_base + ph.rva, pe.image_base + ph.rva,
                                       X86_OP_REG, X86_OP_IMM, X86_OP_MEM, pe=pe)
                    coalesced_plans[-1] = merged_plan
                    i += 1
                    continue
                except PatchError:
                    pass

        # Prefer a zero-tail-steal 0xCC code cave within short-jump range (EB rel8 -> E9 rel32)
        cave = None if coalesce_with_next else find_cc_cave(curr)
        if cave is not None:
            cave_rva, cave_off = cave
            seen_ranges.append((cave_rva, cave_rva + 5))
            curr["cave_rva"] = cave_rva
            curr["cave_file_offset"] = cave_off
            curr["inline"] = False
            curr["cluster"] = [curr]
            coalesced_plans.append(curr)
            i += 1
            continue

        # Cluster <5B instruction with contiguous adjacent instructions
        cluster = [curr]
        cluster_len = curr["hotspot"].length
        j = i + 1
        while j < len(plans):
            prev_p = cluster[-1]
            next_p = plans[j]
            if prev_p["hotspot"].rva + prev_p["hotspot"].length != next_p["hotspot"].rva:
                break
            if has_branch_target_in(next_p["hotspot"].rva, next_p["hotspot"].rva + next_p["hotspot"].length):
                break
            if cluster_len >= 5:
                next_alone, _, _, _ = try_patch_alone(next_p)
                if next_alone or next_p["hotspot"].length >= 5:
                    break
            cluster.append(next_p)
            cluster_len += next_p["hotspot"].length
            j += 1

        if cluster_len >= 5:
            merged_hotspot = Hotspot(
                rva=curr["hotspot"].rva,
                va=curr["hotspot"].va,
                hits=max(p["hotspot"].hits for p in cluster),
                handled=curr["hotspot"].handled,
                mnemonic="BLOCK_" + "+".join(p["hotspot"].mnemonic.upper() for p in cluster),
                length=cluster_len,
                raw_bytes=b"".join(p["hotspot"].raw_bytes for p in cluster),
                module=curr["hotspot"].module,
            )
            merged_plan = {
                "hotspot": merged_hotspot,
                "file_offset": curr["file_offset"],
                "section": curr["section"],
                "instruction": curr["instruction"],
                "operands": "; ".join(p["operands"] for p in cluster),
                "cluster": cluster,
                "inline": False,
            }
            coalesced_plans.append(merged_plan)
            i += len(cluster)
        elif no_tail_steal:
            skipped.append({"rva": f"0x{curr['hotspot'].rva:X}", "mnemonic": curr["hotspot"].mnemonic.upper(),
                            "hits": curr["hotspot"].hits,
                            "reason": "instruction is < 5 bytes, no nearby 0xCC cave, and --no-tail-steal is active"})
            i += 1
        else:
            # Steal trailing non-hotspot instruction(s) to reach >= 5 bytes for a detour
            last_p = cluster[-1]
            tail_rva = last_p["hotspot"].rva + last_p["hotspot"].length
            tail_off = last_p["file_offset"] + last_p["hotspot"].length
            sec = last_p["section"]
            sec_raw_end = sec["raw_ptr"] + sec["raw_size"]
            avail = min(32, sec_raw_end - tail_off)
            stolen_tail = []
            tail_len = 0
            if avail > 0:
                tail_va = pe.image_base + tail_rva
                for t_ins in md.disasm(bytes(pe.data[tail_off:tail_off + avail]), tail_va):
                    stolen_tail.append(t_ins)
                    tail_len += t_ins.size
                    if cluster_len + tail_len >= 5:
                        break
            tail_end = tail_rva + tail_len
            overlaps = seen_ranges.overlaps(tail_rva, tail_end)
            branch_hit = (tail_len > 0 and has_branch_target_in(tail_rva, tail_end))
            tail_plan = None
            tail_err = None
            if cluster_len + tail_len >= 5 and not overlaps and not branch_hit:
                tail_raw = bytes(pe.data[tail_off:tail_off + tail_len])
                base_mnem = (curr["hotspot"].mnemonic.upper() if len(cluster) == 1
                             else "BLOCK_" + "+".join(p["hotspot"].mnemonic.upper() for p in cluster))
                tail_ops = "; ".join(f"{t.mnemonic} {t.op_str}".strip() for t in stolen_tail)
                merged_hotspot = Hotspot(
                    rva=curr["hotspot"].rva,
                    va=curr["hotspot"].va,
                    hits=max(p["hotspot"].hits for p in cluster),
                    handled=curr["hotspot"].handled,
                    mnemonic=f"{base_mnem}+TAIL",
                    length=cluster_len + tail_len,
                    raw_bytes=b"".join(p["hotspot"].raw_bytes for p in cluster) + tail_raw,
                    module=curr["hotspot"].module,
                )
                cand_tail_plan = {
                    "hotspot": merged_hotspot,
                    "file_offset": curr["file_offset"],
                    "section": curr["section"],
                    "instruction": curr["instruction"],
                    "operands": "; ".join(p["operands"] for p in cluster) + f" ; [stolen] {tail_ops}",
                    "cluster": cluster,
                    "stolen_tail": stolen_tail,
                    "inline": False,
                }
                site_va = pe.image_base + curr["hotspot"].rva
                try:
                    cand_tail_plan["body"] = generate_plan_body(
                        cand_tail_plan, md, ks, site_va, site_va,
                        X86_OP_REG, X86_OP_IMM, X86_OP_MEM, pe=pe,
                    )
                    tail_plan = cand_tail_plan
                except PatchError as exc:
                    tail_err = str(exc)

            if tail_plan is not None:
                seen_ranges.append((tail_rva, tail_end))
                coalesced_plans.append(tail_plan)
                i += len(cluster)
            else:
                head_plan = None
                c_rva = curr["hotspot"].rva
                fn_range = _pdata_contains(pdata_funcs, c_rva)
                if fn_range is not None and c_rva > fn_range[0]:
                    fn_b, _fn_e = fn_range
                    try:
                        fn_insns = fn_cache.decode_before(fn_b, _fn_e, c_rva, md, 6)
                    except PatchError:
                        fn_insns = []
                    heads: list = []
                    head_total = cluster_len
                    if fn_insns and (fn_insns[-1].address + fn_insns[-1].size) == pe.image_base + c_rva:
                        for cand_h in reversed(fn_insns):
                            heads.insert(0, cand_h)
                            head_total += cand_h.size
                            if head_total >= 5 or len(heads) >= (1 if _SAFE_MERGE["on"] else 4):
                                break
                    if heads and head_total >= 5:
                        h_ins = heads[0]
                        h_rva = h_ins.address - pe.image_base
                        head_len = c_rva - h_rva
                        if (not seen_ranges.overlaps(h_rva, c_rva)
                                and not has_branch_target_in(h_rva + 1, c_rva + cluster_len)):
                            try:
                                h_off, _ = pe.rva_to_offset(h_rva, head_len)
                                h_raw = bytes(pe.data[h_off:h_off + head_len])
                                base_mnem = (curr["hotspot"].mnemonic.upper() if len(cluster) == 1
                                             else "BLOCK_" + "+".join(p["hotspot"].mnemonic.upper() for p in cluster))
                                cand_plan = {
                                    "hotspot": Hotspot(
                                        rva=h_rva, va=h_ins.address,
                                        hits=max(p["hotspot"].hits for p in cluster),
                                        handled=curr["hotspot"].handled,
                                        mnemonic=f"HEAD+{base_mnem}",
                                        length=head_len + cluster_len,
                                        raw_bytes=h_raw + b"".join(p["hotspot"].raw_bytes for p in cluster),
                                        module=curr["hotspot"].module,
                                    ),
                                    "file_offset": h_off,
                                    "section": curr["section"],
                                    "instruction": curr["instruction"],
                                    "operands": "; ".join(f"[stolen_head] {x.mnemonic} {x.op_str}".strip() for x in heads)
                                                + "; " + "; ".join(p["operands"] for p in cluster),
                                    "cluster": cluster,
                                    "stolen_head": heads,
                                    "inline": False,
                                }
                                generate_plan_body(cand_plan, md, ks, h_ins.address, h_ins.address,
                                                   X86_OP_REG, X86_OP_IMM, X86_OP_MEM, pe=pe)
                                head_plan = cand_plan
                            except PatchError:
                                head_plan = None

                if head_plan is not None:
                    seen_ranges.append((head_plan["hotspot"].rva, c_rva))
                    coalesced_plans.append(head_plan)
                    i += len(cluster)
                else:
                    if tail_err:
                        reason = f"tail-steal failed ({tail_err}); head-steal also failed"
                    elif branch_hit:
                        reason = ("trailing instruction is a branch target; head-steal also failed "
                                  "(site/head is a branch target, unstealable head, or no .pdata context)")
                    elif overlaps:
                        reason = "stolen tail overlaps another patch site"
                    else:
                        reason = "instruction is < 5 bytes and cannot be coalesced, tail-stolen, or head-stolen"
                    skipped.append({"rva": f"0x{curr['hotspot'].rva:X}", "mnemonic": curr["hotspot"].mnemonic.upper(),
                                    "hits": curr["hotspot"].hits, "reason": reason})
                    i += 1

    prog_c.done()
    prepared = []
    prog_p = Progress("build stubs", len(coalesced_plans))
    for pi_, p in enumerate(coalesced_plans):
        prog_p.update(pi_)
        h: Hotspot = p["hotspot"]
        site_va = pe.image_base + h.rva
        try:
            if "body" not in p:
                p["body"] = generate_plan_body(p, md, ks, site_va, site_va,
                                               X86_OP_REG, X86_OP_IMM, X86_OP_MEM, pe=pe)
            prepared.append(p)
        except PatchError as exc:
            for item in p["cluster"]:
                ih = item["hotspot"]
                skipped.append({"rva": f"0x{ih.rva:X}", "mnemonic": ih.mnemonic.upper(),
                                "hits": ih.hits, "reason": str(exc)})

    prog_p.done()
    _prep_rvas = {it["hotspot"].rva for p_ in prepared for it in p_["cluster"]}
    _done_rvas = {h_.rva for h_ in already_patched_hotspots}
    _bad = {parse_int(s["rva"], "rva"): s.get("reason", "?")
            for s in (skipped + unsupported) if str(s.get("rva", "")).startswith("0x")}
    for h_ in hotspots:
        if not (h_.reason or "").startswith("crash_suspect"):
            continue
        if h_.rva in _prep_rvas:
            verdict = "WILL BE PATCHED"
        elif h_.rva in _done_rvas:
            verdict = "ALREADY PATCHED"
        else:
            verdict = f"NOT PATCHED: {_bad.get(h_.rva, 'not in plans (see skipped/manual)')}"
        print(f"CRASH SUSPECT 0x{h_.rva:X} {h_.mnemonic}: {verdict}", file=sys.stderr)
    manual_entries, manual_text = build_manual_patch_entries(
        pe, md, ks, X86_OP_REG, X86_OP_IMM, X86_OP_MEM,
        skipped + unsupported, pdata_funcs, fn_cache,
    )
    if manual_entries:
        manual_summary = f"{len(manual_entries)} address{'es' if len(manual_entries) != 1 else ''} need a manual patch"
        print(f"\n{manual_summary}", file=sys.stderr)
        if not dry_run:
            manual_path = output_path.with_suffix(output_path.suffix + ".manual_patches.txt")
            manual_path.parent.mkdir(parents=True, exist_ok=True)
            manual_path.write_text(manual_text + "\n", encoding="utf-8")
            manual_json_path = output_path.with_suffix(output_path.suffix + ".manual_patches.json")
            manual_json_path.write_text(json.dumps({
                "tool": "bmi2_hotpatcher.py",
                "version": "0.5.1",
                "input": str(input_path.resolve()),
                "output": str(output_path.resolve()),
                "image_base": f"0x{pe.image_base:X}",
                "manual_patch_count": len(manual_entries),
                "manual_patches": manual_entries,
            }, indent=2), encoding="utf-8")
            print(f"Manual patch guide written: {manual_path}", file=sys.stderr)

    if not prepared and not already_patched_records:
        raise PatchError("No safe patch sites remain after stub generation" + _skip_summary())

    detour_plans = [p for p in prepared if not p["inline"]]
    existing_section = pe.section_by_name(SECTION_NAME.decode("ascii"))
    payload = bytearray()
    records: list[PatchRecord] = []
    non_optimal_entries: list[dict] = []
    replacement_map: dict[int, bytes] = {}

    if detour_plans:
        # Dynamically compute payload capacity based on actual stub sizes
        payload_capacity = sum(align_up(len(p["body"]) + 5, 16) + 16 for p in detour_plans)
        if existing_section is None:
            _hdr, _raw_ptr, _raw_size, section_rva, _new_image_size = pe.plan_new_section(payload_capacity)
            base_payload_offset = 0
        else:
            section_rva = existing_section["virtual_address"]
            base_payload_offset = align_up(existing_section["virtual_size"], 16)
    prog_e = Progress("emit detours", len(prepared))
    for ei_, p in enumerate(prepared):
        prog_e.update(ei_)
        h: Hotspot = p["hotspot"]
        site_va = pe.image_base + h.rva
        original_body = p["body"]

        if p["inline"]:
            replacement = original_body + b"\x90" * (h.length - len(original_body))
            replacement_map[p["file_offset"]] = replacement
            records.append(PatchRecord(
                rva=f"0x{h.rva:X}", file_offset=f"0x{p['file_offset']:X}", va=f"0x{site_va:X}",
                hits=h.hits, mnemonic=h.mnemonic.upper(), operands=p["operands"], patch_type="inline",
                original_bytes=h.raw_bytes.hex(" "), original_length=h.length,
                stub_rva="inline", stub_bytes=original_body.hex(" "),
                replacement_bytes=replacement.hex(" "), replacement_length=len(replacement),
                return_rva=f"0x{h.rva + h.length:X}"
            ))
            continue

        aligned_offset = align_up(base_payload_offset + len(payload), 16)
        stub_rva = section_rva + aligned_offset
        stub_va = pe.image_base + stub_rva
        return_va = pe.image_base + h.rva + h.length
        stub_body = generate_plan_body(p, md, ks, site_va, stub_va,
                                       X86_OP_REG, X86_OP_IMM, X86_OP_MEM, pe=pe)
        if len(stub_body) != len(original_body):
            raise PatchError(f"Stub size changed after relocation at RVA 0x{h.rva:X}")
        return_jump = rel32_jump(stub_va + len(stub_body), return_va)
        complete_stub = stub_body + return_jump
        max_stub_size = len(original_body) + 32
        if len(complete_stub) > max_stub_size:
            raise PatchError(f"Generated stub unexpectedly large at RVA 0x{h.rva:X}")

        needed_pad = aligned_offset - (base_payload_offset + len(payload))
        if needed_pad > 0:
            payload.extend(b"\x90" * needed_pad)
        payload.extend(complete_stub)

        if p.get("cave_rva") is not None:
            cave_rva = p["cave_rva"]
            cave_off = p["cave_file_offset"]
            disp8 = cave_rva - (h.rva + 2)
            if not -128 <= disp8 <= 127:
                raise PatchError("Internal short-jump range error")
            replacement = b"\xEB" + struct.pack("<b", disp8) + b"\x90" * (h.length - 2)
            cave_detour = rel32_jump(pe.image_base + cave_rva, stub_va)
            replacement_map[p["file_offset"]] = replacement
            replacement_map[cave_off] = cave_detour
            patch_kind = f"cave_detour@0x{cave_rva:X}"
        else:
            detour = rel32_jump(site_va, stub_va)
            replacement = detour + b"\x90" * (h.length - len(detour))
            if len(replacement) != h.length:
                raise PatchError("Internal detour-size error")
            replacement_map[p["file_offset"]] = replacement
            patch_kind = "detour"

        rec = PatchRecord(
            rva=f"0x{h.rva:X}", file_offset=f"0x{p['file_offset']:X}", va=f"0x{site_va:X}",
            hits=h.hits, mnemonic=h.mnemonic.upper(), operands=p["operands"], patch_type=patch_kind,
            original_bytes=h.raw_bytes.hex(" "), original_length=h.length,
            stub_rva=f"0x{stub_rva:X}", stub_bytes=complete_stub.hex(" "),
            replacement_bytes=replacement.hex(" "), replacement_length=len(replacement),
            return_rva=f"0x{h.rva + h.length:X}"
        )
        records.append(rec)
        non_opt = analyze_stub_optimality(md, rec, p, stub_body, stub_va, return_va)
        if non_opt is not None:
            non_opt["stub_bytes_hex"] = rec.stub_bytes  # stub actual completo (con el jmp final): oraculo de verify_overrides.py
            non_opt["after_site"] = disasm_after_site(pe, md, h.rva + h.length)
            non_opt["dead_after_scan"] = dead_after_scan(pe, md, h.rva + h.length)
            non_opt["rip_target_vas"] = rip_target_vas(
                md, [it["instruction"] for it in p["cluster"]] + list(p.get("stolen_head") or [])
                + list(p.get("stolen_tail") or []), X86_OP_MEM)
            non_optimal_entries.append(non_opt)

    prog_e.done()
    for off, replacement in replacement_map.items():
        pe.data[off:off + len(replacement)] = replacement

    if payload:
        if existing_section is None:
            section = pe.add_section(bytes(payload), SECTION_NAME)
            if section["virtual_address"] != section_rva:
                raise PatchError("PE section RVA changed between planning and insertion")
        else:
            section = pe.extend_section(SECTION_NAME, base_payload_offset, bytes(payload))
    else:
        section = existing_section

    patched = bytes(pe.data)
    for rec in records:
        off = int(rec.file_offset, 16)
        expected = bytes.fromhex(rec.replacement_bytes)
        if patched[off:off + len(expected)] != expected:
            raise PatchError(f"Post-write detour verification failed at {rec.rva}")

    if section is not None:
        for item in non_optimal_entries:
            srva = parse_int(item["stub_rva"], "stub_rva")
            item["stub_file_offset"] = f"0x{section['raw_ptr'] + (srva - section['virtual_address']):X}"
    non_optimal_entries.sort(key=lambda e: (-e["hits"], -e["slow_weight"], parse_int(e["rva"], "rva")))

    new_hits = sum(p["hotspot"].hits for p in prepared)
    already_hits = sum(r["hits"] for r in already_patched_records)

    report = {
        "tool": "bmi2_hotpatcher.py",
        "version": "0.5.1",
        "input": str(input_path.resolve()),
        "output": str(output_path.resolve()),
        "input_sha256": sha256(original),
        "output_sha256": sha256(patched),
        "machine": "AMD64",
        "image_base": f"0x{pe.image_base:X}",
        "section_info": section,
        "patch_types": {
            "inline": sum(1 for x in records if x.patch_type == "inline"),
            "detour": sum(1 for x in records if x.patch_type == "detour"),
            "cave_detour": sum(1 for x in records if x.patch_type.startswith("cave_detour")),
        },
        "total_active_patches": len(records) + len(already_patched_records),
        "new_patch_count": len(records),
        "optimal_patch_count": len(records) - len(non_optimal_entries),
        "non_optimal_patch_count": len(non_optimal_entries),
        "manual_patch_count": len(manual_entries),
        "external_patch_count": len(external_hotspots),
        "already_patched_count": len(already_patched_records),
        "proactively_discovered": discovered_count,
        "source_counts": {
            "from_csv": len(csv_rvas),
            "from_address_log": len(log_rvas),
            "from_address_log_only": len(log_rvas - csv_rvas),
            "total_csv_and_log": len(csv_rvas | log_rvas),
            "discovered": discovered_count,
        },
        "logged_patched_rvas": [
            rec.rva for p, rec in zip(prepared, records)
            if any(item["hotspot"].rva not in discovered_rvas for item in p["cluster"])
        ],
        "discovered_patched_rvas": [
            rec.rva for p, rec in zip(prepared, records)
            if all(item["hotspot"].rva in discovered_rvas for item in p["cluster"])
        ],
        "logged_already_patched_rvas": [
            arec["rva"] for ah, arec in zip(already_patched_hotspots, already_patched_records)
            if ah.rva not in discovered_rvas
        ],
        "discovered_already_patched_rvas": [
            arec["rva"] for ah, arec in zip(already_patched_hotspots, already_patched_records)
            if ah.rva in discovered_rvas
        ],
        "logged_not_patched": [
            s for s in (skipped + unsupported)
            if not s.get("rva") or parse_int(s["rva"], "rva") not in discovered_rvas
        ],
        "discovered_not_patched": [
            s for s in (skipped + unsupported)
            if s.get("rva") and parse_int(s["rva"], "rva") in discovered_rvas
        ],
        "min_hits": min_hits,
        "skipped_below_min_hits": below_min_hits_count,
        "new_patched_hits": new_hits,
        "already_patched_hits": already_hits,
        "total_covered_hits": new_hits + already_hits,
        "patched": [asdict(x) for x in records],
        "already_patched": already_patched_records,
        "not_implemented": unsupported,
        "skipped": skipped,
        "non_optimal_patches": non_optimal_entries,
        "manual_patches": manual_entries,
        "llm_overrides_applied": [v for k, v in _OVERRIDES["used"].items() if k[0] == _OVERRIDES["module"]],
        "llm_overrides_unused": [f"0x{va:X}" for va in _OVERRIDES["active"]
                                 if (_OVERRIDES["module"], va) not in _OVERRIDES["used"]],
        "external_patches": [
            {
                "module": eh.module,
                "rva": f"0x{eh.rva:X}",
                "va": f"0x{eh.va:X}",
                "hits": eh.hits,
                "mnemonic": eh.mnemonic.upper(),
                "length": eh.length,
                "bytes": eh.raw_bytes.hex(" ").upper(),
                "status": eh.status or "need_external_patch",
                "reason": eh.reason or "need_external_patch",
            }
            for eh in external_hotspots
        ],
        "warnings": [
            "Static detour patcher supports RORX, SHLX, SHRX, SARX, BZHI, MULX, ANDN, and scalar VFMADD.",
            "RSP-based memory sources are compensated for trampoline stack pushes.",
            "RIP-relative and segment-overridden memory sources remain refused.",
            "Shift/rotate stubs preserve architectural flags; BZHI and ANDN set flags per Intel SDM.",
            "MULX preserves original EFLAGS and handles implicit RDX register semantics.",
            "VFMADD scalar stubs emulate FMA3 via native AVX1 vmulss + vaddss without altering CPU flags.",
            "Incremental patching is supported: existing .avx2fx sections are extended and prior patches preserved.",
            "The modified executable is unsigned; the original Authenticode certificate directory is cleared.",
            "Test the output in a disposable environment and compare behavior/performance against the unpatched build.",
        ],
    }

    hotspot_by_rva = {h.rva: h for h in hotspots}
    if _is_external_subcall:
        log_entries: dict[tuple[str, int], tuple[Hotspot, str, str, str]] = {
            k: v for k, v in log_entries_seed.items() if k[0] == self_module.lower()
        }
    else:
        log_entries = dict(log_entries_seed)
        for eh in external_hotspots:
            ekey = ((eh.module or "UNKNOWN_EXTERNAL").lower(), eh.rva)
            prior = log_entries.get(ekey)
            if prior and prior[2] in ("patched", "already_patched", "external patch done"):
                continue
            log_entries[ekey] = (eh, "external", "need_external_patch", eh.reason or "need_external_patch")

    for item in skipped:
        rva_str = item.get("rva")
        if not rva_str:
            continue
        rva_int = parse_int(rva_str, "skipped rva")
        sh = hotspot_by_rva.get(rva_int)
        if sh is None:
            continue
        reason = item.get("reason", "")
        if reason == "excluded by --exclude-range":
            st = "excluded"
        elif reason.startswith("already native AVX1"):
            st = "native_avx1"
        else:
            st = "need_manual_patch"
        log_entries[((sh.module or self_module).lower(), sh.rva)] = (sh, "none", st, reason)
    for item in unsupported:
        rva_str = item.get("rva")
        if not rva_str:
            continue
        rva_int = parse_int(rva_str, "unsupported rva")
        uh = hotspot_by_rva.get(rva_int)
        if uh is None:
            continue
        log_entries[((uh.module or self_module).lower(), uh.rva)] = (uh, "none", "not_implemented", item.get("reason", ""))
    def _site_origin(rva: int, handled_str: str) -> str:
        if rva in discovered_rvas:
            return f"discovered ({handled_str or 'SCAN'})"
        prior_ent = (
            log_entries_seed.get((self_module.lower(), rva))
            or log_entries_seed.get(("main", rva))
        )
        prior_reason = prior_ent[3] if prior_ent else ""
        if rva in csv_rvas and rva in log_rvas:
            return prior_reason if prior_reason.startswith("discovered") else "from_csv+log"
        if rva in csv_rvas:
            return "from_csv"
        if rva in log_rvas:
            return prior_reason if prior_reason.startswith("discovered") else "from_address_log"
        return handled_str or "unknown"

    for ah, arec in zip(already_patched_hotspots, already_patched_records):
        details = arec["details"]
        if details.startswith("manually patched on disk"):
            patch_kind = "manual"
        elif "short-jump cave" in details or "cave_detour" in details:
            patch_kind = "cave_detour"
        elif details.startswith("inline"):
            patch_kind = "inline"
        else:
            patch_kind = "detour"
        origin = _site_origin(ah.rva, ah.handled)
        if is_dll_target:
            log_entries[((ah.module or self_module).lower(), ah.rva)] = (
                ah, f"external_{patch_kind}", "external patch done",
                f"external patch done ({origin}; already patched: {details})",
            )
        else:
            log_entries[((ah.module or self_module).lower(), ah.rva)] = (
                ah, patch_kind, "already_patched", f"{origin}; {details}",
            )
    for p, rec in zip(prepared, records):
        for item in p["cluster"]:
            ih = item["hotspot"]
            origin = _site_origin(ih.rva, ih.handled)
            if is_dll_target:
                log_entries[((ih.module or self_module).lower(), ih.rva)] = (
                    ih, f"external_{rec.patch_type}", "external patch done",
                    f"external patch done ({origin}) -> {output_path.name}",
                )
            else:
                log_entries[((ih.module or self_module).lower(), ih.rva)] = (ih, rec.patch_type, "patched", origin)

    if _shared_log_out is not None:
        _shared_log_out.update(log_entries)

    if not dry_run:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        report_path = output_path.with_suffix(output_path.suffix + ".patch_report.json")
        out_log_path = output_path.with_suffix(output_path.suffix + ".patched_addresses.csv")

    if not _is_external_subcall:
        ext_results: list[dict] = []
        ext_by_mod: dict[str, list[Hotspot]] = {}
        for eh in external_hotspots:
            mod_key = (eh.module or "UNKNOWN_EXTERNAL").strip()
            ext_by_mod.setdefault(mod_key, []).append(eh)

        if patch_external and ext_by_mod:
            raw_dirs = [input_path.parent, output_path.parent] + list(external_dirs or [])
            search_dirs: list[Path] = []
            seen_dirs: set[Path] = set()
            for d in raw_dirs:
                try:
                    rd = d.resolve()
                except OSError:
                    rd = d
                if rd not in seen_dirs:
                    seen_dirs.add(rd)
                    search_dirs.append(d)
            for d in (external_dirs or []):
                if not d.is_dir():
                    hint = " (note: path contains '\\ '; inside quotes do not escape spaces)" if "\\ " in str(d) else ""
                    print(f"WARNING: --external-dir does not exist or is not a directory: {d}{hint}", file=sys.stderr)

            def _find_external_dll(mod_name: str) -> Path | None:
                mod_l = mod_name.lower()
                for d in search_dirs:
                    if not d.is_dir():
                        continue
                    cand = d / mod_name
                    if cand.is_file():
                        return cand
                    try:
                        for child in d.iterdir():
                            if child.is_file() and child.name.lower() == mod_l:
                                return child
                    except OSError:
                        pass
                for d in search_dirs:
                    if not d.is_dir():
                        continue
                    try:
                        for hit in d.rglob("*"):
                            if hit.is_file() and hit.name.lower() == mod_l:
                                return hit
                    except OSError:
                        pass
                return None

            for mod_name in sorted(ext_by_mod, key=str.lower):
                mod_sites = ext_by_mod[mod_name]
                mod_l = mod_name.lower()
                from_csv_cnt = sum(1 for eh in mod_sites if (mod_l, eh.rva) in ext_csv_keys)
                from_log_cnt = sum(1 for eh in mod_sites if (mod_l, eh.rva) in ext_log_keys)
                if mod_name == "UNKNOWN_EXTERNAL":
                    ext_results.append({
                        "module": mod_name,
                        "status": "not_found",
                        "from_csv": from_csv_cnt,
                        "from_address_log": from_log_cnt,
                        "detected": len(mod_sites),
                        "discovered": 0,
                        "patched": 0,
                        "already_patched": 0,
                        "not_patched": len(mod_sites),
                        "searched_dirs": [str(d) for d in search_dirs],
                    })
                    continue
                found_dll = _find_external_dll(mod_name)
                if found_dll is None:
                    ext_results.append({
                        "module": mod_name,
                        "status": "not_found",
                        "from_csv": from_csv_cnt,
                        "from_address_log": from_log_cnt,
                        "detected": len(mod_sites),
                        "discovered": 0,
                        "patched": 0,
                        "already_patched": 0,
                        "not_patched": len(mod_sites),
                        "searched_dirs": [str(d) for d in search_dirs],
                    })
                    continue
                dll_out = output_path.parent / f"{found_dll.stem}_patched{found_dll.suffix}"
                bak_path = found_dll.with_name(found_dll.name + ".bak")
                bak_status = "dry_run"
                if not dry_run:
                    if not bak_path.exists():
                        shutil.copy2(found_dll, bak_path)
                        bak_status = "created"
                    else:
                        bak_status = "already_exists"
                ext_log_collector: dict[tuple[str, int], tuple[Hotspot, str, str, str]] = {}
                saved_ov_mod, saved_ov_active = _OVERRIDES["module"], _OVERRIDES["active"]
                try:
                    ext_rep = patch_image(
                        found_dll, csv_path, dll_out, min_hits, dry_run, force=True,
                        no_tail_steal=no_tail_steal, scan_pdata=scan_pdata,
                        scan_matching=scan_matching, address_log=address_log,
                        exclude_ranges=exclude_ranges, scan_ranges=scan_ranges,
                        scan_from_log=scan_from_log, partition_gap=partition_gap,
                        scan_gaps=scan_gaps, patch_external=False,
                        target_module_override=mod_name,
                        _is_external_subcall=True,
                        _shared_log_out=ext_log_collector,
                    )
                    log_entries.update(ext_log_collector)
                    new_cnt = ext_rep["new_patch_count"]
                    already_cnt = ext_rep["already_patched_count"]
                    not_patched_items = ext_rep["skipped"] + ext_rep["not_implemented"]
                    not_patched_cnt = len(not_patched_items)
                    if new_cnt > 0:
                        mod_status = "patched"
                    elif already_cnt > 0:
                        mod_status = "already_patched"
                    else:
                        mod_status = "not_patched"
                    ext_results.append({
                        "module": mod_name,
                        "status": mod_status,
                        "input": str(found_dll),
                        "backup": str(bak_path),
                        "backup_status": bak_status,
                        "output": str(dll_out),
                        "from_csv": from_csv_cnt,
                        "from_address_log": from_log_cnt,
                        "detected": len(mod_sites),
                        "discovered": ext_rep["proactively_discovered"],
                        "patched": new_cnt,
                        "already_patched": already_cnt,
                        "not_patched": not_patched_cnt,
                        "patched_logged_addresses": ext_rep["logged_patched_rvas"],
                        "patched_discovered_addresses": ext_rep["discovered_patched_rvas"],
                        "already_patched_logged_addresses": ext_rep["logged_already_patched_rvas"],
                        "already_patched_discovered_addresses": ext_rep["discovered_already_patched_rvas"],
                        "not_patched_logged_addresses": [
                            {"rva": s.get("rva", "?"), "mnemonic": s.get("mnemonic", "?"), "reason": s.get("reason", "?")}
                            for s in ext_rep["logged_not_patched"]
                        ],
                        "not_patched_discovered_addresses": [
                            {"rva": s.get("rva", "?"), "mnemonic": s.get("mnemonic", "?"), "reason": s.get("reason", "?")}
                            for s in ext_rep["discovered_not_patched"]
                        ],
                    })
                except PatchError as exc:
                    for eh in mod_sites:
                        log_entries[(mod_name.lower(), eh.rva)] = (
                            eh, "external", "need_external_patch", f"external error: {exc}"
                        )
                    ext_results.append({
                        "module": mod_name,
                        "status": "error",
                        "input": str(found_dll),
                        "backup": str(bak_path),
                        "backup_status": bak_status,
                        "from_csv": from_csv_cnt,
                        "from_address_log": from_log_cnt,
                        "detected": len(mod_sites),
                        "discovered": 0,
                        "patched": 0,
                        "already_patched": 0,
                        "not_patched": len(mod_sites),
                        "error": str(exc),
                    })
                finally:
                    _OVERRIDES["module"] = saved_ov_mod
                    _OVERRIDES["active"] = saved_ov_active
        elif ext_by_mod:
            for mod_name in sorted(ext_by_mod, key=str.lower):
                mod_sites = ext_by_mod[mod_name]
                mod_l = mod_name.lower()
                from_csv_cnt = sum(1 for eh in mod_sites if (mod_l, eh.rva) in ext_csv_keys)
                from_log_cnt = sum(1 for eh in mod_sites if (mod_l, eh.rva) in ext_log_keys)
                already_cnt = 0
                for eh in mod_sites:
                    prior = log_entries_seed.get((mod_l, eh.rva))
                    if prior and prior[2] in ("patched", "already_patched", "external patch done"):
                        already_cnt += 1
                ext_results.append({
                    "module": mod_name,
                    "status": "not_checked_no_patch_external",
                    "from_csv": from_csv_cnt,
                    "from_address_log": from_log_cnt,
                    "detected": len(mod_sites),
                    "discovered": 0,
                    "patched": 0,
                    "already_patched": already_cnt,
                    "not_patched": len(mod_sites) - already_cnt,
                    "detected_addresses": [f"0x{eh.rva:X}" for eh in mod_sites],
                })

        if ext_results or patch_external:
            report["external_patch_summary"] = {
                "from_csv_total": sum(r.get("from_csv", 0) for r in ext_results),
                "from_address_log_total": sum(r.get("from_address_log", 0) for r in ext_results),
                "detected_total": len(external_hotspots),
                "discovered_total": sum(r.get("discovered", 0) for r in ext_results),
                "patched_total": sum(r.get("patched", 0) for r in ext_results),
                "already_patched_total": sum(r.get("already_patched", 0) for r in ext_results),
                "not_patched_total": sum(r.get("not_patched", 0) for r in ext_results),
                "modules_total": len(ext_results),
            }
            report["external_patch_results"] = ext_results

    if not dry_run:
        write_address_log(out_log_path, pe.image_base, log_entries)
        if not _is_external_subcall and address_log is not None and address_log.resolve() != out_log_path.resolve():
            write_address_log(address_log, pe.image_base, log_entries)
            report["shared_address_log_path"] = str(address_log.resolve())

        if non_optimal_entries:
            non_opt_txt_path = output_path.with_suffix(output_path.suffix + ".non_optimal_patches.txt")
            non_opt_csv_path = output_path.with_suffix(output_path.suffix + ".non_optimal_patches.csv")
            non_opt_json_path = output_path.with_suffix(output_path.suffix + ".non_optimal_patches.json")
            non_opt_txt_path.write_text(
                format_non_optimal_patches(non_optimal_entries, len(records)) + "\n",
                encoding="utf-8",
            )
            write_non_optimal_csv(non_opt_csv_path, non_optimal_entries)
            non_opt_json_path.write_text(json.dumps({
                "tool": "bmi2_hotpatcher.py",
                "version": "0.5.1",
                "input": str(input_path.resolve()),
                "output": str(output_path.resolve()),
                "image_base": f"0x{pe.image_base:X}",
                "total_patched": len(records),
                "optimal_count": len(records) - len(non_optimal_entries),
                "non_optimal_count": len(non_optimal_entries),
                "non_optimal_patches": non_optimal_entries,
            }, indent=2), encoding="utf-8")
            report["non_optimal_txt_path"] = str(non_opt_txt_path.resolve())
            report["non_optimal_csv_path"] = str(non_opt_csv_path.resolve())
            report["non_optimal_json_path"] = str(non_opt_json_path.resolve())

        report["report_path"] = str(report_path.resolve())
        report["address_log_path"] = str(out_log_path.resolve())
        output_path.write_bytes(patched)
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Patch profiler-confirmed x64 BMI1/BMI2/FMA3 instructions in a PE executable using static detours."
    )
    parser.add_argument("--exe", required=True, type=Path, help="Input AMD64 executable (original or previously patched)")
    parser.add_argument("--csv", type=Path, default=None,
                        help="Optional avx2_hotspots.csv from Profiler.h (without it, all sites are discovered by scanning)")
    parser.add_argument("--out", required=True, type=Path, help="New patched output executable path (must differ from --exe)")
    parser.add_argument("--address-log", type=Path, default=None,
                        help="Optional shared patched-addresses CSV to load/merge on input and update on output")
    parser.add_argument("--min-hits", type=int, default=1, help="Only patch sites with at least this many hits (default: 1)")
    parser.add_argument("--no-tail-steal", action="store_true",
                        help="Refuse tail-stealing for <5B sites without a nearby 0xCC cave (safer diagnostics)")
    parser.add_argument("--scan-matching", action="store_true",
                        help="Scan executable sections for other aligned occurrences of CSV instruction bytes")
    parser.add_argument("--scan-pdata", action="store_true",
                        help="(default on) Disassemble PE32+ .pdata functions to discover supported sites")
    parser.add_argument("--no-scan", action="store_true",
                        help="Disable automatic discovery (.pdata + gap sweep); patch only CSV sites")
    parser.add_argument("--gap-scan", dest="no_gap_scan", action="store_false",
                        help="Enable linear sweep of executable ranges not covered by .pdata (disabled by default; can break executables)")
    parser.add_argument("--no-gap-scan", dest="no_gap_scan", action="store_true", default=True,
                        help="Disable linear sweep of executable ranges not covered by .pdata (default: True)")
    parser.add_argument("--exclude-range", action="append", default=[],
                        help="Exclude RVA range from patching, e.g. 0x4345DB0-0x43463CC")
    parser.add_argument("--scan-range", action="append", default=[],
                        help="Limit --scan-pdata to this RVA range (repeatable), e.g. 0x25EA7-0x1B7C849F")
    parser.add_argument("--scan-from-log", action="store_true",
                        help="Limit --scan-pdata to partitions derived from RVAs in the CSV/address log")
    parser.add_argument("--partition-gap", type=lambda s: int(s, 0), default=0x400000,
                        help="Gap (bytes) that splits two partitions for --scan-from-log (default 0x400000)")
    parser.add_argument("--no-progress", action="store_true", help="Disable progress bars on stderr")
    parser.add_argument("--safe-merge", action="store_true", help=argparse.SUPPRESS)  # now the default
    parser.add_argument("--liveness", action="store_true",
                        help="Enable experimental liveness analysis (UNSAFE: can clobber registers)")
    parser.add_argument("--no-liveness", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--lahf", action="store_true",
                        help="Enable experimental LAHF/SAHF flag saving (UNSAFE)")
    parser.add_argument("--no-lahf", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--no-inline-merge", action="store_true",
                        help="Diagnostics: don't fold <5B sites into a preceding inline-patched site")
    parser.add_argument("--unsafe-merge", action="store_true",
                        help="Enable chain-merge into prior detours and multi-head steal (can break the exe)")
    parser.add_argument("--patch-external", action="store_true",
                        help="Automatically locate and patch external DLLs marked need_external_patch in CSV")
    parser.add_argument("--external-dir", action="append", type=Path, default=[],
                        help="Additional directory to search recursively for external DLLs")
    parser.add_argument("--overrides", type=Path, action="append", default=[],
                        help="verified*.json de verify_overrides.py: reemplaza el stub de esos sitios; solo se cargan "
                             "los que pasaron la verificacion (repetible; sirve tambien para las DLL externas: cada "
                             "entrada lleva su modulo)")
    parser.add_argument("--dry-run", action="store_true", help="Validate and generate report without writing to disk")
    parser.add_argument("-f", "--force", action="store_true", help="Overwrite output executable if it already exists")
    args = parser.parse_args()
    _PROGRESS_CFG["enabled"] = not args.no_progress
    _SAFE_MERGE["on"] = not args.unsafe_merge
    _NO_INLINE_MERGE["on"] = args.no_inline_merge
    _LIVENESS["on"] = args.liveness and not args.no_liveness
    _USE_LAHF["on"] = args.lahf and not args.no_lahf
    if args.overrides:
        try:
            for _ov_path in args.overrides:
                if not _ov_path.is_file():
                    raise PatchError(f"Overrides file not found: {_ov_path}")
            _n_ov = load_overrides(args.overrides)
            print(f"Loaded {_n_ov} verified stub overrides ({_OVERRIDES['rejected']} skipped: not verified or modified "
                  f"after verification)", file=sys.stderr)
        except (PatchError, OSError, ValueError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2

    try:
        if not args.exe.is_file():
            raise PatchError(f"Executable not found: {args.exe}")
        if args.csv is not None and not args.csv.is_file():
            raise PatchError(f"Profiler CSV not found: {args.csv}")
        if args.csv is None and args.no_scan:
            raise PatchError("--no-scan requires --csv (nothing to patch otherwise)")
        if args.min_hits < 0:
            raise PatchError("--min-hits cannot be negative")
        report = patch_image(
            args.exe, args.csv, args.out, args.min_hits, args.dry_run, args.force,
            no_tail_steal=args.no_tail_steal,
            scan_pdata=not args.no_scan,
            scan_gaps=(not args.no_gap_scan) and (not args.no_scan),
            scan_matching=args.scan_matching,
            address_log=args.address_log,
            exclude_ranges=args.exclude_range,
            scan_ranges=args.scan_range,
            scan_from_log=args.scan_from_log,
            partition_gap=args.partition_gap,
            patch_external=args.patch_external,
            external_dirs=args.external_dir,
        )
        sc = report.get("source_counts") or {}
        pt = report["patch_types"]
        print(
            f"\nMain patch summary ({args.exe.name}): "
            f"from_csv={sc.get('from_csv', 0)}, from_address_log={sc.get('from_address_log', 0)}, "
            f"total_logged={sc.get('total_csv_and_log', 0)}, discovered={report['proactively_discovered']} | "
            f"new={report['new_patch_count']} "
            f"(inline={pt['inline']}, detour={pt['detour']}, cave_detour={pt['cave_detour']}), "
            f"already_patched={report['already_patched_count']}, "
            f"manual={report['manual_patch_count']}, "
            f"non_optimal={report['non_optimal_patch_count']}"
        )
        ext_res = report.get("external_patch_results") or []
        if ext_res or args.patch_external:
            ext_sum = report.get("external_patch_summary") or {}
            print(
                f"\nExternal address summary: "
                f"from_csv={ext_sum.get('from_csv_total', 0)}, "
                f"from_address_log={ext_sum.get('from_address_log_total', 0)}, "
                f"total_logged={ext_sum.get('detected_total', 0)}, "
                f"discovered={ext_sum.get('discovered_total', 0)} | "
                f"patched={ext_sum.get('patched_total', 0)}, "
                f"already_patched={ext_sum.get('already_patched_total', 0)}, "
                f"not_patched={ext_sum.get('not_patched_total', 0)}"
            )
            if not ext_res:
                print("  No external module addresses detected.")

            def _fmt_addrs(addrs: list[str]) -> str:
                shown = addrs[:20]
                suffix = f" ... (+{len(addrs) - 20} more)" if len(addrs) > 20 else ""
                return ", ".join(shown) + suffix

            for er in ext_res:
                mod = er.get("module", "?")
                st = er.get("status", "?")
                print(
                    f"  - {mod}: status={st}, from_csv={er.get('from_csv', 0)}, "
                    f"from_address_log={er.get('from_address_log', 0)}, "
                    f"total_logged={er.get('detected', 0)}, discovered={er.get('discovered', 0)} | "
                    f"patched={er.get('patched', 0)}, already_patched={er.get('already_patched', 0)}, "
                    f"not_patched={er.get('not_patched', 0)}"
                )
                if er.get("input"):
                    bak_info = f"{er['backup']} ({er.get('backup_status', '')})" if er.get("backup") else "none"
                    print(f"      input={er['input']} | backup={bak_info} | output={er.get('output', '-')}")
                if st == "not_found" and er.get("searched_dirs"):
                    print(f"      searched_dirs: {', '.join(er['searched_dirs'])}")
                if er.get("error"):
                    print(f"      error: {er['error']}")
                if er.get("detected_addresses"):
                    print(f"      external logged address detected ({len(er['detected_addresses'])}): {_fmt_addrs(er['detected_addresses'])}")
                # if er.get("patched_logged_addresses"):
                #     print(f"      external logged address patched ({len(er['patched_logged_addresses'])}): {_fmt_addrs(er['patched_logged_addresses'])}")
                if er.get("patched_discovered_addresses"):
                    print(f"      external discovered address patched ({len(er['patched_discovered_addresses'])}): {_fmt_addrs(er['patched_discovered_addresses'])}")
                # if er.get("already_patched_logged_addresses"):
                #     print(f"      external logged address already patched ({len(er['already_patched_logged_addresses'])}): {_fmt_addrs(er['already_patched_logged_addresses'])}")
                if er.get("already_patched_discovered_addresses"):
                    print(f"      external discovered address already patched ({len(er['already_patched_discovered_addresses'])}): {_fmt_addrs(er['already_patched_discovered_addresses'])}")
                # if er.get("not_patched_logged_addresses"):
                #     np_strs = [f"{x['rva']} ({x['mnemonic']}: {x['reason']})" for x in er["not_patched_logged_addresses"]]
                #     print(f"      external logged address not patched ({len(np_strs)}): {_fmt_addrs(np_strs)}")
                if er.get("not_patched_discovered_addresses"):
                    np_strs = [f"{x['rva']} ({x['mnemonic']}: {x['reason']})" for x in er["not_patched_discovered_addresses"]]
                    print(f"      external discovered address not patched ({len(np_strs)}): {_fmt_addrs(np_strs)}")

        if args.dry_run:
            print("\nDRY RUN: no output executable was written.")
        else:
            print(f"\nPatched executable: {args.out}")
            print(f"Patch report: {args.out.with_suffix(args.out.suffix + '.patch_report.json')}")
            print(f"Patched address log: {args.out.with_suffix(args.out.suffix + '.patched_addresses.csv')}")
            if report.get("non_optimal_txt_path"):
                print(f"Non-optimal patches (TXT): {report['non_optimal_txt_path']}")
                print(f"Non-optimal patches (CSV): {report['non_optimal_csv_path']}")
            if args.address_log:
                print(f"Shared address log: {args.address_log}")
        return 0
    except (PatchError, OSError, ValueError, struct.error) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())


"""
python hotpatcher.py --exe ACBlackFlag.exe --csv avx2_hotspots.csv --out ACBlackFlag_patched_TEST.exe -f

python -c "import json; r=json.load(open('ACBlackFlag_patched_TEST.exe.patch_report.json')); m=[p for p in r['patched'] if '+' in p['mnemonic']]; m.sort(key=lambda x:-x['hits']); print(f'total_merged={len(m)}, nonzero_hits={sum(1 for x in m if x[\"hits\"]>0)}'); print(json.dumps([x for x in m if x['hits']>0] or m[:60], indent=2))" > merged_sites.txt
"""