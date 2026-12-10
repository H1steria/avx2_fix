#!/usr/bin/env python3
"""
surgical_patch_acbf.py - Dedicated Surgical Patch Tool for ACBlackFlag.exe
=========================================================================
Target: ACBlackFlag_patched_optimized.exe / ACBlackFlag.exe
Architecture: x86-64 (AMD64 PE32+)

Surgically resolves unhandled manual patch addresses with non-zero hits:
  1. RVA 0x1E4CCFD (VPACKSSDW, Hits: 1057) - Retargets prior .avx2fx stub exit jump
  2. RVA 0x13BD97B9 (VPCMPEQD, Hits: 17)   - Multi-instruction head-steal detour

Zero external dependencies: uses only Python standard library modules.
"""

from __future__ import annotations

import argparse
import os
import shutil
import struct
import sys
from pathlib import Path

# ==============================================================================
# HARDCODED SURGICAL PATCH DEFINITIONS & RELOCATION METRICS
# ==============================================================================

IMAGE_BASE = 0x140000000

# Patch Site #001: RVA 0x1E4CCFD (VPACKSSDW, Hits: 1057)
PATCH_001_RVA = 0x1E4CCFD
PATCH_001_VA = IMAGE_BASE + PATCH_001_RVA
PATCH_001_FILE_OFF = 0x1E4C2FD
PATCH_001_ORIG_BYTES = bytes([0xC5, 0xFD, 0x6B, 0xED])  # vpackssdw ymm5, ymm0, ymm5
PATCH_001_RETURN_VA = 0x141E4CD01

# Preceding instruction to 0x1E4CCFD: RVA 0x1E4CCF7 (VPERMQ)
PREV_001_RVA = 0x1E4CCF7
PREV_001_VA = IMAGE_BASE + PREV_001_RVA
PREV_001_FILE_OFF = 0x1E4C2F7
PREV_001_ORIG_BYTES = bytes([0xC4, 0xE3, 0xFD, 0x00, 0xED, 0x55])  # vpermq ymm5, ymm5, 0x55

# AVX1 emulation body for vpackssdw ymm5, ymm0, ymm5 (59 bytes)
# Uses XMM14 and XMM15 as scratch registers, properly spilled and restored.
VPACKSSDW_AVX1_STUB_BODY = bytes([
    0x48, 0x8D, 0x64, 0x24, 0xC0,        # lea rsp, [rsp - 0x40]
    0xC5, 0x7C, 0x11, 0x3C, 0x24,        # vmovups [rsp], ymm15
    0xC5, 0x7C, 0x11, 0x74, 0x24, 0x20,  # vmovups [rsp + 0x20], ymm14
    0xC4, 0xC3, 0x7D, 0x19, 0xC7, 0x01,  # vextractf128 xmm15, ymm0, 1
    0xC4, 0xC3, 0x7D, 0x19, 0xEE, 0x01,  # vextractf128 xmm14, ymm5, 1
    0xC4, 0x41, 0x01, 0x6B, 0xFE,        # vpackssdw xmm15, xmm15, xmm14
    0xC5, 0xF9, 0x6B, 0xED,              # vpackssdw xmm5, xmm0, xmm5
    0xC4, 0xC3, 0x55, 0x18, 0xEF, 0x01,  # vinsertf128 ymm5, ymm5, xmm15, 1
    0xC5, 0x7C, 0x10, 0x3C, 0x24,        # vmovups ymm15, [rsp]
    0xC5, 0x7C, 0x10, 0x74, 0x24, 0x20,  # vmovups ymm14, [rsp + 0x20]
    0x48, 0x8D, 0x64, 0x24, 0x40         # lea rsp, [rsp + 0x40]
])

# Combined emulation body if 0x1E4CCF7 is unpatched (73 bytes total body)
# vpermq ymm5, ymm5, 0x55 (qword 1 broadcast) + vpackssdw ymm5, ymm0, ymm5
VPERMQ_BROADCAST_Q1_AVX1 = bytes([
    0xC5, 0xF0, 0x12, 0xED,              # vmovhlps xmm5, xmm5, xmm5 (q1 -> q0)
    0xC5, 0xFA, 0x12, 0xED,              # vmovddup xmm5, xmm5       (broadcast q0 to xmm5)
    0xC4, 0xE3, 0x55, 0x18, 0xED, 0x01   # vinsertf128 ymm5, ymm5, xmm5, 1 (broadcast to ymm5)
])


# Patch Site #002: RVA 0x13BD97B9 (VPCMPEQD, Hits: 17)
# Stolen head: RVA 0x13BD97B4 (vmovdqu ymmword ptr [rcx + 8], ymm0, 5B)
PATCH_002_HEAD_RVA = 0x13BD97B4
PATCH_002_HEAD_VA = IMAGE_BASE + PATCH_002_HEAD_RVA
PATCH_002_HEAD_FILE_OFF = 0x126603B4
PATCH_002_TARGET_RVA = 0x13BD97B9
PATCH_002_TARGET_FILE_OFF = 0x126603B9
PATCH_002_RETURN_VA = 0x153BD97BD

# 9-byte sequence: [vmovdqu (5B)] + [vpcmpeqd (4B)]
PATCH_002_COMBINED_ORIG_BYTES = bytes([
    0xC5, 0xFE, 0x7F, 0x41, 0x08,        # vmovdqu ymmword ptr [rcx + 8], ymm0
    0xC5, 0xFD, 0x76, 0xC0               # vpcmpeqd ymm0, ymm0, ymm0
])

# Stub body for Site #002 (15 bytes)
# Stolen instruction + AVX1 all-ones generation
PATCH_002_STUB_BODY = bytes([
    0xC5, 0xFE, 0x7F, 0x41, 0x08,        # vmovdqu ymmword ptr [rcx + 8], ymm0 (stolen head)
    0xC5, 0xF9, 0x76, 0xC0,              # vpcmpeqd xmm0, xmm0, xmm0          (emulated)
    0xC4, 0xE3, 0x7D, 0x18, 0xC0, 0x01   # vinsertf128 ymm0, ymm0, xmm0, 1    (emulated)
])


# ==============================================================================
# PE PARSING AND SECTION MANIPULATION INTERNALS
# ==============================================================================

class PESurgicalContext:
    def __init__(self, buffer: bytearray):
        self.data = buffer
        self._parse()

    def _u16(self, off: int) -> int:
        return struct.unpack_from("<H", self.data, off)[0]

    def _u32(self, off: int) -> int:
        return struct.unpack_from("<I", self.data, off)[0]

    def _u64(self, off: int) -> int:
        return struct.unpack_from("<Q", self.data, off)[0]

    def _w16(self, off: int, val: int) -> None:
        struct.pack_into("<H", self.data, off, val)

    def _w32(self, off: int, val: int) -> None:
        struct.pack_into("<I", self.data, off, val)

    def _parse(self) -> None:
        if len(self.data) < 0x40 or self.data[:2] != b"MZ":
            raise ValueError("Input image is not a valid MZ executable.")

        self.pe_off = self._u32(0x3C)
        if self.data[self.pe_off:self.pe_off + 4] != b"PE\0\0":
            raise ValueError("PE signature verification failed.")

        coff_off = self.pe_off + 4
        self.machine = self._u16(coff_off)
        self.num_sections = self._u16(coff_off + 2)
        self.opt_size = self._u16(coff_off + 16)
        self.opt_off = coff_off + 20

        self.magic = self._u16(self.opt_off)
        if self.machine != 0x8664 or self.magic != 0x20B:
            raise ValueError(f"Unsupported architecture (Machine=0x{self.machine:X}, Magic=0x{self.magic:X}).")

        self.image_base = self._u64(self.opt_off + 24)
        self.section_alignment = self._u32(self.opt_off + 32)
        self.file_alignment = self._u32(self.opt_off + 36)
        self.size_of_image = self._u32(self.opt_off + 56)
        self.size_of_headers = self._u32(self.opt_off + 60)

        self.sec_table_off = self.opt_off + self.opt_size
        self.sections: list[dict] = []

        for i in range(self.num_sections):
            off = self.sec_table_off + i * 40
            name = bytes(self.data[off:off + 8]).split(b"\0", 1)[0].decode("latin-1", "replace")
            vsize, vaddr, raw_size, raw_ptr = struct.unpack_from("<IIII", self.data, off + 8)
            characteristics = self._u32(off + 36)
            self.sections.append({
                "index": i,
                "name": name,
                "header_offset": off,
                "virtual_size": vsize,
                "virtual_address": vaddr,
                "raw_size": raw_size,
                "raw_ptr": raw_ptr,
                "characteristics": characteristics,
            })

    def get_section(self, name: str) -> dict | None:
        for sec in self.sections:
            if sec["name"] == name:
                return sec
        return None

    def allocate_stub(self, payload: bytes, align: int = 16) -> tuple[int, int, int]:
        """
        Allocates space for a stub inside the .avx2fx section.
        Returns: (stub_rva, stub_va, stub_file_offset)
        """
        sec = self.get_section(".avx2fx")
        if not sec:
            raise RuntimeError(".avx2fx section not found. Ensure binary was processed by hotpatcher.")

        alloc_offset = (sec["virtual_size"] + (align - 1)) & ~(align - 1)
        new_vsize = alloc_offset + len(payload)
        new_raw_size = (new_vsize + (self.file_alignment - 1)) & ~(self.file_alignment - 1)

        # Extend raw buffer if virtual allocation exceeds raw storage
        required_len = sec["raw_ptr"] + new_raw_size
        if len(self.data) < required_len:
            self.data.extend(b"\x00" * (required_len - len(self.data)))

        # Update section header
        self._w32(sec["header_offset"] + 8, new_vsize)
        if new_raw_size > sec["raw_size"]:
            self._w32(sec["header_offset"] + 16, new_raw_size)
            sec["raw_size"] = new_raw_size
            # Update SizeOfImage
            new_size_of_image = (sec["virtual_address"] + new_vsize + (self.section_alignment - 1)) & ~(self.section_alignment - 1)
            self._w32(self.opt_off + 56, new_size_of_image)
            self.size_of_image = new_size_of_image

        sec["virtual_size"] = new_vsize

        stub_rva = sec["virtual_address"] + alloc_offset
        stub_va = self.image_base + stub_rva
        stub_file_off = sec["raw_ptr"] + alloc_offset

        # Copy stub payload into section
        self.data[stub_file_off:stub_file_off + len(payload)] = payload
        return stub_rva, stub_va, stub_file_off


# ==============================================================================
# SURGICAL RELOCATION AND BRANCH CALCULATION
# ==============================================================================

def make_rel32_jump(src_va: int, dst_va: int) -> bytes:
    """Encodes a standard 5-byte JMP rel32 (0xE9 disp32)."""
    disp = dst_va - (src_va + 5)
    if not (-(1 << 31) <= disp < (1 << 31)):
        raise OverflowError(f"rel32 jump displacement out of range: 0x{src_va:X} -> 0x{dst_va:X} (disp={disp})")
    return b"\xE9" + struct.pack("<i", disp)


def apply_surgical_patches(ctx: PESurgicalContext, verbose: bool = True) -> list[str]:
    log: list[str] = []

    # --------------------------------------------------------------------------
    # SURGICAL PATCH #001: RVA 0x1E4CCFD (VPACKSSDW)
    # --------------------------------------------------------------------------
    if verbose:
        print("[*] Inspecting Site #001: RVA 0x1E4CCFD (VPACKSSDW, Hits: 1057)...")

    curr_bytes_001 = bytes(ctx.data[PATCH_001_FILE_OFF:PATCH_001_FILE_OFF + 4])
    prev_bytes_001 = bytes(ctx.data[PREV_001_FILE_OFF:PREV_001_FILE_OFF + 6])

    if curr_bytes_001 == b"\x90\x90\x90\x90":
        msg = f"[!] Site #001 (RVA 0x{PATCH_001_RVA:X}) already patched (NOPed)."
        print(msg)
        log.append(msg)
    elif curr_bytes_001 != PATCH_001_ORIG_BYTES:
        raise ValueError(
            f"Integrity check failed at Site #001 (0x{PATCH_001_RVA:X}): "
            f"expected {PATCH_001_ORIG_BYTES.hex()}, found {curr_bytes_001.hex()}"
        )
    else:
        # Determine strategy based on state of RVA 0x1E4CCF7
        if prev_bytes_001[0] == 0xE9:
            # Case A: 0x1E4CCF7 is a detour to .avx2fx. Retarget exit jump.
            prev_disp = struct.unpack_from("<i", prev_bytes_001, 1)[0]
            prior_stub_va = (PREV_001_VA + 5) + prev_disp
            prior_stub_rva = prior_stub_va - ctx.image_base

            sec_avx2fx = ctx.get_section(".avx2fx")
            if not sec_avx2fx:
                raise RuntimeError(".avx2fx section missing for exit retargeting.")

            prior_stub_off = sec_avx2fx["raw_ptr"] + (prior_stub_rva - sec_avx2fx["virtual_address"])

            # Scan stub for JMP 0x141E4CCFD
            exit_jmp_off = -1
            target_dest_va = PATCH_001_VA
            for scan_idx in range(prior_stub_off, prior_stub_off + 128):
                if ctx.data[scan_idx] == 0xE9:
                    disp = struct.unpack_from("<i", ctx.data, scan_idx + 1)[0]
                    cur_ins_va = ctx.image_base + sec_avx2fx["virtual_address"] + (scan_idx - sec_avx2fx["raw_ptr"])
                    if (cur_ins_va + 5 + disp) == target_dest_va:
                        exit_jmp_off = scan_idx
                        break

            if exit_jmp_off == -1:
                raise RuntimeError(f"Could not locate exit jump returning to 0x{target_dest_va:X} in prior stub.")

            # Allocate new VPACKSSDW stub
            stub_rva, stub_va, stub_file_off = ctx.allocate_stub(b"\x00" * (len(VPACKSSDW_AVX1_STUB_BODY) + 5))
            final_jmp = make_rel32_jump(stub_va + len(VPACKSSDW_AVX1_STUB_BODY), PATCH_001_RETURN_VA)
            full_stub = VPACKSSDW_AVX1_STUB_BODY + final_jmp
            ctx.data[stub_file_off:stub_file_off + len(full_stub)] = full_stub

            # Retarget prior stub exit jump to our new stub
            cur_exit_ins_va = ctx.image_base + sec_avx2fx["virtual_address"] + (exit_jmp_off - sec_avx2fx["raw_ptr"])
            new_retarget_disp = stub_va - (cur_exit_ins_va + 5)
            struct.pack_into("<i", ctx.data, exit_jmp_off + 1, new_retarget_disp)

            # NOP out the 4 bytes at 0x1E4CCFD
            ctx.data[PATCH_001_FILE_OFF:PATCH_001_FILE_OFF + 4] = b"\x90\x90\x90\x90"

            msg = (
                f"[+] Site #001 (0x{PATCH_001_RVA:X}) RESOLVED via prior stub retarget:\n"
                f"    - Prior stub exit jump at 0x{cur_exit_ins_va:X} retargeted -> 0x{stub_va:X}\n"
                f"    - VPACKSSDW stub installed at RVA 0x{stub_rva:X} (FileOff 0x{stub_file_off:X})\n"
                f"    - Site 0x{PATCH_001_RVA:X} padded with 4x NOPs"
            )
            if verbose:
                print(msg)
            log.append(msg)

        elif prev_bytes_001 == PREV_001_ORIG_BYTES:
            # Case B: 0x1E4CCF7 is unpatched. Perform 10-byte coalesced head-steal.
            combined_body = VPERMQ_BROADCAST_Q1_AVX1 + VPACKSSDW_AVX1_STUB_BODY
            stub_rva, stub_va, stub_file_off = ctx.allocate_stub(b"\x00" * (len(combined_body) + 5))
            final_jmp = make_rel32_jump(stub_va + len(combined_body), PATCH_001_RETURN_VA)
            full_stub = combined_body + final_jmp
            ctx.data[stub_file_off:stub_file_off + len(full_stub)] = full_stub

            detour_bytes = make_rel32_jump(PREV_001_VA, stub_va) + b"\x90\x90\x90\x90\x90"
            ctx.data[PREV_001_FILE_OFF:PREV_001_FILE_OFF + 10] = detour_bytes

            msg = (
                f"[+] Site #001 (0x{PATCH_001_RVA:X}) RESOLVED via 10B head-steal detour:\n"
                f"    - Detour placed at 0x{PREV_001_RVA:X} (FileOff 0x{PREV_001_FILE_OFF:X})\n"
                f"    - Combined VPERMQ+VPACKSSDW stub installed at 0x{stub_va:X}"
            )
            if verbose:
                print(msg)
            log.append(msg)
        else:
            raise ValueError(f"Unexpected bytes at 0x{PREV_001_RVA:X}: {prev_bytes_001.hex()}")

    # --------------------------------------------------------------------------
    # SURGICAL PATCH #002: RVA 0x13BD97B9 (VPCMPEQD)
    # --------------------------------------------------------------------------
    if verbose:
        print("[*] Inspecting Site #002: RVA 0x13BD97B9 (VPCMPEQD, Hits: 17)...")

    curr_9bytes_002 = bytes(ctx.data[PATCH_002_HEAD_FILE_OFF:PATCH_002_HEAD_FILE_OFF + 9])

    if curr_9bytes_002[0] == 0xE9 and curr_9bytes_002[5:] == b"\x90\x90\x90\x90":
        msg = f"[!] Site #002 (RVA 0x{PATCH_002_TARGET_RVA:X}) already patched (detoured)."
        print(msg)
        log.append(msg)
    elif curr_9bytes_002 != PATCH_002_COMBINED_ORIG_BYTES:
        raise ValueError(
            f"Integrity check failed at Site #002 (0x{PATCH_002_HEAD_RVA:X}-0x{PATCH_002_TARGET_RVA:X}): "
            f"expected {PATCH_002_COMBINED_ORIG_BYTES.hex()}, found {curr_9bytes_002.hex()}"
        )
    else:
        # Allocate stub for Site #002: 15-byte body + 5-byte return jump
        stub_rva, stub_va, stub_file_off = ctx.allocate_stub(b"\x00" * (len(PATCH_002_STUB_BODY) + 5))
        final_jmp = make_rel32_jump(stub_va + len(PATCH_002_STUB_BODY), PATCH_002_RETURN_VA)
        full_stub = PATCH_002_STUB_BODY + final_jmp
        ctx.data[stub_file_off:stub_file_off + len(full_stub)] = full_stub

        # Encode 9-byte detour: E9 <disp32> + 4x NOPs
        detour_ins = make_rel32_jump(PATCH_002_HEAD_VA, stub_va)
        detour_replacement = detour_ins + b"\x90\x90\x90\x90"
        ctx.data[PATCH_002_HEAD_FILE_OFF:PATCH_002_HEAD_FILE_OFF + 9] = detour_replacement

        msg = (
            f"[+] Site #002 (0x{PATCH_002_TARGET_RVA:X}) RESOLVED via 9B multi-instruction head-steal:\n"
            f"    - Stole head 0x{PATCH_002_HEAD_RVA:X} (vmovdqu) + site 0x{PATCH_002_TARGET_RVA:X} (vpcmpeqd)\n"
            f"    - Detour at 0x{PATCH_002_HEAD_RVA:X} (FileOff 0x{PATCH_002_HEAD_FILE_OFF:X}) -> 0x{stub_va:X}\n"
            f"    - VPCMPEQD all-ones stub installed at RVA 0x{stub_rva:X} (FileOff 0x{stub_file_off:X})\n"
            f"    - Returns cleanly to 0x{PATCH_002_RETURN_VA:X}"
        )
        if verbose:
            print(msg)
        log.append(msg)

    return log


# ==============================================================================
# CLI ENTRY POINT
# ==============================================================================

def main() -> int:
    parser = argparse.ArgumentParser(
        description="Surgical Python patch tool for ACBlackFlag unhandled edge-case AVX2 instructions."
    )
    parser.add_argument("--exe", required=True, type=Path, help="Path to ACBlackFlag_patched_optimized.exe")
    parser.add_argument("--out", type=Path, default=None, help="Output path (default: overwrite input with backup)")
    parser.add_argument("--dry-run", action="store_true", help="Perform integrity checks and relocation math without writing")
    parser.add_argument("--force", action="store_true", help="Force overwrite if output file exists")

    args = parser.parse_args()

    input_exe: Path = args.exe
    if not input_exe.is_file():
        print(f"[-] Error: Target executable not found: {input_exe}", file=sys.stderr)
        return 1

    output_exe: Path = args.out if args.out else input_exe

    print("================================================================================")
    print("SURGICAL POST-HOTPATCH REPAIR TOOL - ACBlackFlag.exe")
    print("================================================================================")
    print(f"[*] Reading image: {input_exe}")

    raw_data = bytearray(input_exe.read_bytes())
    try:
        ctx = PESurgicalContext(raw_data)
        print(f"[*] PE32+ Validated | ImageBase: 0x{ctx.image_base:X} | Sections: {len(ctx.sections)}")
        patch_log = apply_surgical_patches(ctx, verbose=True)
    except Exception as exc:
        print(f"\n[-] PATCH INTEGRITY ERROR: {exc}", file=sys.stderr)
        return 2

    if args.dry_run:
        print("\n[!] DRY-RUN complete: All integrity checks and relocations succeeded. No bytes written.")
        return 0

    # Create backup before modification
    if output_exe == input_exe:
        backup_path = input_exe.with_suffix(input_exe.suffix + ".bak")
        if not backup_path.exists():
            shutil.copy2(input_exe, backup_path)
            print(f"[*] Backup created: {backup_path}")

    output_exe.parent.mkdir(parents=True, exist_ok=True)
    output_exe.write_bytes(ctx.data)
    print(f"\n[+] SUCCESS: Surgically patched binary saved to: {output_exe}")
    print(f"[+] Total manual hotspots resolved: {len(patch_log)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())