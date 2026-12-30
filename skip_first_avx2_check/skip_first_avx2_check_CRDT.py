import hashlib
import os
import sys
import shutil
import lief

SHA_EXE_NAME = "CrimsonDesert.exe"
EXE_NAME = "CrimsonDesert_temp.exe"
OUTPUT_NAME = "CrimsonDesert_patched.exe"
EXPECTED_SHA256 = "010ebdfb6f67326d4e55c18da4f98875f8bf94ded4854896203c946dd31527e8"
EXPECTED_IMAGEBASE = 0x140000000

BEFORE_VA = 0x144473BD7
TARGET_VA = 0x144473BDE
AFTER_VA = 0x144473BFD

# Immediate context before the three CPU-feature checks.
EXPECTED_BEFORE = bytes.fromhex(
    "44 89 05 72 9d b4 02"  # 144473bd7: MOV [DAT_146fbd950], R8D
)

# Full three-check CPU gate at 0x144473bde..0x144473bfc.
# Preserve TEST/BT instructions and NOP all three conditional rejection branches.
EXPECTED_TARGET = bytes.fromhex(
    "41 f6 c0 20 "             # TEST R8B, 0x20 (first feature)
    "0f 84 5e 01 00 00 "        # JZ unsupported-CPU handler
    "41 f6 c0 40 "             # TEST R8B, 0x40 (AVX2)
    "0f 84 54 01 00 00 "        # JZ unsupported-CPU handler
    "41 0f ba e0 0f "           # BT R8D, 0xf (third feature)
    "0f 83 49 01 00 00"         # JNC unsupported-CPU handler
)
EXPECTED_PATCHED_TARGET = bytes.fromhex(
    "41 f6 c0 20 "
    "90 90 90 90 90 90 "
    "41 f6 c0 40 "
    "90 90 90 90 90 90 "
    "41 0f ba e0 0f "
    "90 90 90 90 90 90"
)
PATCH_BYTES = list(EXPECTED_PATCHED_TARGET)

# First instruction immediately after the three CPU checks.
EXPECTED_AFTER = bytes.fromhex(
    "e8 9e ae 27 fd"  # 144473bfd: CALL thunk_FUN_14a92be00
)


def compute_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def format_sections(binary: lief.PE.Binary) -> str:
    imagebase = binary.optional_header.imagebase
    lines = []
    for s in binary.sections:
        start_va = imagebase + s.virtual_address
        v_end = start_va + s.virtual_size
        r_end = start_va + s.sizeof_raw_data
        lines.append(
            f"      - {s.name or '<unnamed>':<8} "
            f"VA: 0x{start_va:x}..0x{v_end:x} "
            f"(raw end: 0x{r_end:x})"
        )
    return "\n".join(lines) if lines else "      <no sections>"


def read_va(binary: lief.PE.Binary, va: int, size: int) -> bytes:
    imagebase = binary.optional_header.imagebase
    rva = va - imagebase
    if rva < 0:
        print(
            f"[-] Address 0x{va:x} is below ImageBase 0x{imagebase:x}; "
            f"{EXE_NAME} is not the expected executable."
        )
        sys.exit(1)

    sec = binary.section_from_rva(rva)
    if sec is None:
        print(
            f"[-] Target address 0x{va:x} (RVA 0x{rva:x}) does not exist in any PE section "
            f"of {EXE_NAME}."
        )
        print("[!] Likely a wrong executable, packed binary, or unsupported game build. Refusing to patch.")
        print("    Available PE sections:")
        print(format_sections(binary))
        sys.exit(1)

    sec_start_va = imagebase + sec.virtual_address
    sec_raw_end_va = sec_start_va + sec.sizeof_raw_data
    sec_virt_end_va = sec_start_va + sec.virtual_size
    if va + size > sec_raw_end_va or va + size > sec_virt_end_va:
        print(
            f"[-] Target address 0x{va:x}..0x{va + size:x} ({size} bytes) overflows section "
            f"'{sec.name}' in {EXE_NAME}."
        )
        print(
            f"    Section '{sec.name}' mapped VA: 0x{sec_start_va:x}..0x{sec_virt_end_va:x} "
            f"(raw data ends at 0x{sec_raw_end_va:x})"
        )
        print("[!] Expected code is not present at this address (wrong file or different build). Refusing to patch.")
        sys.exit(1)

    try:
        data = bytes(binary.get_content_from_virtual_address(va, size))
    except Exception as exc:
        print(f"[-] Failed reading {size} bytes at 0x{va:x} (section '{sec.name}'): {exc}")
        sys.exit(1)

    if len(data) != size:
        print(
            f"[-] Short read at 0x{va:x} (section '{sec.name}'): "
            f"got {len(data)} bytes, expected {size} (unreadable or truncated section data)."
        )
        sys.exit(1)
    return data


def fail_mismatch(label: str, va: int, actual: bytes, expected: bytes) -> None:
    print(f"[-] {label} mismatch at 0x{va:x}! Refusing to patch.")
    print(f"    Expected: {expected.hex(' ')}")
    print(f"    Actual:   {actual.hex(' ')}")
    sys.exit(1)


def main() -> None:
    if not os.path.isfile(EXE_NAME):
        print(f"[-] File not found: {EXE_NAME}")
        sys.exit(1)

    # 1. Check SHA-256 only on CrimsonDesert.exe (warn on missing/mismatch, continue to instruction verification)
    if not os.path.isfile(SHA_EXE_NAME):
        print(f"\n\n\n[!] WARNING: {SHA_EXE_NAME} not found; skipping SHA-256 check.")
        print(f"    Expected: {EXPECTED_SHA256}")
        print("[!] Continuing to check exact and nearest instructions...\n\n\n")
    else:
        actual_sha256 = compute_sha256(SHA_EXE_NAME)
        sha_matched = actual_sha256 == EXPECTED_SHA256.lower()
        if sha_matched:
            print(f"[+] {SHA_EXE_NAME} SHA-256 verified: {actual_sha256}")
        else:
            print(f"\n\n\n[!] WARNING: {SHA_EXE_NAME} SHA-256 mismatch!")
            print(f"    Expected: {EXPECTED_SHA256}")
            print(f"    Actual:   {actual_sha256}")
            print("[!] The game was only tested with the expected SHA, this patch may not work for your exe")
            print("[!] Continuing to check exact and nearest instructions...\n\n\n")

    # 2. Parse PE and verify ImageBase
    binary = lief.PE.parse(EXE_NAME)
    if binary is None:
        print(f"[-] Failed to parse PE file: {EXE_NAME}")
        sys.exit(1)

    imagebase = binary.optional_header.imagebase
    if imagebase != EXPECTED_IMAGEBASE:
        print(
            f"[-] ImageBase mismatch: 0x{imagebase:x} "
            f"(expected 0x{EXPECTED_IMAGEBASE:x}). Refusing to patch."
        )
        sys.exit(1)

    # 3. Verify nearest instructions before & after, plus exact target instruction
    actual_before = read_va(binary, BEFORE_VA, len(EXPECTED_BEFORE))
    if actual_before != EXPECTED_BEFORE:
        fail_mismatch("Nearest preceding instructions", BEFORE_VA, actual_before, EXPECTED_BEFORE)

    actual_target = read_va(binary, TARGET_VA, len(EXPECTED_TARGET))
    if actual_target == EXPECTED_PATCHED_TARGET:
        print(f"[-] All three CPU rejection branches at 0x{TARGET_VA:x} are already NOPed.")
        sys.exit(1)
    if actual_target != EXPECTED_TARGET:
        fail_mismatch("Exact target instruction", TARGET_VA, actual_target, EXPECTED_TARGET)

    actual_after = read_va(binary, AFTER_VA, len(EXPECTED_AFTER))
    if actual_after != EXPECTED_AFTER:
        fail_mismatch("Nearest following instructions", AFTER_VA, actual_after, EXPECTED_AFTER)

    print(
        f"[+] Three CPU-check branches at 0x{TARGET_VA:x} and surrounding "
        f"instructions (0x{BEFORE_VA:x}..0x{AFTER_VA + len(EXPECTED_AFTER) - 1:x}) verified."
    )

    # 4. Resolve the verified VA to its raw file offset; do not rebuild this custom PE.
    rva = TARGET_VA - imagebase
    sec = binary.section_from_rva(rva)
    if sec is None:
        print(f"[-] Target RVA 0x{rva:x} is not mapped to a PE section.")
        sys.exit(1)

    delta = rva - sec.virtual_address
    if delta < 0 or delta + len(PATCH_BYTES) > sec.sizeof_raw_data:
        print(f"[-] Patch range exceeds raw data for section '{sec.name}'. Refusing to patch.")
        sys.exit(1)

    raw_offset = sec.pointerto_raw_data + delta
    if raw_offset + len(PATCH_BYTES) > os.path.getsize(EXE_NAME):
        print("[-] Calculated patch range exceeds the input file. Refusing to patch.")
        sys.exit(1)

    with open(EXE_NAME, "rb") as src:
        src.seek(raw_offset)
        disk_bytes = src.read(len(EXPECTED_TARGET))
    if disk_bytes != EXPECTED_TARGET:
        fail_mismatch("On-disk CPU-check block", TARGET_VA, disk_bytes, EXPECTED_TARGET)

    # 5. Preserve the original and patch a separate output executable.
    shutil.copy2(EXE_NAME, OUTPUT_NAME)
    with open(OUTPUT_NAME, "r+b") as out:
        out.seek(raw_offset)
        written = out.write(bytes(PATCH_BYTES))
        out.flush()
        os.fsync(out.fileno())
        if written != len(PATCH_BYTES):
            print("[-] Incomplete patch write. Refusing to report success.")
            sys.exit(1)
        out.seek(raw_offset)
        patched_check = out.read(len(EXPECTED_PATCHED_TARGET))

    if patched_check != EXPECTED_PATCHED_TARGET:
        print(
            f"[-] Post-write verification failed at file offset 0x{raw_offset:x}: "
            f"got {patched_check.hex(' ')}, expected {EXPECTED_PATCHED_TARGET.hex(' ')}"
        )
        sys.exit(1)

    print(f"[+] All three CPU rejection branches bypassed in {OUTPUT_NAME}.")
    print("[+] Original executable left unchanged.")


if __name__ == "__main__":
    main()