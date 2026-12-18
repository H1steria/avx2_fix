import hashlib
import os
import sys
import lief

EXE_NAME = "ACBlackFlag.exe"
EXPECTED_SHA256 = "19920f34bb2fac814023ee3c27f0ceca1872e80a2aafb37c092c419fff77cc0d"
EXPECTED_IMAGEBASE = 0x140000000

FUNC_START_VA = 0x1458D7640
BEFORE_VA = 0x1458D7641
TARGET_VA = 0x1458D7650
AFTER_VA = 0x1458D7652

# Nearest instructions immediately before 0x1458d7650 (0x1458d7641..0x1458d764f)
EXPECTED_BEFORE = bytes.fromhex(
    "83 ec 28 "          # 1458d7641: SUB ESP, 0x28 (body of SUB RSP, 0x28)
    "b9 80 00 00 00 "    # 1458d7644: MOV ECX, 0x80
    "e8 32 00 00 00 "    # 1458d7649: CALL SUB_1458d7680
    "84 c0"              # 1458d764e: TEST AL, AL
)

# Exact target instruction at 0x1458d7650
EXPECTED_TARGET = bytes.fromhex("74 05")  # 1458d7650: JZ LAB_1458d7657
PATCH_BYTES = [0x90, 0x90]               # NOP; NOP

# Nearest instructions immediately after 0x1458d7650 (0x1458d7652..0x1458d767f)
EXPECTED_AFTER = bytes.fromhex(
    "48 83 c4 28 "           # 1458d7652: ADD RSP, 0x28
    "c3 "                    # 1458d7656: RET
    "48 8d 15 b0 22 8e 04 "  # 1458d7657: LEA RDX, [0x14a1b990e]
    "4c 8d 05 c7 e4 8d 04 "  # 1458d765e: LEA R8, [0x14a1b5b2c]
    "31 c9 "                 # 1458d7665: XOR ECX, ECX
    "41 b9 10 00 04 00 "     # 1458d7667: MOV R9D, 0x40010
    "ff 15 0d 13 97 04 "     # 1458d766d: CALL qword ptr [DAT_14a248980]
    "b9 01 00 00 00 "        # 1458d7673: MOV ECX, 0x1
    "ff 15 3a 17 97 04 "     # 1458d7678: CALL qword ptr [DAT_14a248db8]
    "cc cc"                  # 1458d767e: INT3; INT3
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
        print("[!] Expected code is not present at this address (wrong file or different build). Refusing to patch.\n\n\n")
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

    # 1. Check SHA-256 (warn on mismatch, continue to instruction verification)
    actual_sha256 = compute_sha256(EXE_NAME)
    sha_matched = actual_sha256 == EXPECTED_SHA256.lower()
    if sha_matched:
        print(f"[+] SHA-256 verified: {actual_sha256}")
    else:
        print("\n\n\n[!] WARNING: ACBlackFlag.exe SHA-256 mismatch!")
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

    # 3. Verify function start byte (0x48 for SUB RSP,0x28 or 0xc3 if RET)
    prologue_byte = read_va(binary, FUNC_START_VA, 1)[0]
    if prologue_byte not in (0x48, 0xC3):
        print(
            f"[-] Unexpected byte at function start 0x{FUNC_START_VA:x}: "
            f"0x{prologue_byte:02x} (expected 0x48 or 0xc3). Refusing to patch."
        )
        sys.exit(1)
    if prologue_byte == 0xC3:
        print(f"[!] Note: 0x{FUNC_START_VA:x} is 0xC3 (RET), matching provided disassembly.")

    # 4. Verify nearest instructions before & after, plus exact target bytes
    actual_before = read_va(binary, BEFORE_VA, len(EXPECTED_BEFORE))
    if actual_before != EXPECTED_BEFORE:
        fail_mismatch("Nearest preceding instructions", BEFORE_VA, actual_before, EXPECTED_BEFORE)

    actual_target = read_va(binary, TARGET_VA, len(EXPECTED_TARGET))
    if actual_target == bytes(PATCH_BYTES):
        print(f"[-] Target at 0x{TARGET_VA:x} is already patched (90 90).")
        sys.exit(1)
    if actual_target != EXPECTED_TARGET:
        fail_mismatch("Exact target instruction", TARGET_VA, actual_target, EXPECTED_TARGET)

    actual_after = read_va(binary, AFTER_VA, len(EXPECTED_AFTER))
    if actual_after != EXPECTED_AFTER:
        fail_mismatch("Nearest following instructions", AFTER_VA, actual_after, EXPECTED_AFTER)

    print(
        f"[+] Exact instruction (0x{TARGET_VA:x}: 74 05) and nearest "
        f"instructions (0x{FUNC_START_VA:x}..0x{AFTER_VA + len(EXPECTED_AFTER) - 1:x}) verified."
    )

    # 5. Apply patch and verify in-memory before writing
    binary.patch_address(TARGET_VA, PATCH_BYTES)
    patched_check = read_va(binary, TARGET_VA, len(PATCH_BYTES))
    if patched_check != bytes(PATCH_BYTES):
        print(f"[-] Post-patch memory verification failed at 0x{TARGET_VA:x}!")
        sys.exit(1)

    # 6. Build and write back
    config = lief.PE.Builder.config_t()
    builder = lief.PE.Builder(binary, config)
    builder.build()
    builder.write(EXE_NAME)

    if sha_matched:
        print("[+] Successfully changed")
    else:
        print("[+] Successfully changed (patched despite SHA-256 mismatch warning — instructions matched)")
    print("[+] CPU check bypassed!")


if __name__ == "__main__":
    main()