import hashlib
import os
import sys
import lief

EXE_NAME = "GoWR.exe"
EXPECTED_SHA256 = "a37185685e5bf43d9e30739d5636dc7d4a07b0e05bc6eac66031d864c667ca93"
EXPECTED_IMAGEBASE = 0x140000000

BEFORE_VA = 0x14035C691
TARGET_VA = 0x14035C6C2
AFTER_VA = 0x14035C6C4

# Nearest instructions immediately before 0x14035c6c2 (0x14035c691..0x14035c6c1)
EXPECTED_BEFORE = bytes.fromhex(
    "8b 88 b8 02 00 00 "        # 14035c691: MOV ECX, dword ptr [RAX + 0x2b8]
    "c1 e9 0c "                 # 14035c697: SHR ECX, 0xc
    "f6 c1 01 "                 # 14035c69a: TEST CL, 0x1
    "75 18 "                    # 14035c69d: JNZ LAB_14035c6b7
    "4c 8d 85 10 01 00 00 "     # 14035c69f: LEA R8, [RBP + 0x110]
    "48 8d 15 5b 43 a0 01 "     # 14035c6a6: LEA RDX, [s_FMA_%s_141d60a08]
    "48 8d 4c 24 38 "           # 14035c6ad: LEA RCX, [RSP + 0x38]
    "e8 09 1a 00 00 "           # 14035c6b2: CALL FUN_14035e0c0
    "40 84 f6 "                 # 14035c6b7: TEST SIL, SIL
    "48 8b b4 24 90 04 00 00"   # 14035c6ba: MOV RSI, qword ptr [RSP + 0x490]
)

# Exact target instruction at 0x14035c6c2 (2 bytes: 74 1c -> eb 1c)
EXPECTED_TARGET = bytes.fromhex("74 1c")          # 14035c6c2: JZ LAB_14035c6e0
EXPECTED_PATCHED_TARGET = bytes.fromhex("eb 1c")  # 14035c6c2: JMP LAB_14035c6e0
PATCH_BYTES = [0xEB]                              # Patch opcode 0x74 (JZ) -> 0xEB (JMP)

# Nearest instructions immediately after 0x14035c6c2 (0x14035c6c4..0x14035c70d)
EXPECTED_AFTER = bytes.fromhex(
    "e8 57 40 b3 00 "           # 14035c6c4: CALL FUN_140e90720
    "48 8b 54 24 38 "           # 14035c6c9: MOV RDX, qword ptr [RSP + 0x38]
    "41 b9 00 00 04 00 "        # 14035c6ce: MOV R9D, 0x40000
    "4c 8d 80 68 02 00 00 "     # 14035c6d4: LEA R8, [RAX + 0x268]
    "e9 9a 02 00 00 "           # 14035c6db: JMP LAB_14035c97a
    "33 d2 "                    # 14035c6e0: XOR EDX, EDX
    "48 8d 8d 60 01 00 00 "     # 14035c6e2: LEA RCX, [RBP + 0x160]
    "41 b8 0a 02 00 00 "        # 14035c6e9: MOV R8D, 0x20a
    "e8 90 2f 3a 01 "           # 14035c6ef: CALL VCRUNTIME140.DLL::memset
    "48 85 db "                 # 14035c6f4: TEST RBX, RBX
    "75 50 "                    # 14035c6f7: JNZ LAB_14035c749
    "33 c9 "                    # 14035c6f9: XOR ECX, ECX
    "ff 15 ef 09 9e 01 "        # 14035c6fb: CALL qword ptr [KERNEL32.DLL::GetModuleHandleA]
    "41 b8 04 01 00 00 "        # 14035c701: MOV R8D, 0x104
    "48 8d 95 60 01 00 00"      # 14035c707: LEA RDX, [RBP + 0x160]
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

    # 1. Check SHA-256 (warn on mismatch, continue to instruction verification)
    actual_sha256 = compute_sha256(EXE_NAME)
    sha_matched = actual_sha256 == EXPECTED_SHA256.lower()
    if sha_matched:
        print(f"[+] {EXE_NAME} SHA-256 verified: {actual_sha256}")
    else:
        print(f"\n\n\n[!] WARNING: {EXE_NAME} SHA-256 mismatch!")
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
        print(f"[-] Target at 0x{TARGET_VA:x} is already patched (eb 1c).")
        sys.exit(1)
    if actual_target != EXPECTED_TARGET:
        fail_mismatch("Exact target instruction", TARGET_VA, actual_target, EXPECTED_TARGET)

    actual_after = read_va(binary, AFTER_VA, len(EXPECTED_AFTER))
    if actual_after != EXPECTED_AFTER:
        fail_mismatch("Nearest following instructions", AFTER_VA, actual_after, EXPECTED_AFTER)

    print(
        f"[+] Exact instruction (0x{TARGET_VA:x}: 74 1c) and nearest "
        f"instructions (0x{BEFORE_VA:x}..0x{AFTER_VA + len(EXPECTED_AFTER) - 1:x}) verified."
    )

    # 4. Patch address 0x14035c6c2: change 0x74 (JZ) to 0xEB (JMP) and verify in memory
    binary.patch_address(TARGET_VA, PATCH_BYTES)
    patched_check = read_va(binary, TARGET_VA, len(EXPECTED_PATCHED_TARGET))
    if patched_check != EXPECTED_PATCHED_TARGET:
        print(
            f"[-] Post-patch memory verification failed at 0x{TARGET_VA:x}: "
            f"got {patched_check.hex(' ')}, expected {EXPECTED_PATCHED_TARGET.hex(' ')}"
        )
        sys.exit(1)

    # 5. Build and write back
    config = lief.PE.Builder.config_t()
    builder = lief.PE.Builder(binary, config)
    builder.build()
    builder.write(EXE_NAME)

    if sha_matched:
        print(f"[+] Successfully changed 0x74 (JZ) to 0xEB (JMP) at 0x{TARGET_VA:x}!")
    else:
        print(
            f"[+] Successfully changed 0x74 (JZ) to 0xEB (JMP) at 0x{TARGET_VA:x} "
            "(patched despite SHA-256 mismatch warning — instructions matched)!"
        )
    print("[+] CPU check bypassed!")


if __name__ == "__main__":
    main()