import argparse
import os
import struct
import sys
import lief


def pe_checksum(path: str) -> int:
    data = bytearray(open(path, "rb").read())
    pe_off = struct.unpack_from("<I", data, 0x3C)[0]
    checksum_off = pe_off + 24 + 64
    struct.pack_into("<I", data, checksum_off, 0)

    # Pad to even length if needed
    if len(data) % 2:
        data.append(0)

    csum = 0
    for (word,) in struct.iter_unpack("<H", data):
        csum += word
        csum = (csum & 0xFFFF) + (csum >> 16)
    csum = (csum & 0xFFFF) + (csum >> 16)
    return (csum + len(data) - (1 if os.path.getsize(path) % 2 else 0)) & 0xFFFFFFFF


def main():
    parser = argparse.ArgumentParser(
        description="Inject a DLL import into a PE executable using LIEF."
    )
    parser.add_argument("exe", help="Path to the target executable")
    parser.add_argument(
        "-o", "--output",
        help="Output path for the modified executable (defaults to overwriting input)",
    )
    parser.add_argument(
        "--dll",
        default="avx2_fix.dll",
        help="DLL name to add (default: avx2_fix.dll)",
    )
    parser.add_argument(
        "--func",
        default="InitAvxFix",
        help="Function name to import (default: InitAvxFix)",
    )
    parser.add_argument(
        "--strip-overlay",
        action="store_true",
        help="Do not copy overlay bytes (use only if the overlay is purely the signature)",
    )
    args = parser.parse_args()

    input_path = args.exe
    output_path = args.output if args.output else input_path

    if not os.path.isfile(input_path):
        print(f"[-] Error: File '{input_path}' not found.", file=sys.stderr)
        sys.exit(1)

    if "/" in args.dll or "\\" in args.dll:
        print(
            f"[!] Warning: DLL name '{args.dll}' contains a path separator. "
            "Windows usually expects a bare filename (e.g., avx2_fix.dll) placed beside the EXE."
        )

    print(f"[*] Parsing PE binary: {input_path}")
    binary = lief.PE.parse(input_path)
    if binary is None:
        print(f"[-] Error: Failed to parse '{input_path}' as a PE file.", file=sys.stderr)
        sys.exit(1)

    # 1. Clear the Authenticode certificate directory (invalidated by modification)
    cert_dir = binary.cert_dir
    if cert_dir is not None and (cert_dir.rva != 0 or cert_dir.size != 0):
        print(f"[*] Clearing certificate directory (offset={cert_dir.rva:#x}, size={cert_dir.size:#x})")
        cert_dir.rva = 0
        cert_dir.size = 0

    # 2. Add the custom DLL and entry function
    print(f"[*] Adding import: {args.dll} -> {args.func}")
    custom_dll = binary.add_import(args.dll)
    custom_dll.add_entry(args.func)

    # 3. Configure LIEF to rebuild imports
    config = lief.PE.Builder.config_t()
    config.imports = True
    if args.strip_overlay:
        config.overlay = False

    # 4. Build and write the new binary
    print("[*] Rebuilding PE binary...")
    builder = lief.PE.Builder(binary, config)
    builder.build()
    builder.write(output_path)

    # 5. Update OptionalHeader checksum in place
    new_csum = pe_checksum(output_path)
    with open(output_path, "r+b") as f:
        f.seek(0x3C)
        pe_off = struct.unpack("<I", f.read(4))[0]
        f.seek(pe_off + 24 + 64)
        f.write(struct.pack("<I", new_csum))
    print(f"[*] Updated PE checksum to {new_csum:#x}")

    print(f"[+] Success! Saved to '{output_path}' with '{args.dll}' in its import table.")


if __name__ == "__main__":
    main()