import argparse
import os
import sys
import lief

def main():
    parser = argparse.ArgumentParser(
        description="Inject a DLL import into a PE executable using LIEF."
    )
    # Positional argument for the target EXE
    parser.add_argument(
        "exe", 
        help="Path to the target executable (e.g., GoWR.exe)"
    )
    # Optional argument to avoid overwriting the original file
    parser.add_argument(
        "-o", "--output", 
        help="Output path for the modified executable (defaults to overwriting input)"
    )
    # Optional customizations
    parser.add_argument(
        "--dll", 
        default="avx2_fix.dll", 
        help="DLL name to add (default: avx2_fix.dll)"
    )
    parser.add_argument(
        "--func", 
        default="InitAvxFix", 
        help="Function name to import (default: InitAvxFix)"
    )

    args = parser.parse_args()

    input_path = args.exe
    output_path = args.output if args.output else input_path

    # Verify input file exists
    if not os.path.isfile(input_path):
        print(f"[-] Error: File '{input_path}' not found.", file=sys.stderr)
        sys.exit(1)

    print(f"[*] Parsing PE binary: {input_path}")
    binary = lief.PE.parse(input_path)
    if binary is None:
        print(f"[-] Error: Failed to parse '{input_path}' as a PE file.", file=sys.stderr)
        sys.exit(1)

    # 1. Add the custom DLL and entry function
    print(f"[*] Adding import: {args.dll} -> {args.func}")
    custom_dll = binary.add_import(args.dll)
    custom_dll.add_entry(args.func)

    # 2. Configure LIEF to rebuild imports
    config = lief.PE.Builder.config_t()
    config.imports = True

    # 3. Build and write the new binary
    print("[*] Rebuilding PE binary...")
    builder = lief.PE.Builder(binary, config)
    builder.build()
    builder.write(output_path)

    print(f"[+] Success! Saved to '{output_path}' with '{args.dll}' in its import table.")

if __name__ == "__main__":
    main()