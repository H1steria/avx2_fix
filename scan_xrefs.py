import mmap
import struct
import sys

from capstone import Cs, CS_ARCH_X86, CS_MODE_64
from capstone.x86_const import X86_OP_MEM, X86_REG_RIP

CHUNK = 1024 * 1024


def read(fmt, data, offset):
    return struct.unpack_from(fmt, data, offset)[0]


def main():
    if len(sys.argv) != 3:
        print("Usage: python scan_xrefs_safe.py FILE TARGET_VA")
        return

    filename = sys.argv[1]
    target = int(sys.argv[2], 0)

    with open(filename, "rb") as f:
        with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:

            if mm[:2] != b"MZ":
                raise ValueError("Not a PE executable")

            pe = read("<I", mm, 0x3C)

            if mm[pe:pe + 4] != b"PE\0\0":
                raise ValueError("Invalid PE signature")

            sections = read("<H", mm, pe + 6)
            optional_size = read("<H", mm, pe + 20)
            optional = pe + 24

            if read("<H", mm, optional) != 0x20B:
                raise ValueError("Expected a 64-bit PE executable")

            image_base = read("<Q", mm, optional + 24)

            print(f"Image base: 0x{image_base:X}")
            print(f"Target VA:  0x{target:X}")
            print(f"Target RVA: 0x{target - image_base:X}")

            if target < image_base:
                raise ValueError("Target below image base")

            md = Cs(CS_ARCH_X86, CS_MODE_64)
            md.detail = True
            md.skipdata = True

            section_table = optional + optional_size
            matches = 0

            for i in range(sections):
                s = section_table + i * 40

                name = mm[s:s + 8].split(b"\0")[0].decode(
                    errors="replace"
                )

                virtual_size, rva, raw_size, raw_ptr = (
                    struct.unpack_from("<IIII", mm, s + 8)
                )

                characteristics = read("<I", mm, s + 36)

                # Scan every PE section marked IMAGE_SCN_MEM_EXECUTE.
                if not (characteristics & 0x20000000):
                    continue

                print(
                    f"Scanning {name}: "
                    f"RVA=0x{rva:X}, "
                    f"RAW={raw_size:,}, "
                    f"VA=0x{image_base + rva:X}"
                )

                if raw_size == 0:
                    continue

                if raw_ptr + raw_size > len(mm):
                    print(f"Skipping invalid section: {name}")
                    continue

                print(f"\nScanning {name}: {raw_size:,} bytes")

                pos = 0

                while pos < raw_size:
                    budget = min(CHUNK, raw_size - pos)
                    length = min(budget + 15, raw_size - pos)

                    block = mm[
                        raw_ptr + pos:
                        raw_ptr + pos + length
                    ]

                    start_va = image_base + rva + pos
                    boundary = start_va + budget
                    next_pos = 0

                    for ins in md.disasm(block, start_va):

                        if ins.address >= boundary:
                            break

                        next_pos = ins.address - start_va + ins.size

                        # Capstone SKIPDATA pseudo-instructions have ID 0.
                        if ins.id == 0:
                            continue

                        for op in ins.operands:
                            if op.type != X86_OP_MEM:
                                continue

                            if op.mem.base != X86_REG_RIP:
                                continue

                            destination = (
                                ins.address + ins.size + op.mem.disp
                            )

                            if destination == target:
                                matches += 1

                                print("\nREFERENCE FOUND")
                                print(f"Address: 0x{ins.address:X}")
                                print(f"Bytes: {ins.bytes.hex(' ')}")
                                print(
                                    f"Instruction: "
                                    f"{ins.mnemonic} {ins.op_str}"
                                )

                        next_pos = (
                            ins.address - start_va + ins.size
                        )

                    if next_pos == 0:
                        next_pos = budget

                    pos += next_pos

            print(f"\nTotal references: {matches}")


if __name__ == "__main__":
    main()