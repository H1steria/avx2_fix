import lief

EXE_NAME = "ACBlackFlag.exe"

binary = lief.PE.parse(EXE_NAME)

# Patch BOTH bytes of the 2-byte JZ instruction (74 05 -> 90 90)
target_va = 0x1458d7650
binary.patch_address(target_va, [0x90, 0x90])

# 3. Create the configuration for modern LIEF
config = lief.PE.Builder.config_t()

# 4. Build and write back
builder = lief.PE.Builder(binary, config)
builder.build()
builder.write(EXE_NAME)

print("[+] Successfully changed")
print("[+] CPU check bypassed!")
