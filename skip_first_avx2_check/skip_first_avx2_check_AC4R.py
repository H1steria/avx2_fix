# skip_first_avx2_check.py
import lief

EXE_NAME = "ACBlackFlag.exe"

# 1. Open the GoWR.exe that already has avx2_fix.dll imported
binary = lief.PE.parse(EXE_NAME)

# 2. Patch address 0x14035c6c2: change 0x74 (JZ) to 0xEB (JMP)
target_va = 0x1458d7650
binary.patch_address(target_va, [0x90])

# 3. Create the configuration for modern LIEF
config = lief.PE.Builder.config_t()

# 4. Build and write back
builder = lief.PE.Builder(binary, config)
builder.build()
builder.write(EXE_NAME)

print("[+] Successfully changed")
print("[+] CPU check bypassed!")
