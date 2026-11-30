import lief

EXE_NAME = "GoWR.exe"

# 1. Parse the PE binary
binary = lief.PE.parse(EXE_NAME)

# 2. Add the custom DLL and entry function
custom_dll = binary.add_import("avx2_fix.dll")
custom_dll.add_entry("InitAvxFix")

# 3. Create the configuration for modern LIEF
config = lief.PE.Builder.config_t()
config.imports = True   # Instructs LIEF to rebuild and patch the import directory

# 4. Build and write
builder = lief.PE.Builder(binary, config)
builder.build()
builder.write(EXE_NAME)

print("[+] GoWR.exe created with avx2_fix.dll in its import table!")