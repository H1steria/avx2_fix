## Tested games:

| [Assassin's Creed<br>Black Flag Resynced](https://youtu.be/yQWH16lBkLY) | [God of war Ragnarok](https://youtu.be/AYx9KoRxnwc) |
| :---: | :---: |
| <a href="https://youtu.be/yQWH16lBkLY"><img src="https://img.youtube.com/vi/yQWH16lBkLY/hqdefault.jpg" alt="Watch the video" width="250"></a> | <a href="https://youtu.be/AYx9KoRxnwc"><img src="https://img.youtube.com/vi/AYx9KoRxnwc/hqdefault.jpg" alt="Watch the video" width="250"></a> |

---

# AVX2 / FMA3 / BMI2 Compatibility & Hotpatching Framework

A hybrid dynamic emulation and offline static hotpatching toolkit that enables modern x86-64 executables (such as games compiled for Haswell/Zen or newer) containing **AVX2, FMA3, BMI1, BMI2, F16C, and LZCNT/TZCNT** instructions to run on older microarchitectures (e.g., Intel Sandy Bridge, Ivy Bridge, or older AMD CPUs) lacking native hardware support.

---

## Architecture Overview

Running modern binaries on legacy microarchitectures faces two major hurdles:
1. **Startup CPUID Checks:** Hardcoded feature tests immediately abort process execution.
2. **Missing Instructions (`#UD` Faults & Silent Aliasing):**
   - Unrecognized opcodes raise `STATUS_ILLEGAL_INSTRUCTION` (`0xC000001D`).
   - Hardware instructions like `LZCNT` and `TZCNT` do not always fault on older architectures; instead, they **silently execute as `BSR` and `BSF`**, producing differing zero-input flags and return values that cause logic errors and null-pointer crashes.

This framework solves these issues using a two-tier approach, plus an optional third tier that refines the
generated stubs and can never apply a change that has not been proven equivalent by execution:

```
                  +---------------------------------------------------+
                  |                 Target Executable                 |
                  +---------------------------------------------------+
                                            |
                         Bypass startup check (CPUID / JZ)
                                            |
                  +-------------------------v-------------------------+
                  |            avx2_fix.dll (Injected via IAT)         |
                  |  - Silent-Alias Trapping (LZCNT/TZCNT -> UD2)     |
                  |  - Vectored Exception Handler (VEH) Emulation     |
                  |  - Instruction Profiler & CSV Logger              |
                  +---------------------------------------------------+
                                            |
                                 avx2_hotspots.csv
                                            |
                  +-------------------------v-------------------------+
                  |            hotpatcher.py (Static Engine)          |
                  |  - In-place opcode rewriting (inline AVX1)        |
                  |  - rel32 Detours & Code Caves into .avx2fx        |
                  |  - Head / Tail Stealing & Block Coalescing        |
                  +---------------------------------------------------+
                                            |
                  +-------------------------v-------------------------+
                  |         Patched Binary (Near-Zero Overhead)        |
                  +---------------------------------------------------+
```

1. **Dynamic Tier (`avx2_fix.dll`):** A Vectored Exception Handler (VEH) catches `#UD` faults, dynamically decodes and emulates missing vector and bitwise operations in software, traps silent aliases, and profiles hot execution paths into CSV reports.
2. **Static Tier (`hotpatcher.py`):** An offline binary patcher that consumes execution profiles and PE function data (`.pdata`), replacing emulated instructions with optimized inline AVX1/x86-64 equivalents or fast trampoline detours located in a newly appended `.avx2fx` section.
3. **Refinement Tier (optional, a single file: `llm_patch_pack.py`):** Takes the sites the static tier could not patch optimally (*non-optimal*) or at all (*manual*), lets an LLM **propose** better stubs, and then **executes every proposal against an oracle** on thousands of random and edge-case CPU states. Only proposals that match bit-for-bit are fed back to `hotpatcher.py` through `--overrides`. A wrong LLM answer is discarded; the worst case is "no improvement", never a broken binary.

```
 hotpatcher.py --> *.non_optimal_patches.json / *.manual_patches.json
        |
        v   llm_patch_pack.py pack      (compact batches, no LLM trust)
   LLM proposes stubs  (JSON)
        |
        v   llm_patch_pack.py check     (schema, assembles, rip@ sanity -> native differential execution, STRICT)
 verified.json --> hotpatcher.py --overrides verified.json   (only verified + unmodified stubs load)
```

---

## File Manifest & Explanations

### 1. Dynamic Emulation & Runtime Profiler

#### `dllmain.cpp`
The core runtime library compiled into `avx2_fix.dll`.
- **VEH Handler (`Avx2VehHandler`):** Hooks into the Windows Vectored Exception Handling chain to catch `STATUS_ILLEGAL_INSTRUCTION` (`#UD`) and `STATUS_ACCESS_VIOLATION` (`#AV`).
- **High-Performance Architecture:**
  - **Lock-Free Instruction Cache:** Caches decoded instruction sites (`DecodeSiteCached`) with an 8192-slot atomic hash table to eliminate recurring Zydis disassembly overhead on repeated faults.
  - **Optimized XState & FMA Lookup:** Uses thread-local YMM hi-register context caching, process-wide feature mask caching, and a precomputed static lookup table for all 48 FMA3 instruction variants.
- **Universal Emulators:**
  - **FMA3 (All 48 combinations):** Emulates `VFMADD*`, `VFMSUB*`, `VFNMADD*`, `VFNMSUB*`, `VFMADDSUB*`, and `VFMSUBADD*` across scalar and packed single/double precision formats (132, 213, and 231 variants).
  - **F16C Conversions:** Converts half-precision FP16 to FP32 (`VCVTPH2PS`) and vice-versa (`VCVTPS2PH`).
  - **AVX2 Integer & Permutations:** Emulates 256-bit SIMD integer math, unpacks, pack saturations, variable vector shifts (`VPSLLVD`, `VPSRAVD`), broadcasts, permutations (`VPERMD`, `VPERMPS`, `VPERMQ`), and sign/zero-extensions (`VPMOVZX*`, `VPMOVSX*`).
  - **AVX2 VSIB Gather:** Emulates indexed vector gather instructions (`VGATHER*`, `VPGATHER*`).
  - **Fault-Tolerant Masked Moves (`VMASKMOV*`, `VPMASKMOV*`):** Traps `#AV` and emulates masked loads/stores using page-boundary memory probing (`SafeProbeAddress`) to avoid unmapped memory faults.
  - **BMI1 / BMI2 / MOVBE:** Software fallbacks for `RORX`, `SARX`, `SHLX`, `SHRX`, `MULX`, `PEXT`, `PDEP`, `ANDN`, `BZHI`, `BLSI`, `BLSMSK`, `BLSR`, `LZCNT`, `TZCNT`, and `MOVBE`.
- **Silent-Alias Trap Scanner:** At startup, scans immutable code sections (`.text`, `.impdata`) within strictly valid `.pdata` function bounds (skipping GAP areas and RWX packer sections like VMProtect). Rewrites `LZCNT` and `TZCNT` with `UD2` (`0F 0B`) instructions to prevent silent execution as `BSR`/`BSF` on older CPUs, logging all patched sites into `avx2_patch.log`.
- **Multi-Module & External DLL Resolution:** Dynamically detects whether faulting instructions originate from the main executable or external loaded modules (e.g., third-party DLLs). Labels external faults with `need_external_patch` for direct hotpatching.
- **Diagnostics & Crash Dumps:** On unhandled exceptions or crashes, writes `avx2_crash.txt` containing a structured summary, crashing function disassembly, non-#UD exception history ring buffer (last 64 entries), chronological emulation trace buffer (last 256 hits), Win64 stack unwinding (`RtlVirtualUnwind`), raw stack dump, nearby patch inspection (+/- 0x400 bytes), and vector register dumps.

#### `AddressResolver.h`
A lightweight disassembly utility header:
- Resolves complex x86-64 effective memory addresses (`[base + index*scale + disp]`) directly from a Zydis-decoded memory operand (`ZydisDecodedOperandMem`) and the active CPU thread context (`PCONTEXT`).
- Supports RIP-relative addressing and transparently extracts architectural 64-bit general-purpose register values.

#### `Profiler.h`
A thread-safe profiling subsystem embedded inside `avx2_fix.dll`:
- Tracks unique execution faults by RVA, mnemonic, instruction length, raw bytes, originating module name, handling status, and reason.
- **Multi-Module Tracking:** Automatically resolves external module names and relative offsets via `GetModuleHandleExA`, storing external hits separately (`m_extSites`) with case-insensitive module keys.
- **CSV Format:** Exports hotspots in an expanded 10-column schema:
  `HitCount,RVA,VA,Handled,Mnemonic,Length,Bytes,Module,Status,Reason`.
- **Asynchronous Auto-Flush Thread:** Flushes dirty profiling metrics to `avx2_hotspots.csv` at configurable intervals without blocking fault emulation, signaling an immediate flush upon discovering unhandled instructions or new external modules.
- **Configuration (`avx2_fix.ini`):** Supports `EnableCsvLog`, `LongTermMode`, `FlushIntervalMs`, and `FullTrace` (captures full pre/post GPR & YMM register states for chronological diffs in crash dumps).

---

### 2. Static Binary Hotpatching

#### `hotpatcher.py`
The primary offline patching engine:
- Consumes `avx2_hotspots.csv` (or scans `.pdata` proactively) and rewrites target binary instructions to remove software emulation overhead entirely.
- **Inline Translation:** Translates 256-bit instructions that have identical AVX1 encodings and sizes directly in-place (e.g., `VPXOR` $\rightarrow$ `VXORPS`, `VPOR` $\rightarrow$ `VORPS`, `VPAND` $\rightarrow$ `VANDPS`, `VPBLENDD` $\rightarrow$ `VBLENDPS`, `VINSERTI128` $\rightarrow$ `VINSERTF128`).
- **Trampoline Detours (`.avx2fx`):** For instructions requiring larger replacements than the original byte length:
  - Appends a new PE code section named `.avx2fx` (or extends an existing one).
  - Inserts 5-byte relative jumps (`E9 rel32`) at the site, branching to synthesized stubs in `.avx2fx`, then jumping back.
- **Micro-instruction Handling (< 5 bytes):**
  - **Code Caves:** Locates unused padding bytes (`0xCC` / `0x90`) within short-jump range (`EB rel8`) to bridge into a 5-byte detour.
  - **Block Coalescing:** Groups contiguous instructions into a single detour macro-block.
  - **Tail / Head Stealing:** Borrows preceding or trailing instructions into the detour stub to satisfy the 5-byte minimum jump size.
- Generates a detailed JSON patch report (`*.patch_report.json`) and exports addresses needing manual attention (`*.manual_patches.txt`).
- **Report files.** Every run writes, next to `--out` (name = `<out file name>.<suffix>`), the files below. Each external DLL patched with `--patch-external` gets its own full set under `<dll>_patched.dll.<suffix>`.

  | Suffix | Content |
  |---|---|
  | `.patch_report.json` | Everything patched/skipped, plus `llm_overrides_applied` (with the previous stub, for auditing/undo) and `llm_overrides_unused` |
  | `.patched_addresses.csv` | Address log of patched sites |
  | `.manual_patches.txt` / `.json` | Sites that could not be patched safely (human guide / machine-readable) |
  | `.non_optimal_patches.txt` / `.csv` / `.json` | Patched sites whose stub still costs something (spills, internal branches, ...) |

- **Data recorded for the refinement tier** (read-only, it never changes the generated stubs): for every non-optimal entry `after_site` (the 14 instructions that run after the stub returns), `rip_target_vas` (absolute VAs of the original `[rip+disp]` operands), `stub_bytes_hex` (the exact current stub, used as the verification oracle) and `dead_after_scan` (informational only, see warning below); for every manual entry `rip_target_vas` and `dead_after_scan`.
- **`--overrides verified.json`** (repeatable): replaces the stub of the listed sites by the verified one. Overrides are keyed by *module name + VA*, so one file can carry entries for the main executable and for external DLLs. Entries without `verification.passed`, or whose stub text no longer matches the SHA-256 recorded at verification time, are skipped (there is no flag to bypass this). Works for single sites, coalesced blocks and tail-stolen plans, and for mnemonics the patcher does not implement (manual patches).
- **Unsafe flags - do not use them in a production run:** `--liveness`, `--lahf` and `--unsafe-merge` are experimental and can clobber registers or break the executable. The refinement tier does **not** need them. Note that `dead_after_scan` is just a report of the same straight-line analysis; the verifier ignores it unless you explicitly pass `--trust-liveness` (not recommended).

#### `findings.MD`
Engineering post-mortem documenting critical bug fixes applied to `hotpatcher.py`:
- **Scratch YMM Preservation:** Fixes register corruption in lane-split operations where saving only the lower 128 bits (`XMM`) cleared the upper 128 bits of live `YMM` registers upon execution of AVX instructions. Scratch stores now preserve full 256-bit `YMM` states.
- **RSP Adjustments with RIP Bases:** Accounts for stack pointer modifications (`+8` byte shift) when emitting synthetic RIP-relative address loads.
- **Keystone Engine Hex Literal Bug:** Corrects bit-shift immediate formatting. In Intel syntax mode, Keystone treats bare integer literals as hexadecimal; shifts previously assembled as `31` and `63` were being interpreted as `0x31` (49) and `0x63` (99), shifting all bits to zero. Literals are now explicitly formatted as `0x1F` and `0x3F`.

---

### 3. Binary Diagnostics & Analysis

#### `csv_analyzer.py`
A visual side-by-side CSV comparator built with Tkinter and Pandas:
- Compares profiler outputs across runs (e.g., `run1.csv` vs. `run2.csv`).
- Displays differences in hit counts, mnemonics, byte representations, and addresses.
- Features multi-column sorting, regex/hex search, address-range filters, and persistent row highlighting for instruction delta verification.

#### `diagnose_skips.py`
A diagnostic utility used when `hotpatcher.py` cannot safely patch an instruction site:
- Analyzes sites marked as skipped due to branch targets or short lengths.
- Scans executable sections for incoming `rel32` calls, relative jumps, and jump tables pointing inside candidate patch spans.
- Evaluates backwards and forwards instruction boundaries to determine if a safe detour span can be constructed or if manual redirection/VEH fallback is mandatory.

#### `verify_pe.py`
A PE integrity verification tool:
- Validates PE headers, section alignments, raw data offsets, `SizeOfImage`, and optional header checksum integrity.
- Confirms that newly added or expanded sections (like `.avx2fx`) conform to the PE32+ loader specification without overlapping adjacent data structures.

---

### 4. PE Loader Injection & Tooling

#### `avx2_fix.dll_to_PE_Imports.py`
A deployment script that uses `LIEF` to inject `avx2_fix.dll` into the PE Import Table:
- Adds `avx2_fix.dll` with entry point `InitAvxFix` to the import directory of the target binary.
- Rebuilds and relocates the PE Import Directory table, ensuring the DLL is loaded automatically by the Windows OS loader at process initialization.

#### `skip_first_avx2_check.py`
A patch utility designed to bypass hardcoded CPUID/feature checks in target executables:
- Uses `LIEF` to overwrite conditional jump instructions (e.g., changing `JZ` to `NOP`s or `JMP`) at verified validation sites, preventing early process termination prior to VEH initialization.

#### `mingw-w64-x86_64.cmake`
A CMake toolchain file configured for cross-compiling `avx2_fix.dll` from Linux or POSIX environments targeting 64-bit Windows (`x86_64-w64-mingw32`).

### 5. LLM-Assisted Refinement
#### `llm_patch_pack.py`
Pure-JSON tool (no regex, no text scraping) with two sub-commands:
- **`pack`** reads `*.non_optimal_patches.json` / `*.manual_patches.json` (any number of files, any number of modules) and writes ready-to-paste prompts `packs/batch_NNNN.txt`, plus `index.json` and `overview.json`. Each entry is reduced to what the LLM needs (instruction, original bytes, current stub, `after_site`, `rip_target_vas`, reason/branch constraints for manual sites). Entries are grouped by class and ordered by hits so the hot sites go first.
  Useful options: `--min-hits N`, `--min-weight N`, `--skip-tags COALESCED_OR_STOLEN`, `--module Physics.dll`, `--limit N`, `--max-items`, `--max-chars`, `--mode class` (full stub only for the first entry of each class; saves tokens on large runs).
- **`check`** validates the LLM answer **and verifies it by execution in the same run** (no intermediate file), writing `verified.json`. Validation: known `module`+`rva`, `action` is `replace`/`skip`, the stub assembles (Keystone), no `ret`, no raw `[rip +- n]`, every `rip@` target lies inside the original operand. Verification (see below) runs on every surviving `replace`. Anything rejected by validation **or** failing verification goes to `verified.rejected.json` (with the reason), so only those can be re-sent to the LLM.

**Token-saving answers.** The prompt asks the LLM not to repeat shared fields: entries with the same `module`, `action` and `note` (and, for `replace`, the identical `stub_asm`) are written once with an `rvas` list. Entries the LLM does not mention are treated as `skip`, so they cost no tokens at all.

LLM answer format (JSON only):
```json
{"patches": [
  {"module": "game.exe", "rva": "0x225226", "action": "replace",
   "stub_asm": ["lea rsp, [rsp - 0x20]", "vmovups ymmword ptr [rsp], ymm15", "vextractf128 xmm15, ymm1, 1",
                "vpaddd xmm15, xmm15, xmmword ptr [rip@0x142174DB0]", "vpaddd xmm4, xmm1, xmmword ptr [rip@0x142174DA0]",
                "vinsertf128 ymm4, ymm4, xmm15, 1", "vmovups ymm15, ymmword ptr [rsp]", "lea rsp, [rsp + 0x20]"],
   "note": "RIP operand used directly: no scratch GPR, no push/pop"},
  {"module": "physics.dll", "rvas": ["0x1234560", "0x1234588", "0x12346A0"], "action": "skip",
   "note": "cross-lane permute, cannot guarantee"}
]}
```
`rvas` is expanded by `check` into one patch per RVA, so the shared fields are written (and paid for) once; plain `rva` items still work. `stub_asm` is the complete new stub body without the final `jmp` (the hotpatcher appends it). RIP-relative operands are written `[rip@0xVA]` with the **absolute VA** of the data; the hotpatcher computes the displacement (Keystone encodes `[rip+n]` as a raw `disp32`, so a hand-copied displacement breaks as soon as the stub layout changes). Stubs that use `rip@` must be straight-line (no labels); stubs without it may use simple labels (`ok:`).

#### Verification stage (`llm_patch_pack.py check`)
The safety gate. It never trusts the LLM:
- Runs **native machine code** (no hand-written emulator) for an *oracle* and for the *candidate* on the same inputs: 3000 states per entry by default (`--tests`), mixing random values with edge cases (0, all-ones, sign boundaries, powers of two, NaN, infinities, denormals, signed zeros) for GPRs, flags, all 16 YMM and memory.
- Compares **everything**: `rsp`, the 15 GPRs, arithmetic flags, the 16 YMM registers in full, the whole data page and the stack above `rsp`. **Strict mode (default): no register or flag is exempt.** The candidate must leave all state identical to the oracle.
- Oracles: `baseline` = the stub the hotpatcher produces today (non-optimal entries; needs only AVX1, so the override cannot introduce any difference from what already ships); `hardware` = the original instruction executed on the CPU (manual patches; needs a CPU that supports that instruction).
- Memory operands sit next to guard pages (start/end/middle placements): an over-read, misaligned access or stray write crashes the child process and rejects the candidate. Every entry runs in its own process.
- Anything it cannot model (jumps leaving the stub, call/ret, `fs:`/`gs:` operands, ...) is **unverifiable** and not applied; the automatic stub stays.
- Output: `verified.json` = the overrides plus a `verification` block (`passed`, `oracle`, `tests`, `mode`, `reason`, `stub_sha256`).

Options of `check`: `--tests N`, `--jobs N`, `--oracle auto|baseline|hardware`, `--timeout S`, `--seed N`. `--trust-liveness` exists but is **unsafe** and should not be used for binaries you care about.

Honest limits: it is exhaustive-by-sampling, not a formal proof; MXCSR sticky exception flags and behaviour under exceptions are not compared. In strict mode a candidate may not use an unsaved scratch register/flag/YMM; it must save and restore it or avoid it (the biggest, safest win is the direct `rip@` addressing shown above).

#### `build_changes.py` / `hotpatcher_changes.md` (development helpers)
Document the exact source changes made to `hotpatcher.py` for this tier (`--overrides`, the extra report fields, DLL-aware override lookup) in find/replace form.

---

## Step-by-Step Workflow

### Prerequisites
- **Python 3.8+**
  ```bash
  pip install capstone keystone-engine lief pefile pandas numpy
  ```
- **C++ Build Toolchain (for compiling `dllmain.cpp` into `avx2_fix.dll`):**
  - CMake (with Ninja or Visual Studio generator).
  - Visual Studio 2022 (MSVC) or MinGW-w64.
  - [Zydis Disassembler](https://github.com/zyantific/zydis) (v3 or v4 compatible).

---

### Building `avx2_fix.dll`

Configure and build `avx2_fix.dll` from `dllmain.cpp` with CMake:

- **Cross-compiling from Linux/POSIX (using `mingw-w64-x86_64.cmake`):**
  ```bash
  cmake -B build -G Ninja -DCMAKE_TOOLCHAIN_FILE=mingw-w64-x86_64.cmake -DCMAKE_BUILD_TYPE=Release
  cmake --build build
  ```
- **Native Windows build:**
  ```bash
  cmake -B build -DCMAKE_BUILD_TYPE=Release
  cmake --build build --config Release
  ```

Successful build output:
```text
cmake --build build
[2/2] Linking CXX shared library avx2_fix.dll
```

The resulting `build/avx2_fix.dll` is used in Phase 1 below.

---

### Phase 1: Injection & Profiling

1. **Bypass Startup Checks (if applicable):**
   Modify the target VA in `skip_first_avx2_check_AC4R.py` to match your executable's startup CPU validation and run:
   ```bash
   python skip_first_avx2_check.py
   ```

2. **Inject the DLL into the Executable:**
   Update `EXE_NAME` in `avx2_fix.dll_to_PE_Imports.py` and run:
   ```bash
   python avx2_fix.dll_to_PE_Imports.py
   ```

3. **Run the Binary:**
   Place `avx2_fix.dll` in the game directory alongside the executable. Launch the game and play through representative areas. The dynamic emulator handles missing instructions, logging all unique sites and their execution frequencies to `avx2_hotspots.csv`.

---

### Phase 2: Static Hotpatching

#### Step 4: Patching the Executable & External Modules
> **Safe run:** use only the flags shown below. Do **not** add `--liveness`, `--lahf` or `--unsafe-merge` (experimental, can clobber registers and break the executable). Keep the original binaries untouched and always write to a new `--out`.

Run `hotpatcher.py` using the CSV profile generated by the runtime profiler:
```bash
python hotpatcher.py --exe ACBlackFlag.exe --out ACBlackFlag_patched.exe --address-log address-log_AC4R.csv --csv avx2_hotspots.csv -f
```

- **Iterative Profiling Loop:** Run the patched game with `avx2_fix.dll` active to catch and profile any previously unreached code paths. Newly encountered sites will be appended to `avx2_hotspots.csv`. Repeat patching and testing until no additional hotspots fault into the DLL.
- **External Module Patching:** If `avx2_hotspots.csv` contains rows marked with `Status: need_external_patch` (originating from loaded DLLs outside the main binary), either pass `--patch-external` and `--external-dir "path"` or patch the targeted DLL directly:
  ```bash
  python hotpatcher.py --exe "TargetModule.dll" --csv avx2_hotspots.csv --out "TargetModule.patched.dll" -f
  ```

#### Step 5: Handling Remaining Complex Sites
Certain dense code patterns (e.g., micro-instructions shorter than 5 bytes enclosed by tight inbound branch targets) cannot be safely detoured automatically.
- Check `<output_binary>.manual_patches.txt` / `.json` and `<output_binary>.patch_report.json` for detailed disassemblies and jump constraints.
- Unpatched complex sites continue to be handled transparently at runtime by `avx2_fix.dll`, which is why the DLL stays injected until you have finished testing. They can also be refined with Phase 3 below or patched by hand with custom inline trampolines.

---

### Phase 3: LLM-Assisted Refinement (Optional, Safe by Construction)

Skip this phase if the Phase 2 result is good enough. It only improves performance or covers sites that were left to the runtime emulator; correctness never depends on it. Every command below uses **strict verification** and none of the unsafe flags.

Which sites enter this phase:

| Site situation | Where it shows up | What Phase 3 does | If no verified stub is found |
|---|---|---|---|
| Patched, but the stub costs extra (scratch GPR push/pop, internal branches, ...) | `*.non_optimal_patches.json` | LLM proposes a cheaper stub; verified against the current stub (`baseline` oracle) | Current stub stays (it already works) |
| Not patched: instruction not implemented / complex layout | `*.manual_patches.json` | LLM proposes a full stub; verified against the real instruction (`hardware` oracle, needs a CPU with that ISA) | Site stays handled by `avx2_fix.dll` at runtime |
| External DLL site (`need_external_patch`) | The DLL's own `<dll>_patched.dll.*.json` files | Same as above; entries carry `module`, so one `verified.json` can mix exe and DLL entries | Same fallbacks |
| Site never executed during profiling | Not in the reports | Not applicable: profile more (Phase 2 loop) | Runtime DLL |

#### Step 6: Generate the LLM batches
```bash
python llm_patch_pack.py pack  Game_patched.exe.non_optimal_patches.json  Game_patched.exe.manual_patches.json Physics_patched.dll.non_optimal_patches.json Physics_patched.dll.manual_patches.json --out packs --min-hits 1 --skip-tags COALESCED_OR_STOLEN
```
Start with hot sites (`--min-hits 1`) and widen later. For very large runs use `--mode class`, `--limit` and `--module`. Files that do not exist (e.g. a run without manual sites) are simply omitted.

#### Step 7: Ask the LLM, one batch at a time
Paste `packs/batch_0001.txt` (rules + entries) into the LLM and save its reply, unmodified, as `resp_0001.json`. Repeat for every batch. The prompt tells the model that its answer will be executed against the original, that `skip` is always acceptable, and to group entries that share `module`/`action`/`note` under one `rvas` list to save tokens.

#### Step 8: Validate and verify by execution (one command, mandatory)
```bash
python llm_patch_pack.py check resp_0001.json --reports <the same four JSON files> --out verified_0001.json --jobs 8
```
`check` validates the answer (schema, assembly, `rip@` sanity) and immediately verifies every `replace` by native execution in strict mode. Rejected or failed items are written to `verified_0001.rejected.json` (with the reason); send only those back to the LLM.

Reference run (real output, ACBlackFlag, abridged; `...` = more `PASS` lines):
```text
$ python llm_patch_pack.py pack ACBlackFlag_patched.exe.non_optimal_patches.json ACBlackFlag_patched.exe.manual_patches.json --out packs --min-hits 1
332/43198 entradas -> 1 lotes en packs/
$ python llm_patch_pack.py check resp_0001.json --reports ACBlackFlag_patched.exe.non_optimal_patches.json ACBlackFlag_patched.exe.manual_patches.json --out verified_0001.json --jobs 8
ok=52 skip=280 rechazados=0
PASS acblackflag.exe 0x4C5DB77 [baseline]
PASS acblackflag.exe 0x4F54A26 [baseline]
...
FAIL acblackflag.exe 0x223EF35 [baseline] ymm1 distinto (oraculo ffffff7fff..., candidato ffffffffff...) [variante start, prueba 5]
FAIL acblackflag.exe 0x3526391 [baseline] ymm1 distinto (...) [variante start, prueba 29]
...
verificados=48 no_verificados=4 -> verified_0001.json
```
Here 332 hot sites were packed into a single batch; the LLM replaced 52 and skipped 280. 48 replacements passed verification and 4 were rejected because they differed in `ymm1`. The 4 failures are in `verified_0001.rejected.json`, ready to resend. The 280 skips cost nothing: they simply produce no override.

#### Step 9: Reading the result / manual entries on another machine
- Non-optimal entries verify on the machine you are using (AVX1 is enough).
- Manual entries need the original instruction on the CPU. On a legacy CPU they report `unverifiable: the oracle could not be executed`. Copy the report JSONs and `resp_0001.json` (not the game) to any modern PC/VM, run the same `check` command there, and copy `verified_0001.json` back.
- A `FAIL` line tells you which register/flag/lane/test differed. A crash (`rc=-11`, `0xC0000005`) means an illegal instruction or an access outside the original operand.

#### Step 10: Re-run the hotpatcher with the verified overrides
Use the **same `--exe` and the same flags** as the run that produced the reports (the stub addresses change, so never patch on top of the output), and add `--overrides`:
```bash
python hotpatcher.py --exe Game.exe --csv avx2_hotspots.csv --address-log address-log.csv --out Game_patched.exe --patch-external --overrides verified_0001.json -f
```
The console prints `Loaded N verified stub overrides (M skipped: not verified or modified after verification)`. In `Game_patched.exe.patch_report.json` check `llm_overrides_applied` (each entry keeps `old_stub_asm`) and `llm_overrides_unused` (sites that never reached stub generation: they stay as before). Keep the reports of each round in their own folder (`round1/`, `round2/`) because the next run overwrites them; a second round uses the *new* reports, which only list what is still non-optimal/manual.

---

### Phase 4: Validation & Release
1. Run `verify_pe.py` on every patched binary (`Game_patched.exe`, `Physics_patched.dll`).
2. Launch with `avx2_fix.dll` still injected, play the representative areas and check that `avx2_crash.txt` is not produced and that `avx2_hotspots.csv` gains no new unhandled rows.
3. Only when the log is quiet, decide whether to keep the DLL (safety net, recommended) or remove the injection.
4. To undo a refinement round, re-run Step 10 without `--overrides`; the baseline patch is regenerated.

---

## Complete Worked Example (start to finish)

Scenario: `Game.exe` (main binary) loads `Physics.dll`, both compiled with AVX2/FMA3/BMI. Machine **A** has a legacy CPU (AVX1 only) and runs the game; machine **B** is any modern PC used only to verify manual patches. All commands run in one working folder.

```bash
# 0. Safety: keep untouched copies of everything you will modify
mkdir -p backup && cp Game.exe Physics.dll backup/

# 1. Bypass the startup CPU check and inject the runtime emulator (Phase 1, steps 1-2)
python skip_first_avx2_check.py
python avx2_fix.dll_to_PE_Imports.py          # Game.exe now loads avx2_fix.dll

# 2. Play on machine A. avx2_hotspots.csv fills up.
#    Rows with Status=need_external_patch and Module=Physics.dll are the external sites.

# 3. Real run (NO --liveness / --lahf / --unsafe-merge)
python hotpatcher.py --exe Game.exe --csv avx2_hotspots.csv --address-log address-log.csv --out Game_patched.exe --patch-external --external-dir "/game/folder/" -f
#    Produces: Game_patched.exe, Physics_patched.dll (external) and, next to each, the
#    *.patch_report.json, *.patched_addresses.csv, *.manual_patches.{txt,json}, *.non_optimal_patches.{txt,csv,json}
#    (the manual/non-optimal files exist only when there is something to report)
mkdir -p round1 && cp Game_patched.exe.*.json Physics_patched.dll.*.json round1/

# 4. Test the result (avx2_fix.dll still injected). Play, check avx2_crash.txt, re-profile, repeat steps 3-4
#    until avx2_hotspots.csv stops growing. Any site left unpatched is emulated at runtime: nothing is broken.

# 6. Refinement (optional): batches from all four report types, hot sites first
python llm_patch_pack.py pack round1/Game_patched.exe.non_optimal_patches.json round1/Game_patched.exe.manual_patches.json round1/Physics_patched.dll.non_optimal_patches.json round1/Physics_patched.dll.manual_patches.json --out packs --min-hits 1 --skip-tags COALESCED_OR_STOLEN

# 7. For each packs/batch_NNNN.txt: paste into the LLM, save the reply as resp_NNNN.json

# 8-9. Validate AND verify by execution in one command (strict, same --reports every time).
#      Non-optimal entries pass/fail here on machine A.
python llm_patch_pack.py check resp_0001.json --out verified_0001.json --jobs 8 --reports round1/Game_patched.exe.non_optimal_patches.json round1/Game_patched.exe.manual_patches.json round1/Physics_patched.dll.non_optimal_patches.json round1/Physics_patched.dll.manual_patches.json
#    Manual entries print "unverifiable ... oracle could not be executed" on machine A.
#    -> On machine B: copy round1/*.json + resp_0001.json, run the same command (use a different --out),
#       then pass both verified files to the hotpatcher (--overrides is repeatable).

# 10. Rebuild from the SAME inputs with the verified overrides
python hotpatcher.py --exe Game.exe --csv avx2_hotspots.csv --address-log address-log.csv --out Game_patched.exe --patch-external --external-dir "/game/folder/" --overrides verified_0001.json -f 
#    -> "Loaded N verified stub overrides (M skipped ...)"; check llm_overrides_applied / llm_overrides_unused
#       in Game_patched.exe.patch_report.json and Physics_patched.dll.patch_report.json

# 11. Validate and test again (Phase 4): verify_pe.py, play with avx2_fix.dll injected, read avx2_crash.txt
```

What happens to each kind of site in this example:

| Site | Step that handles it | Final state |
|---|---|---|
| Plain AVX2/BMI instruction, translatable inline or with a cheap stub | 4 | Patched, optimal, nothing to do |
| Patched with a scratch-register / branchy stub (*non-optimal*) | 6-10 | Replaced by a verified cheaper stub, or the original stub stays |
| Not patchable automatically (*manual*): short instruction inside tight branch targets, or an unimplemented mnemonic | 6-10 | Patched with a verified LLM stub (verified on machine B), or left to `avx2_fix.dll` |
| Site inside `Physics.dll` | 4 (`--patch-external`), 6-10 with `module = physics.dll` | `Physics_patched.dll` (rename/replace as needed) with the same fallbacks |
| Site missed by profiling | 5 loop | Runtime emulation until profiled and patched |
| `LZCNT`/`TZCNT` (silent aliasing on old CPUs) | Runtime trap + step 4 | Trapped by `avx2_fix.dll`, patched by the hotpatcher |

If the external DLL cannot be located automatically, pass `--external-dir <folder>`, or patch it directly: `python hotpatcher.py --exe Physics.dll --csv avx2_hotspots.csv --out Physics_patched.dll --no-gap-scan -f`.

### Safety checklist
- Originals are backed up; every run writes to a new `--out`.
- No `--liveness`, `--lahf` or `--unsafe-merge` anywhere.
- `avx2_fix.dll` stays injected until the patched binaries have been exercised.
- Only `verified.json` files go to `--overrides`; the hotpatcher ignores unverified or edited entries.
- `llm_patch_pack.py check` runs in strict mode (no `--trust-liveness`).
- Step 10 reuses the same `--exe`, `--csv` and flags as the run that produced the reports.
- Run `--dry-run` before the first real run of any new combination of flags.

### Troubleshooting
| Symptom | Cause / action |
|---|---|
| `unverifiable: the oracle could not be executed in this CPU` | Machine lacks the original instruction's ISA. Run `check` on a modern PC/VM (only the JSON files are needed). |
| `unverifiable: the report has no stub_bytes_hex` | Reports were produced by an older `hotpatcher.py`; regenerate them. |
| `FAIL ... r11/rax/flags distinto` (a register or flag differs) | The stub clobbers live state. Strict mode is working as intended; ask for a version that saves/restores it or skip. |
| `FAIL ... the candidate crashed` | Illegal instruction, read past the original operand, or misaligned/invalid access. |
| `Loaded N ... (M skipped)` with M > 0 | Entries missing `verification.passed`, or edited after verification. Re-run `verify`. |
| `llm_overrides_unused` is not empty | The site never reached stub generation (skipped earlier). It remains as before. |
| `rip@ ... outside the original operand` | The stub reads memory the original instruction did not read; rewrite it or `skip`. |
