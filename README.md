## Tested games:

| [Assassin's Creed<br>Black Flag Resynced](https://youtu.be/yQWH16lBkLY) | [God of war Ragnarok](https://youtu.be/AYx9KoRxnwc) | [Crimson Desert](https://youtu.be/hgeYa4jEZ8w) |
| :---: | :---: | :---: |
| <a href="https://youtu.be/yQWH16lBkLY"><img src="https://img.youtube.com/vi/yQWH16lBkLY/hqdefault.jpg" alt="Watch the video" width="250"></a> | <a href="https://youtu.be/AYx9KoRxnwc"><img src="https://img.youtube.com/vi/AYx9KoRxnwc/hqdefault.jpg" alt="Watch the video" width="250"></a> | <a href="https://youtu.be/hgeYa4jEZ8w"><img src="https://img.youtube.com/vi/hgeYa4jEZ8w/hqdefault.jpg" alt="Watch the video" width="250"></a> |
|<details><summary>Tested<br>`ACBlackFlag.exe` SHA256</summary><code>19920f34bb2fac814023ee3c27f0ceca1872e80a2aafb37c092c419fff77cc0d</code></details>|<details><summary>Tested<br>`GoWR.exe` SHA256</summary><code>a37185685e5bf43d9e30739d5636dc7d4a07b0e05bc6eac66031d864c667ca93</code></details>|<details><summary>Tested<br>`CrimsonDesert.exe` SHA256</summary><code>010ebdfb6f67326d4e55c18da4f98875f8bf94ded4854896203c946dd31527e8</code></details>|

> **Scope & Compatibility:** In theory, this toolkit can patch **any** 64-bit Windows PE executable (`.exe`) or `.dll`, though it has personally been tested only on the games above. The linked videos walk through those specific games. To patch any other game or application, follow the general workflow below and perform your own reverse-engineering research to locate and bypass its initial CPUID/AVX startup check.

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
                  1. Bypass startup CPUID/AVX check (user research)
                  2. Permanently inject avx2_fix.dll via IAT
                                            |
                  +-------------------------v-------------------------+
                  |            hotpatcher.py (Static Engine)          |
                  |  - Automatic .pdata scan (no gameplay needed)     |
                  |  - Optional avx2_hotspots.csv + address-log.csv   |
                  |  - In-place AVX1 / .avx2fx detours & code caves   |
                  +---------------------------------------------------+
                                            |
                  +-------------------------v-------------------------+
                  |     Patched Binary + avx2_fix.dll (Always Active) |
                  |  - Native-speed static patches for hot/known code |
                  |  - VEH safety fallback + profiler for rare paths  |
                  +---------------------------------------------------+
```

1. **Dynamic Tier (`avx2_fix.dll` — Always Injected):** A Vectored Exception Handler (VEH) catches `#UD` faults, dynamically decodes and emulates missing vector and bitwise operations in software, traps silent aliases (`LZCNT`/`TZCNT`), and logs any remaining runtime faults to `avx2_hotspots.csv`. **Keep `avx2_fix.dll` injected permanently**: it acts as a safety fallback so any remaining unpatched instruction never crashes the program.
2. **Static Tier (`hotpatcher.py`):** An offline binary patcher that **automatically scans PE function metadata (`.pdata`)** even without a profiler CSV, and optionally merges `avx2_hotspots.csv` plus a persistent `--address-log` (`address-log.csv`). It replaces unsupported instructions with inline AVX1 equivalents or trampoline detours in a newly appended `.avx2fx` section.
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
- Automatically scans `.pdata` functions by default (`--no-scan` disables this) and optionally consumes `avx2_hotspots.csv` and `--address-log`, rewriting target binary instructions to remove software emulation overhead.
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
  | `.patched_addresses.csv` | Address log of all patched, skipped, manual, and external sites for this output |
  | `.manual_patches.txt` / `.json` | Sites that could not be patched safely (human guide / machine-readable) |
  | `.non_optimal_patches.txt` / `.csv` / `.json` | Patched sites whose stub still costs something (spills, internal branches, ...) |

- **Persistent Address Registry (`--address-log address-log.csv`):** A shared CSV registry that saves every address found in an executable (discovered via `.pdata`, profiled at runtime in `avx2_hotspots.csv`, already patched, external DLL, or needing manual patching). Passing `--address-log` loads all previously recorded addresses and updates the file with newly discovered ones—so you accumulate every known address in one place and can re-patch a clean original binary in a single pass without having to re-discover or re-profile those addresses each time.
- **Hit Threshold (`--min-hits`):** Filters rows loaded from `--csv`. Note that sites discovered automatically via `.pdata` (which start with `HitCount = 0`) and entries loaded from `--address-log` are always processed regardless of `--min-hits`.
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

#### `scan_xrefs.py`
A lightweight 64-bit PE RIP-relative cross-reference scanner built with Capstone:
- Run with `python scan_xrefs.py <Target.exe> <TARGET_VA>` (accepts hex or decimal `TARGET_VA`).
- Memory-maps the PE read-only and scans every section marked `IMAGE_SCN_MEM_EXECUTE` (`0x20000000`) in 1 MiB chunks (with a 15-byte overlap to preserve instruction boundaries).
- Disassembles with `skipdata` enabled and flags every instruction containing a `[rip + disp]` operand whose resolved target matches `TARGET_VA`, printing its VA, raw bytes, disassembly, and total reference count.
- Used during target research to locate references to a specific address (for example, an error string or data address) in order to find where the startup CPUID/AVX check is performed.

#### `verify_pe.py`
A PE integrity verification tool:
- Validates PE headers, section alignments, raw data offsets, `SizeOfImage`, and optional header checksum integrity.
- Confirms that newly added or expanded sections (like `.avx2fx`) conform to the PE32+ loader specification without overlapping adjacent data structures.

---

### 4. PE Loader Injection & Tooling

#### `avx2_fix.dll_to_PE_Imports.py`
A deployment script that uses `LIEF` to inject `avx2_fix.dll` (or a custom DLL/export) into the PE Import Table:
- Run with `python avx2_fix.dll_to_PE_Imports.py <Target.exe>` (supports `-o`/`--output <path>`, `--dll <name>`, `--func <export>`, and `--strip-overlay`; defaults to overwriting the input with `avx2_fix.dll` -> `InitAvxFix`).
- Clears the Authenticode certificate directory if present (since modifying the PE invalidates its signature).
- Adds the DLL and entry function to the import directory and rebuilds the PE Import Directory table via `lief.PE.Builder` (use `--strip-overlay` only when the overlay is purely the signature), ensuring the DLL is loaded automatically by the Windows OS loader at process initialization.
- Recalculates and updates the PE OptionalHeader checksum in place.

#### `skip_first_avx2_check/`
Reference scripts for bypassing hardcoded startup CPUID/feature checks in the tested games:
- Uses `LIEF` to verify surrounding bytes and overwrite conditional jump instructions (e.g., changing `JZ` to `NOP`s or `JMP`) at the initial validation site, preventing early process termination before VEH initialization.
- Every executable has its own startup check location; use these scripts as templates after locating the check in your target binary.

#### `mingw-w64-x86_64.cmake`
A CMake toolchain file configured for cross-compiling `avx2_fix.dll` from Linux or POSIX environments targeting 64-bit Windows (`x86_64-w64-mingw32`).

### 5. LLM-Assisted Refinement
#### `llm_patch_pack.py`
Pure-JSON tool (no regex, no text scraping) with two sub-commands:
- **`pack`** reads `*.non_optimal_patches.json` / `*.manual_patches.json` (any number of files, any number of modules) and writes ready-to-paste prompts `packs/batch_NNNN.txt`, plus `index.json` and `overview.json`. Each entry is reduced to what the LLM needs (instruction, original bytes, current stub, `after_site`, `rip_target_vas`, reason/branch constraints for manual sites). Entries are grouped by class and ordered by hits so the hot sites go first.
  Useful options:
  - `--min-hits N` (default `0`): `--min-hits 0` (omitting the flag) packs **all** sites, including unexecuted ones discovered automatically by `.pdata` scanning (`hits = 0`). Passing `--min-hits 1` focuses only on sites actually executed at runtime to save LLM tokens.
  - `--skip-tags ...` (optional, default none): skips `non_optimal` entries whose tags are already cheap/minor (e.g. `COALESCED_OR_STOLEN,BRANCHES`) purely to save tokens. **Omitting `--skip-tags` cannot break the executable**: every LLM proposal must pass strict execution verification in `check`, and anything wrong is discarded while the working automatic stub remains.
  - `--min-weight N`, `--module <name.dll>`, `--limit N`, `--max-items`, `--max-chars`, `--mode class` (full stub only for the first entry of each class; saves tokens on large runs).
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
- Oracles: `baseline` = the stub the hotpatcher produces today (used for `non_optimal` entries; needs only AVX1, so it runs on the legacy CPU and guarantees no regression from what already ships); `hardware` = the original unpatched instruction executed directly on the CPU (used for `manual` patches; requires running `check` on a CPU whose **ISA** [*Instruction Set Architecture* — e.g., AVX2, FMA3, BMI1, BMI2] natively supports that original instruction).
- Memory operands sit next to guard pages (start/end/middle placements): an over-read, misaligned access or stray write crashes the child process and rejects the candidate. Every entry runs in its own process.
- Anything it cannot model (jumps leaving the stub, call/ret, `fs:`/`gs:` operands, ...) is **unverifiable** and not applied; the automatic stub stays.
- Output: `verified.json` = the overrides plus a `verification` block (`passed`, `oracle`, `tests`, `mode`, `reason`, `stub_sha256`).

Options of `check`: `--tests N`, `--jobs N`, `--oracle auto|baseline|hardware`, `--timeout S`, `--seed N`. `--trust-liveness` exists but is **unsafe** and should not be used for binaries you care about.

Honest limits: it is exhaustive-by-sampling, not a formal proof; MXCSR sticky exception flags and behaviour under exceptions are not compared. In strict mode a candidate may not use an unsaved scratch register/flag/YMM; it must save and restore it or avoid it (the biggest, safest win is the direct `rip@` addressing shown above).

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

### Phase 1: Research, Startup Bypass & DLL Injection

> Always keep untouched backups of your original `<Target.exe>` and any `.dll` files you plan to patch.

1. **Locate & Bypass the First AVX / CPUID Startup Check (Target-Specific Research):**
   Most modern executables check `CPUID` / `XGETBV` early at startup and immediately exit or show an error if AVX2, FMA3, or BMI is missing. Because every binary implements this check differently, you need to locate it yourself for any new target:
   - Open `<Target.exe>` in a disassembler or debugger (e.g., **Ghidra**, **IDA**, or **x64dbg**).
   - Run it under a debugger (or search for `cpuid`, `xgetbv`, or error strings such as `"AVX2"`, `"FMA"`, or `"CPU"`). You can use `python scan_xrefs.py <Target.exe> <TARGET_VA>` to find RIP-relative references to a known string/data address and jump straight to the check. Find the conditional branch (`JZ` / `JNZ` / `JB`, etc.) that triggers the abort path, and inspect the surrounding bytes.
   - Patch that conditional branch so execution continues past the check (for example, overwriting a 2-byte `JZ` with `90 90` [`NOP; NOP`] or changing `74` [`JZ`] to `EB` [`JMP`]). You can use a script modeled on the examples in `skip_first_avx2_check/` (which use `LIEF` and verify nearby instruction bytes before patching) or apply the edit directly.
   *(If you are patching one of the pre-tested games, see the corresponding video and ready-made script in `skip_first_avx2_check/`.)*

2. **Permanently Inject `avx2_fix.dll` into the Executable:**
   Run the import injector against `<Target.exe>` and copy `avx2_fix.dll` into the target's directory:
   ```bash
   python avx2_fix.dll_to_PE_Imports.py Target.exe
   ```
   > **Important:** `avx2_fix.dll` **must remain injected permanently** (and present alongside the executable). Even after static patching, it acts as the essential runtime safety fallback for any unpatched instructions (such as complex sites flagged for manual patching, unprofiled external DLLs, or rarely executed code paths), preventing crashes.

---

### Phase 2: Static Hotpatching & Runtime Catch-Up

> **Safe run:** use only the flags shown below. Do **not** add `--liveness`, `--lahf`, or `--unsafe-merge` (experimental flags that can clobber registers and break the executable). Always keep your originals backed up and write to a new `--out`.

#### Step 3: Initial Static Patch Pass (No Gameplay Required First)
You do **not** need to play the game first to collect addresses. By default, `hotpatcher.py` automatically disassembles `.pdata` functions in the PE binary and statically patches all supported AVX2/FMA/BMI instructions it finds right away:
```bash
python hotpatcher.py --exe Target.exe --address-log address-log.csv --out Target_patched.exe -f
```
- **Why this is much faster:** The very first time you launch `Target_patched.exe`, the bulk of the heavy instructions are already statically patched at near-native speed instead of faulting into the VEH emulator.
- **What `--address-log address-log.csv` does:** It acts as a persistent registry/log of every address discovered in the binary (from `.pdata`, runtime profiling, manual sites, and external DLLs). Each run merges existing entries from `address-log.csv` and saves any new ones, so all known addresses accumulate in one file and can be re-patched in a single pass against a clean `<Target.exe>` without re-searching every time.

#### Step 4: Test, Profile Missing/External Paths & Patch External DLLs
Place `Target_patched.exe` (renamed as needed, keeping a backup of the original) and `avx2_fix.dll` in the application folder and run it:
- Any instruction not covered by `.pdata` (for example, code inside `.pdata` gaps, dynamically unpacked code, or external `.dll` modules) is caught safely at runtime by `avx2_fix.dll` and written to `avx2_hotspots.csv`.
- If `avx2_hotspots.csv` logs new entries or rows marked `Status: need_external_patch` (from external DLLs), re-run `hotpatcher.py` passing both `--csv avx2_hotspots.csv` and `--address-log address-log.csv`, plus `--patch-external`:
  ```bash
  python hotpatcher.py --exe Target.exe --csv avx2_hotspots.csv --address-log address-log.csv --out Target_patched.exe --patch-external --external-dir "/path/to/app/folder/" -f
  ```
- You can also patch a specific DLL directly if needed:
  ```bash
  python hotpatcher.py --exe TargetModule.dll --csv avx2_hotspots.csv --address-log address-log.csv --out TargetModule_patched.dll -f
  ```
- Repeat testing and re-running `hotpatcher.py` until `avx2_hotspots.csv` stops growing with new patchable sites.

#### Step 5: Inspecting Remaining Complex Sites
Certain dense code patterns (e.g., instructions shorter than 5 bytes surrounded by tight inbound branch targets) or unimplemented mnemonics cannot be detoured automatically.
- Inspect `<output_binary>.manual_patches.txt` / `.json` and `<output_binary>.patch_report.json` for full disassemblies and branch constraints.
- Because `avx2_fix.dll` stays permanently injected, these sites continue to run safely via runtime emulation. If any hot site shows up there, you can optimize/patch it via Phase 3 below or write a custom manual patch script (see `manual_patches/` for an example).

---

### Phase 3: LLM-Assisted Refinement (Optional, Safe by Construction)

Skip this phase if Phase 2 already gives you smooth performance and stability. It only optimizes already-working stubs or creates verified patches for sites that were left to `avx2_fix.dll`; correctness never depends on it. Every command below uses **strict verification** and none of the unsafe flags.

Which sites enter this phase:

| Site situation | Where it shows up | What Phase 3 does | If no verified stub is found |
|---|---|---|---|
| Patched, but the stub costs extra (scratch GPR push/pop, internal branches, ...) | `*.non_optimal_patches.json` | LLM proposes a cheaper stub; verified against the current stub (`baseline` oracle, runs on AVX1 CPUs) | Current stub stays (it already works) |
| Not patched: instruction not implemented / complex layout | `*.manual_patches.json` | LLM proposes a full stub; verified against the original instruction (`hardware` oracle — requires a CPU whose **ISA** natively supports that instruction, e.g., native AVX2/FMA3/BMI2) | Site stays safely handled by `avx2_fix.dll` at runtime |
| External DLL site (`need_external_patch`) | The DLL's own `<dll>_patched.dll.*.json` files | Same as above; entries carry `module`, so one `verified.json` can mix exe and DLL entries | Same fallbacks |
| Site outside `.pdata` never executed yet | Not in the reports | Caught at runtime by `avx2_fix.dll` and logged to `avx2_hotspots.csv` for Phase 2 | Runtime DLL (`avx2_fix.dll`) |

#### Step 6: Generate the LLM batches
You can pack the main executable and any external `.dll` reports **together in a single command** (simply omit any file that does not exist, e.g. if there are no manual sites or no external DLLs):
```bash
python llm_patch_pack.py pack Target_patched.exe.non_optimal_patches.json Target_patched.exe.manual_patches.json Module_patched.dll.non_optimal_patches.json Module_patched.dll.manual_patches.json --out packs
```
- **What about `--skip-tags`?** You can optionally pass `--skip-tags COALESCED_OR_STOLEN,BRANCHES` to skip minor-overhead stubs and save tokens, **or omit it completely**. Omitting `--skip-tags` **cannot break the executable**: `non_optimal` sites already have working stubs, and `llm_patch_pack.py check` strictly verifies every LLM proposal before it can ever be applied.
  *(Example focusing only on runtime-hit sites while skipping coalesced/stolen stubs: `python llm_patch_pack.py pack Target_patched.exe.non_optimal_patches.json Target_patched.exe.manual_patches.json Module_patched.dll.non_optimal_patches.json Module_patched.dll.manual_patches.json --out packs --min-hits 1 --skip-tags COALESCED_OR_STOLEN`)*
- For very large runs, use `--mode class`, `--limit N`, or `--module <Module.dll>`.

#### Step 7: Ask the LLM, one batch at a time
Paste `packs/batch_0001.txt` (rules + entries) into the LLM and save its reply, unmodified, as `resp_0001.json`. Repeat for every batch. The prompt informs the model that its answer will be executed against the original, that `skip` is always acceptable, and to group entries sharing `module`/`action`/`note` under one `rvas` list to save tokens.

#### Step 8: Validate and verify by execution (one command, mandatory)
Pass the **same** report JSON files used in Step 6 to `--reports`:
```bash
python llm_patch_pack.py check resp_0001.json --reports Target_patched.exe.non_optimal_patches.json Target_patched.exe.manual_patches.json Module_patched.dll.non_optimal_patches.json Module_patched.dll.manual_patches.json --out verified_0001.json --jobs 8
```
`check` validates the answer (schema, assembly, `rip@` sanity) and immediately verifies every `replace` by native execution in strict mode. Rejected or failed items are written to `verified_0001.rejected.json` (with the reason); send only those back to the LLM.

Reference run (real output, abridged; `...` = more `PASS` lines):
```text
$ python llm_patch_pack.py pack Target_patched.exe.non_optimal_patches.json Target_patched.exe.manual_patches.json --out packs --min-hits 1
332/43198 entries -> 1 batches in packs/
$ python llm_patch_pack.py check resp_0001.json --reports Target_patched.exe.non_optimal_patches.json Target_patched.exe.manual_patches.json --out verified_0001.json --jobs 8
ok=52 skip=280 rejected=0
PASS target.exe 0x4C5DB77 [baseline]
PASS target.exe 0x4F54A26 [baseline]
...
FAIL target.exe 0x223EF35 [baseline] ymm1 differs (oracle ffffff7fff..., candidate ffffffffff...) [variant start, test 5]
FAIL target.exe 0x3526391 [baseline] ymm1 differs (...) [variant start, test 29]
...
verified=48 unverified=4 -> verified_0001.json
```
Here 332 hot sites were packed into a single batch; the LLM replaced 52 and skipped 280. 48 replacements passed verification and 4 were rejected because they differed in `ymm1`. The 4 failures are in `verified_0001.rejected.json`, ready to resend. The 280 skips cost nothing: they simply produce no override.

#### Step 9: Reading the result & verifying `manual` entries (`hardware` oracle / ISA)
- **`non_optimal` entries (`baseline` oracle)** verify directly on your older AVX1 machine because the oracle is the already-patched AVX1 stub.
- **`manual` entries (`hardware` oracle)** verify by running the *original unpatched instruction* directly on the CPU—meaning the CPU must support that instruction's **ISA** (i.e., a modern CPU with native **AVX2 / FMA3 / BMI1 / BMI2** support). On a legacy CPU, `manual` entries will report `unverifiable: the oracle could not be executed on this CPU/environment`. To verify them, copy the report JSONs and `resp_0001.json` (not the game binaries) to any modern PC/VM with native AVX2, run the exact same `check` command there, and copy `verified_0001.json` back.
- A `FAIL` line tells you which register/flag/lane/test differed. A crash (`rc=-11`, `0xC0000005`) means an illegal instruction or an access outside the original operand.

#### Step 10: Re-run the hotpatcher with the verified overrides
Use the **same clean `--exe` and the same flags** as the run that produced the reports (stub addresses change, so never patch on top of an already-patched `--out`), and add `--overrides`:
```bash
python hotpatcher.py --exe Target.exe --address-log address-log.csv --out Target_patched.exe --patch-external --overrides verified_0001.json -f
```
*(Include `--csv avx2_hotspots.csv` too if you used one, or rely on `address-log.csv` which already stores all discovered and profiled addresses.)*
The console prints `Loaded N verified stub overrides (M skipped: not verified or modified after verification)`. In `Target_patched.exe.patch_report.json`, check `llm_overrides_applied` (each entry keeps `old_stub_asm`) and `llm_overrides_unused` (sites that never reached stub generation: they stay as before). Keep the reports of each round in their own folder (`round1/`, `round2/`) because the next run overwrites them; a second round uses the *new* reports, which only list what is still non-optimal/manual.

---

### Phase 4: Validation & Permanent Setup
1. Run `verify_pe.py` on every patched binary (`Target_patched.exe`, `Module_patched.dll`).
2. Deploy the patched binaries to the application folder **with `avx2_fix.dll` still injected and present**.
3. Launch and test representative areas; confirm `avx2_crash.txt` is not generated. If `avx2_hotspots.csv` logs new sites (e.g., from a newly loaded DLL or `.pdata` gap), repeat Step 4 with `--csv avx2_hotspots.csv --address-log address-log.csv`.
4. **Keep `avx2_fix.dll` injected permanently** as a safety net against rare unpatched code paths.
5. To undo a refinement round, simply re-run Step 10 without `--overrides`; the baseline patch is regenerated.

---

## Complete Worked Example

Scenario: `Target.exe` (main binary) loads `Module.dll`, both compiled with AVX2/FMA3/BMI. Machine **A** has a legacy CPU (AVX1 only) and runs the app; machine **B** is any modern PC with native AVX2/FMA3/BMI2 used only if you want to verify `manual` patches in Phase 3. All commands run in one working folder.

```bash
# 0. Safety: keep untouched copies of everything you will modify
mkdir -p backup && cp Target.exe Module.dll backup/

# 1. User research & Phase 1 setup:
#    - Find and patch Target.exe's initial CPUID/AVX startup check (via Ghidra/IDA/x64dbg + custom script or hex edit)
#    - Inject avx2_fix.dll permanently into Target.exe's import table:
python avx2_fix.dll_to_PE_Imports.py Target.exe

# 2. First static patch pass (NO gameplay or avx2_hotspots.csv required yet!)
#    hotpatcher.py automatically scans .pdata and saves all found addresses into address-log.csv.
python hotpatcher.py --exe Target.exe --address-log address-log.csv --out Target_patched.exe -f

# 3. Deploy Target_patched.exe (renamed to Target.exe) + avx2_fix.dll and run on Machine A.
#    If avx2_hotspots.csv logs any extra runtime sites (e.g., .pdata gaps or Module.dll with Status=need_external_patch),
#    re-run hotpatcher.py against your clean Target.exe (from step 1) with --csv and --patch-external:
python hotpatcher.py --exe Target.exe --csv avx2_hotspots.csv --address-log address-log.csv --out Target_patched.exe --patch-external --external-dir "/path/to/app/folder/" -f
#    Produces: Target_patched.exe, Module_patched.dll (external) and, next to each:
#    *.patch_report.json, *.patched_addresses.csv, *.manual_patches.{txt,json}, *.non_optimal_patches.{txt,csv,json}
#    (manual/non-optimal files are written only when there is something to report)
mkdir -p round1 && cp Target_patched.exe.*.json Module_patched.dll.*.json round1/

# 4. Test the updated binaries on Machine A (with avx2_fix.dll still injected).
#    Repeat step 3 until avx2_hotspots.csv stops growing. Any remaining unpatched site is emulated safely at runtime.

# 5. Refinement (optional): pack non-optimal and manual entries.
#    Omit --min-hits 1 to include automatically discovered (hits=0) sites too, or add --min-hits 1 to pack only runtime-hit sites.
#    Omitting --skip-tags is completely safe; add --skip-tags COALESCED_OR_STOLEN,BRANCHES only if you want fewer tokens.
python llm_patch_pack.py pack round1/Target_patched.exe.non_optimal_patches.json round1/Target_patched.exe.manual_patches.json round1/Module_patched.dll.non_optimal_patches.json round1/Module_patched.dll.manual_patches.json --out packs

# 6. For each packs/batch_NNNN.txt: paste into the LLM, save the reply as resp_NNNN.json

# 7-8. Validate AND verify by execution in one command (strict, same --reports every time).
#      Non-optimal entries pass/fail here on Machine A.
python llm_patch_pack.py check resp_0001.json --out verified_0001.json --jobs 8 --reports round1/Target_patched.exe.non_optimal_patches.json round1/Target_patched.exe.manual_patches.json round1/Module_patched.dll.non_optimal_patches.json round1/Module_patched.dll.manual_patches.json
#    Manual entries print "unverifiable ... oracle could not be executed" on Machine A (because Machine A lacks AVX2/FMA/BMI ISA).
#    -> On Machine B (native AVX2 CPU): copy round1/*.json + resp_0001.json, run the same command (use --out verified_hw.json),
#       then pass both verified files to the hotpatcher (--overrides is repeatable).

# 9. Rebuild from the SAME clean input binary + address-log.csv with the verified overrides
python hotpatcher.py --exe Target.exe --csv avx2_hotspots.csv --address-log address-log.csv --out Target_patched.exe --patch-external --external-dir "/path/to/app/folder/" --overrides verified_0001.json -f
#    -> "Loaded N verified stub overrides (M skipped ...)"; check llm_overrides_applied / llm_overrides_unused
#       in Target_patched.exe.patch_report.json and Module_patched.dll.patch_report.json

# 10. Validate with verify_pe.py and test with avx2_fix.dll permanently injected
python verify_pe.py Target_patched.exe
```

What happens to each kind of site in this example:

| Site | Step that handles it | Final state |
|---|---|---|
| Plain AVX2/BMI/FMA instruction inside `.pdata` | 2 (static `.pdata` scan) | Patched before first launch |
| Runtime-only / `.pdata`-gap instruction | 3-4 (`avx2_hotspots.csv` + `address-log.csv`) | Caught by `avx2_fix.dll`, logged to `address-log.csv`, and statically patched on next pass |
| Patched with a scratch-register / branchy stub (*non-optimal*) | 5-9 | Replaced by a verified cheaper stub, or the original stub stays |
| Not patchable automatically (*manual*): short instruction inside tight branch targets, or an unimplemented mnemonic | 5-9 | Patched with a verified LLM stub (verified on Machine B), or stays safely handled by `avx2_fix.dll` |
| Site inside `Module.dll` | 3 (`--patch-external`), 5-9 with `module = module.dll` | `Module_patched.dll` (rename/replace backup as needed) with the same fallbacks |
| `LZCNT`/`TZCNT` (silent aliasing on old CPUs) | Runtime trap + step 2/3 | Trapped by `avx2_fix.dll`, statically patched by `hotpatcher.py` |

If an external DLL cannot be located automatically, pass `--external-dir <folder>`, or patch it directly: `python hotpatcher.py --exe Module.dll --csv avx2_hotspots.csv --address-log address-log.csv --out Module_patched.dll -f`.

### Safety checklist
- Originals are backed up; every `hotpatcher.py` run writes to a new `--out`.
- No `--liveness`, `--lahf`, or `--unsafe-merge` anywhere.
- `avx2_fix.dll` stays injected permanently as a runtime safety fallback.
- Only `verified.json` files go to `--overrides`; the hotpatcher ignores unverified or edited entries.
- `llm_patch_pack.py check` runs in strict mode (no `--trust-liveness`).
- Step 9 reuses the same clean `--exe`, `--address-log`/`--csv`, and flags as the run that produced the reports.
- Run `--dry-run` before the first real run of any new combination of flags.

### Troubleshooting
| Symptom | Cause / action |
|---|---|
| `unverifiable: the oracle (hardware) could not be executed on this CPU/environment` | Your CPU lacks the original instruction's ISA (e.g., native AVX2/FMA3/BMI2). Run `check` on a modern PC/VM (only the JSON files are needed). |
| `unverifiable: the report has no stub_bytes_hex` | Reports were produced by an older `hotpatcher.py`; regenerate them. |
| `FAIL ... r11/rax/flags differs` | The stub clobbers live state. Strict mode is working as intended; ask for a version that saves/restores it or skip. |
| `FAIL ... the candidate crashed` | Illegal instruction, read past the original operand, or misaligned/invalid access. |
| `Loaded N ... (M skipped)` with M > 0 | Entries missing `verification.passed`, or edited after verification. Re-run `check`. |
| `llm_overrides_unused` is not empty | The site never reached stub generation (skipped earlier). It remains as before. |
| `rip@ ... is not near any rip_target_vas` / `outside the original operand` | The stub reads memory the original instruction did not read; rewrite it or `skip`. |
