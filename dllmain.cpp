#include <windows.h>
#include <immintrin.h>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <mutex>
#include <string>
#include <vector>
#include <Zydis/Zydis.h>
#include "AddressResolver.h"
#include "Profiler.h"

// EFLAGS Bit Constants
constexpr DWORD EFLAGS_CF = 0x0001;
constexpr DWORD EFLAGS_PF = 0x0004;
constexpr DWORD EFLAGS_AF = 0x0010;
constexpr DWORD EFLAGS_ZF = 0x0040;
constexpr DWORD EFLAGS_SF = 0x0080;
constexpr DWORD EFLAGS_OF = 0x0800;

// -------------------------------------------------------------
// Register Structures & Conversion Helpers
// -------------------------------------------------------------

union YMMReg {
    float    f32[8];
    double   f64[4];
    uint32_t u32[8];
    int32_t  i32[8];
    uint64_t u64[4];
    int64_t  i64[4];
    uint16_t u16[16];
    uint8_t  u8[32];
    __m128   xmm[2];
    __m256   ymm;
    __m256d  ymmd;
};

// -------------------------------------------------------------
// BMI2 Bit-Manipulation Helpers
// -------------------------------------------------------------

static inline uint64_t EmulatePext(uint64_t val, uint64_t mask) {
    uint64_t res = 0;
    uint64_t outBit = 1;
    while (mask) {
        const uint64_t lowest = mask & (0 - mask); // lowest set bit
        if (val & lowest) res |= outBit;
        outBit <<= 1;
        mask &= mask - 1;
    }
    return res;
}

static inline uint64_t EmulatePdep(uint64_t val, uint64_t mask) {
    uint64_t res = 0;
    uint64_t inBit = 1;
    while (mask) {
        const uint64_t lowest = mask & (0 - mask);
        if (val & inBit) res |= lowest;
        inBit <<= 1;
        mask &= mask - 1;
    }
    return res;
}

// Half-precision (FP16) <-> Single-precision (FP32)
static inline float HalfToFloat(uint16_t h) {
    uint32_t sign = (h & 0x8000) << 16;
    uint32_t exp  = (h & 0x7C00) >> 10;
    uint32_t mant = (h & 0x03FF);
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) f = sign;
        else {
            exp = 1;
            while ((mant & 0x0400) == 0) { mant <<= 1; exp--; }
            mant &= 0x03FF;
            f = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
        }
    } else if (exp == 0x1F) {
        f = sign | 0x7F800000 | (mant << 13);
    } else {
        f = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float result;
    std::memcpy(&result, &f, sizeof(float));
    return result;
}

static inline uint16_t FloatToHalf(float f) {
    uint32_t x;
    std::memcpy(&x, &f, sizeof(float));
    uint32_t sign = (x >> 31) & 1;
    uint32_t exp  = (x >> 23) & 0xFF;
    uint32_t mant = x & 0x7FFFFF;
    if (exp == 0xFF) return (uint16_t)((sign << 15) | 0x7C00 | (mant ? 0x0200 : 0));
    int newExp = (int)exp - 127 + 15;
    if (newExp >= 31) return (uint16_t)((sign << 15) | 0x7C00);
    if (newExp <= 0) {
        if (10 - newExp > 31) return (uint16_t)(sign << 15);
        mant = (mant | 0x800000) >> (1 - newExp);
        return (uint16_t)((sign << 15) | (mant >> 13));
    }
    return (uint16_t)((sign << 15) | (newExp << 10) | (mant >> 13));
}

// -------------------------------------------------------------
// Register Accessors
// -------------------------------------------------------------

static inline int GetVecRegIdx(ZydisRegister reg) {
    if (reg >= ZYDIS_REGISTER_YMM0 && reg <= ZYDIS_REGISTER_YMM15)
        return reg - ZYDIS_REGISTER_YMM0;
    if (reg >= ZYDIS_REGISTER_XMM0 && reg <= ZYDIS_REGISTER_XMM15)
        return reg - ZYDIS_REGISTER_XMM0;
    return -1;
}

static inline bool GetCtxXStateMask(PCONTEXT ctx, DWORD64* outMask) {
    using FnGet = BOOL(WINAPI*)(PCONTEXT, PDWORD64);
    static FnGet fn = []() -> FnGet {
        HMODULE k32 = GetModuleHandleA("kernel32.dll");
        FnGet f = k32 ? (FnGet)GetProcAddress(k32, "GetXStateFeaturesMask") : nullptr;
        if (!f) {
            HMODULE kb = GetModuleHandleA("kernelbase.dll");
            f = kb ? (FnGet)GetProcAddress(kb, "GetXStateFeaturesMask") : nullptr;
        }
        return f;
    }();
    return fn && fn(ctx, outMask);
}

static inline bool SetCtxXStateMask(PCONTEXT ctx, DWORD64 mask) {
    using FnSet = BOOL(WINAPI*)(PCONTEXT, DWORD64);
    static FnSet fn = []() -> FnSet {
        HMODULE k32 = GetModuleHandleA("kernel32.dll");
        FnSet f = k32 ? (FnSet)GetProcAddress(k32, "SetXStateFeaturesMask") : nullptr;
        if (!f) {
            HMODULE kb = GetModuleHandleA("kernelbase.dll");
            f = kb ? (FnSet)GetProcAddress(kb, "SetXStateFeaturesMask") : nullptr;
        }
        return f;
    }();
    return fn && fn(ctx, mask);
}

// ---- Cached XState helpers: these Win32 calls ran 3-4x per emulated instruction ----
static inline DWORD64 CachedEnabledXStateFeatures() {
    static const DWORD64 v = GetEnabledXStateFeatures(); // constant for the whole process
    return v;
}

static thread_local PCONTEXT t_ymmCtx = nullptr; // reset at the start of every exception
static thread_local PVOID    t_ymmHi  = nullptr;
static thread_local DWORD    t_ymmLen = 0;

static inline PVOID CachedLocateXStateFeature(PCONTEXT ctx, DWORD feature, PDWORD length) {
    if (feature == XSTATE_AVX) {
        if (t_ymmCtx == ctx && t_ymmHi) {
            if (length) *length = t_ymmLen;
            return t_ymmHi;
        }
        DWORD len = 0;
        PVOID p = LocateXStateFeature(ctx, feature, &len);
        if (p) { t_ymmCtx = ctx; t_ymmHi = p; t_ymmLen = len; }
        if (length) *length = len;
        return p;
    }
    return LocateXStateFeature(ctx, feature, length);
}

// From here on, every call in this file goes through the cached versions.
#define GetEnabledXStateFeatures CachedEnabledXStateFeatures
#define LocateXStateFeature      CachedLocateXStateFeature

static inline YMMReg ReadYMM(PCONTEXT ctx, int regIdx) {
    YMMReg reg{};
    if (regIdx < 0 || regIdx > 15) return reg;
    PM128A xmmSource = &ctx->Xmm0 + regIdx;
    std::memcpy(&reg.xmm[0], xmmSource, sizeof(M128A));

    DWORD64 featureMask = GetEnabledXStateFeatures();
    if ((featureMask & XSTATE_MASK_AVX) != 0) {
        DWORD64 ctxMask = 0;
        bool hasMask = GetCtxXStateMask(ctx, &ctxMask);
        if (!hasMask || (ctxMask & XSTATE_MASK_AVX) != 0) {
            DWORD length = 0;
            PM128A ymmHi = (PM128A)LocateXStateFeature(ctx, XSTATE_AVX, &length);
            if (ymmHi) std::memcpy(&reg.xmm[1], &ymmHi[regIdx], sizeof(M128A));
        }
    }
    return reg;
}

static inline void WriteYMM(PCONTEXT ctx, int regIdx, const YMMReg& reg, bool is256) {
    if (regIdx < 0 || regIdx > 15) return;
    PM128A xmmDest = &ctx->Xmm0 + regIdx;
    std::memcpy(xmmDest, &reg.xmm[0], sizeof(M128A));

    DWORD64 featureMask = GetEnabledXStateFeatures();
    if ((featureMask & XSTATE_MASK_AVX) != 0) {
        DWORD64 ctxMask = 0;
        bool hasMask = GetCtxXStateMask(ctx, &ctxMask);
        bool avxWasInit = hasMask && ((ctxMask & XSTATE_MASK_AVX) == 0);

        if (avxWasInit) {
            if (!is256) {
                // Upper bits of all YMM registers are already 0 (init state)
                return;
            }
            SetCtxXStateMask(ctx, ctxMask | XSTATE_MASK_AVX);
        }

        DWORD length = 0;
        PM128A ymmHi = (PM128A)LocateXStateFeature(ctx, XSTATE_AVX, &length);
        if (ymmHi) {
            if (avxWasInit) {
                // Clear stale upper halves for the other 15 YMM registers before enabling AVX state
                std::memset(ymmHi, 0, length < 256 ? length : 256);
            }
            if (is256) std::memcpy(&ymmHi[regIdx], &reg.xmm[1], sizeof(M128A));
            else std::memset(&ymmHi[regIdx], 0, sizeof(M128A)); // VEX 128 zeroes upper bits
        }
    }
}

static inline void SetGprValue(PCONTEXT ctx, ZydisRegister reg, uint64_t val) {
    uint64_t* p = GetGprContextPtr(ctx, reg);
    if (p) *p = val;
}

static inline void SetGprValueWidth(PCONTEXT ctx, ZydisRegister reg, uint64_t val, uint16_t width) {
    uint64_t* p = GetGprContextPtr(ctx, reg);
    if (!p) return;
    if (width == 64) {
        *p = val;
    } else if (width == 32) {
        // x86-64 architectural rule: writing 32-bit GPR zeroes the upper 32 bits
        *p = (uint32_t)val;
    } else if (width == 16) {
        *p = (*p & ~0xFFFFULL) | (val & 0xFFFFULL);
    } else if (width == 8) {
        if (reg == ZYDIS_REGISTER_AH || reg == ZYDIS_REGISTER_CH || reg == ZYDIS_REGISTER_DH || reg == ZYDIS_REGISTER_BH) {
            *p = (*p & ~0xFF00ULL) | ((val & 0xFFULL) << 8);
        } else {
            *p = (*p & ~0xFFULL) | (val & 0xFFULL);
        }
    }
}

static inline uint64_t GetGprValue(PCONTEXT ctx, ZydisRegister reg) {
    uint64_t* p = GetGprContextPtr(ctx, reg);
    if (!p) return 0;
    if (reg == ZYDIS_REGISTER_AH || reg == ZYDIS_REGISTER_CH || reg == ZYDIS_REGISTER_DH || reg == ZYDIS_REGISTER_BH) {
        return (*p >> 8) & 0xFF;
    }
    return *p;
}

// -------------------------------------------------------------
// Universal FMA3 Handler (All 48 combinations)
// -------------------------------------------------------------

enum FmaOp { FMA_ADD, FMA_SUB, FMA_NADD, FMA_NSUB, FMA_ADDSUB, FMA_SUBADD };
enum FmaOrder { FMA_132, FMA_213, FMA_231 };

struct FmaDesc {
    bool     valid    = false;
    bool     isDouble = false;
    bool     isScalar = false;
    FmaOp    op       = FMA_ADD;
    FmaOrder order    = FMA_213;
};

// Built ONCE (thread-safe magic static) by parsing every mnemonic string.
static const FmaDesc& LookupFma(ZydisMnemonic m) {
    static FmaDesc table[ZYDIS_MNEMONIC_MAX_VALUE + 1];
    static const bool built = []() {
        for (int i = 0; i <= ZYDIS_MNEMONIC_MAX_VALUE; i++) {
            const char* name = ZydisMnemonicGetString((ZydisMnemonic)i);
            if (!name || name[0] != 'v' || name[1] != 'f') continue;

            FmaDesc d;
            if (strstr(name, "fmaddsub"))      d.op = FMA_ADDSUB;
            else if (strstr(name, "fmsubadd")) d.op = FMA_SUBADD;
            else if (strstr(name, "nmsub"))    d.op = FMA_NSUB;
            else if (strstr(name, "nmadd"))    d.op = FMA_NADD;
            else if (strstr(name, "msub"))     d.op = FMA_SUB;
            else if (strstr(name, "madd"))     d.op = FMA_ADD;
            else continue;

            if (strstr(name, "132"))      d.order = FMA_132;
            else if (strstr(name, "231")) d.order = FMA_231;
            else if (strstr(name, "213")) d.order = FMA_213;
            else continue;

            size_t n = strlen(name);
            if (n < 2) continue;
            char c1 = name[n - 2], c2 = name[n - 1];
            if (!((c1 == 'p' || c1 == 's') && (c2 == 's' || c2 == 'd'))) continue;
            d.isDouble = (c2 == 'd');
            d.isScalar = (c1 == 's');
            d.valid = true;
            table[i] = d;
        }
        return true;
    }();
    (void)built;
    return table[m];
}

static bool EmulateFMA(PCONTEXT ctx, const ZydisDecodedInstruction& ins, const ZydisDecodedOperand* operands) {
    const FmaDesc& desc = LookupFma(ins.mnemonic);
    if (!desc.valid) return false;

    const FmaOp op = desc.op;
    const FmaOrder order = desc.order;
    const bool isDouble = desc.isDouble;
    const bool isScalar = desc.isScalar;
    bool is256 = (ins.operand_width == 256) || (operands[0].size == 256);

    int dstIdx  = GetVecRegIdx(operands[0].reg.value);
    int src2Idx = GetVecRegIdx(operands[1].reg.value);

    YMMReg dst  = ReadYMM(ctx, dstIdx);
    YMMReg src2 = ReadYMM(ctx, src2Idx);
    YMMReg src3{};

    // FMA scalar upper lanes come from SRC1:
    // 132 -> original DEST
    // 213/231 -> SRC2
    const YMMReg scalarSrc1 = (order == FMA_132) ? dst : src2;

    if (operands[2].type == ZYDIS_OPERAND_TYPE_MEMORY) {
        uint8_t* addr = ResolveAddress(ctx, &operands[2].mem, ins.length);
        size_t copyLen = isScalar ? (isDouble ? 8 : 4) : (is256 ? 32 : 16);
        std::memcpy(&src3, addr, copyLen);
    } else {
        int src3Idx = GetVecRegIdx(operands[2].reg.value);
        src3 = ReadYMM(ctx, src3Idx);
    }

    if (isDouble) {
        int lanes = isScalar ? 1 : (is256 ? 4 : 2);
        for (int i = 0; i < lanes; i++) {
            double a = 0, b = 0, c = 0;
            if (order == FMA_132)      { a = dst.f64[i];  b = src3.f64[i]; c = src2.f64[i]; }
            else if (order == FMA_213) { a = src2.f64[i]; b = dst.f64[i];  c = src3.f64[i]; }
            else if (order == FMA_231) { a = src2.f64[i]; b = src3.f64[i]; c = dst.f64[i];  }

            switch (op) {
                case FMA_ADD:
                    dst.f64[i] = std::fma(a, b, c);
                    break;

                case FMA_SUB:
                    dst.f64[i] = std::fma(a, b, -c);
                    break;

                case FMA_NADD:
                    dst.f64[i] = std::fma(-a, b, c);
                    break;

                case FMA_NSUB:
                    dst.f64[i] = std::fma(-a, b, -c);
                    break;

                case FMA_ADDSUB:
                    dst.f64[i] = std::fma(a, b, (i & 1) ? c : -c);
                    break;

                case FMA_SUBADD:
                    dst.f64[i] = std::fma(a, b, (i & 1) ? -c : c);
                    break;
            }
        }
        if (isScalar) {
            dst.f64[1] = scalarSrc1.f64[1];
        }
    } else {
        int lanes = isScalar ? 1 : (is256 ? 8 : 4);
        for (int i = 0; i < lanes; i++) {
            float a = 0, b = 0, c = 0;
            if (order == FMA_132)      { a = dst.f32[i];  b = src3.f32[i]; c = src2.f32[i]; }
            else if (order == FMA_213) { a = src2.f32[i]; b = dst.f32[i];  c = src3.f32[i]; }
            else if (order == FMA_231) { a = src2.f32[i]; b = src3.f32[i]; c = dst.f32[i];  }

            switch (op) {
                case FMA_ADD:
                    dst.f32[i] = std::fma(a, b, c);
                    break;

                case FMA_SUB:
                    dst.f32[i] = std::fma(a, b, -c);
                    break;

                case FMA_NADD:
                    dst.f32[i] = std::fma(-a, b, c);
                    break;

                case FMA_NSUB:
                    dst.f32[i] = std::fma(-a, b, -c);
                    break;

                case FMA_ADDSUB:
                    dst.f32[i] = std::fma(a, b, (i & 1) ? c : -c);
                    break;

                case FMA_SUBADD:
                    dst.f32[i] = std::fma(a, b, (i & 1) ? -c : c);
                    break;
            }
        }
        if (isScalar) {
            dst.f32[1] = scalarSrc1.f32[1];
            dst.f32[2] = scalarSrc1.f32[2];
            dst.f32[3] = scalarSrc1.f32[3];
        }
    }

    WriteYMM(ctx, dstIdx, dst, is256);
    return true;
}

// -------------------------------------------------------------
// Vectored Exception Handler
// -------------------------------------------------------------

PVOID g_vehHandle = nullptr;
uintptr_t g_gameBase = 0;
uint32_t g_gameImageSize = 0;
ZydisDecoder g_decoder;

static void GetModuleAndOffset(uintptr_t addr, char* modName, size_t modNameSize, uintptr_t& modBase, uintptr_t& offset, bool& isExternal) {
    isExternal = (g_gameImageSize > 0) && (addr < g_gameBase || (addr - g_gameBase) >= g_gameImageSize);
    HMODULE hMod = NULL;
    if (GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                           GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                           reinterpret_cast<LPCSTR>(addr), &hMod) && hMod) {
        modBase = reinterpret_cast<uintptr_t>(hMod);
        offset = addr - modBase;
        if (modBase != g_gameBase) isExternal = true;
        char fullPath[MAX_PATH] = {0};
        if (GetModuleFileNameA(hMod, fullPath, MAX_PATH) > 0) {
            const char* slash = strrchr(fullPath, '\\');
            if (!slash) slash = strrchr(fullPath, '/');
            strcpy_s(modName, modNameSize, slash ? (slash + 1) : fullPath);
        } else {
            strcpy_s(modName, modNameSize, isExternal ? "UNKNOWN_EXTERNAL" : "MAIN");
        }
    } else {
        modBase = 0;
        offset = addr;
        strcpy_s(modName, modNameSize, isExternal ? "UNKNOWN_EXTERNAL" : "MAIN");
    }
}

static bool GetImageSectionName(
    uintptr_t moduleBase,
    uintptr_t address,
    char* output,
    size_t outputSize,
    uint32_t* outputRva = nullptr
) {
    if (!moduleBase || address < moduleBase || !output || outputSize < 9) {
        return false;
    }

    output[0] = '\0';

    const uintptr_t rvaValue = address - moduleBase;

    if (rvaValue > UINT32_MAX) return false;

    const auto* dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(moduleBase);

    if (dos->e_magic != IMAGE_DOS_SIGNATURE) return false;
    if (dos->e_lfanew <= 0) return false;

    const auto* nt = reinterpret_cast<const IMAGE_NT_HEADERS64*>(
        moduleBase + dos->e_lfanew
    );

    if (nt->Signature != IMAGE_NT_SIGNATURE ||
        nt->OptionalHeader.Magic != IMAGE_NT_OPTIONAL_HDR64_MAGIC) {
        return false;
    }

    const uint32_t rva = static_cast<uint32_t>(rvaValue);

    if (rva >= nt->OptionalHeader.SizeOfImage) return false;
    if (nt->FileHeader.NumberOfSections > 96) return false;

    const IMAGE_SECTION_HEADER* sections = IMAGE_FIRST_SECTION(nt);

    for (WORD i = 0; i < nt->FileHeader.NumberOfSections; ++i) {
        const IMAGE_SECTION_HEADER& sec = sections[i];

        const uint32_t start = sec.VirtualAddress;
        const uint32_t span = std::max(
            sec.Misc.VirtualSize,
            sec.SizeOfRawData
        );

        if (rva < start || (rva - start) >= span) continue;

        std::memcpy(output, sec.Name, 8);
        output[8] = '\0';

        if (outputRva) *outputRva = rva;

        return true;
    }

    return false;
}


static void WriteCrashSummary(std::ofstream& f, PEXCEPTION_POINTERS pEx, const ZydisDecodedInstruction* ins, const char* insText) {
    PCONTEXT ctx = pEx->ContextRecord;
    DWORD code = pEx->ExceptionRecord->ExceptionCode;
    uintptr_t rip = ctx->Rip;

    char modName[MAX_PATH] = {0};
    uintptr_t modBase = 0;
    uintptr_t modOffset = 0;
    bool isExternal = false;
    GetModuleAndOffset(rip, modName, sizeof(modName), modBase, modOffset, isExternal);

    char faultSection[9]{};
    uint32_t faultSectionRva = 0;

    const bool hasSection = GetImageSectionName(
        modBase,
        rip,
        faultSection,
        sizeof(faultSection),
        &faultSectionRva
    );

    f << "================================================================================\n";
    f << "                           CRASH DIAGNOSTIC SUMMARY                             \n";
    f << "================================================================================\n";
    f << "FAULT REASON      : ";
    if (code == EXCEPTION_ILLEGAL_INSTRUCTION)      f << "ILLEGAL INSTRUCTION (#UD - Missing CPU Feature)\n";
    else if (code == EXCEPTION_ACCESS_VIOLATION)   f << "ACCESS VIOLATION (Invalid Memory Access)\n";
    else if (code == EXCEPTION_INT_DIVIDE_BY_ZERO) f << "INTEGER DIVIDE BY ZERO\n";
    else                                           f << "EXCEPTION CODE 0x" << std::hex << code << "\n";
    f << "ORIGIN            : " << (isExternal ? "EXTERNAL MODULE (outside main executable)" : "MAIN EXECUTABLE") << "\n";
    f << "FAULT MODULE      : " << modName << " (Base: 0x" << std::hex << modBase << ")\n";
    f << "MODULE RVA        : 0x" << std::hex << modOffset << "\n";
    f << "FAULT SECTION     : "
      << (hasSection ? faultSection : "UNKNOWN")
      << "\n";
    f << "SECTION RVA       : 0x" << std::hex << faultSectionRva << "\n";
    f << "ABSOLUTE RIP / VA : 0x" << std::hex << rip << "\n";
    f << "INSTRUCTION       : " << (insText && insText[0] ? insText : "Unknown / Decode Failed") << "\n";

    if (ins && ins->length > 0) {
        f << "OPCODE BYTES      : ";
        uint8_t* pb = reinterpret_cast<uint8_t*>(rip);
        for (uint8_t i = 0; i < ins->length; i++) {
            char bbuf[4];
            std::snprintf(bbuf, sizeof(bbuf), "%02X ", pb[i]);
            f << bbuf;
        }
        f << "\n";
    }

    if (code == EXCEPTION_ACCESS_VIOLATION && pEx->ExceptionRecord->NumberParameters >= 2) {
        ULONG_PTR avType = pEx->ExceptionRecord->ExceptionInformation[0];
        ULONG_PTR avAddr = pEx->ExceptionRecord->ExceptionInformation[1];
        f << "VIOLATION TYPE    : " << (avType == 0 ? "READ" : (avType == 1 ? "WRITE" : "EXECUTE"))
          << " at target address 0x" << std::hex << avAddr << "\n";
    }

    f << "\nPRIMARY REGISTERS AT FAULT:\n";
    f << "  RAX: 0x" << std::hex << ctx->Rax << "  RBX: 0x" << ctx->Rbx
      << "  RCX: 0x" << ctx->Rcx << "  RDX: 0x" << ctx->Rdx << "\n";
    f << "  RSI: 0x" << ctx->Rsi << "  RDI: 0x" << ctx->Rdi
      << "  RBP: 0x" << ctx->Rbp << "  RSP: 0x" << ctx->Rsp << "\n";
    f << "  R8 : 0x" << ctx->R8  << "  R9 : 0x" << ctx->R9
      << "  R10: 0x" << ctx->R10 << "  R11: 0x" << ctx->R11 << "\n";

    f << "\nRECOMMENDED ACTION:\n";
    if (isExternal) {
        f << "  - External address found at " << modName << " + 0x" << std::hex << modOffset
          << " (VA: 0x" << rip << ").\n";
        f << "  - Logged in avx2_hotspots.csv with Status/Reason: need_external_patch.\n";
        f << "  - Patch the external DLL directly with hotpatcher.py:\n";
        f << "      python hotpatcher.py --exe \"" << modName << "\" --csv avx2_hotspots.csv --out \"" << modName << ".patched.dll\" --no-gap-scan -f\n";
        f << "    or pass --patch-external when running hotpatcher.py on the main executable.\n";
    }
    if (code == EXCEPTION_ILLEGAL_INSTRUCTION) {
        f << "  - Ensure mnemonic ["
          << (ins ? ZydisMnemonicGetString(ins->mnemonic) : "UNKNOWN")
          << "] is emulated in dllmain.cpp or patched by hotpatcher.py.\n";
    } else if (code == EXCEPTION_ACCESS_VIOLATION) {
        f << "  - A register used for pointer addressing held an unmapped or bad pointer.\n";
        f << "  - Check if a previous emulated instruction incorrectly modified flags or register values.\n";
    }
    f << "================================================================================\n\n";
    f.flush();
}

// -------------------------------------------------------------
// Chronological Emulation Trace Ring Buffer
// -------------------------------------------------------------
constexpr size_t TRACE_CAP = 256;

struct TraceEntry {
    uint64_t seq = 0;
    DWORD tid = 0;
    uintptr_t rva = 0;
    const char* mnemonic = "";
    uint8_t len = 0;
    uint8_t bytes[15] = {0};
    bool handled = false;
    DWORD eflagsPre = 0;
    DWORD eflagsPost = 0;
    uint64_t gprPre[16] = {0};
    uint64_t gprPost[16] = {0};
    M128A xmmPre[16]{};
    M128A xmmPost[16]{};
    M128A ymmHiPre[16]{};
    M128A ymmHiPost[16]{};
    bool avxPre = false;
    bool avxPost = false;
};

struct ThreadTraceRing {
    TraceEntry entries[TRACE_CAP]{};
    uint64_t nextSeq = 0;
    size_t count = 0;
};

// Each thread owns an independent history.
// The VEH can write to its own ring without a cross-thread mutex.
static thread_local ThreadTraceRing g_threadTrace{};

static bool g_fullTrace = false;

// -------------------------------------------------------------
// Silent-Alias Trapping (LZCNT -> BSR, TZCNT -> BSF)
// -------------------------------------------------------------
// On Sandy/Ivy Bridge (no ABM/BMI1), F3 0F BD (LZCNT) and F3 0F BC (TZCNT)
// silently execute as BSR/BSF instead of raising #UD. We locate them in
// immutable executable sections at startup, store their decoded info, and
// overwrite their first 2 bytes with UD2 (0F 0B) so Avx2VehHandler emulates them.

struct PatchedInst {
    uintptr_t addr = 0;
    ZydisDecodedInstruction ins{};
    ZydisDecodedOperand operands[ZYDIS_MAX_OPERAND_COUNT]{};
    uint8_t origBytes[15]{};
    char secName[9]{};
    bool inPdata = false;
};

static std::vector<PatchedInst> g_patchedInsts;
static size_t g_patchedLzcntCount = 0;
static size_t g_patchedTzcntCount = 0;
static uintptr_t g_firstUdRva = 0;
static std::once_flag g_patchOnce;

struct ExHistEntry {
    uint64_t seq = 0;
    DWORD code = 0;
    DWORD tid = 0;
    uintptr_t rip = 0;
    uintptr_t rva = 0;
    ULONG_PTR avAddr = 0;
};
constexpr size_t EX_HIST_CAP = 64;
static ExHistEntry g_exHist[EX_HIST_CAP];
static uint64_t g_exHistSeq = 0;
static std::mutex g_exHistMutex;

static inline void RecordExHist(DWORD code, PCONTEXT ctx, PEXCEPTION_RECORD rec) {
    ExHistEntry e{};
    e.code = code;
    e.tid = GetCurrentThreadId();
    e.rip = (uintptr_t)ctx->Rip;
    e.rva = e.rip - g_gameBase;
    e.avAddr = (rec->NumberParameters >= 2) ? rec->ExceptionInformation[1] : 0;
    std::lock_guard<std::mutex> lock(g_exHistMutex);
    e.seq = g_exHistSeq++;
    g_exHist[e.seq % EX_HIST_CAP] = e;
}

static inline const PatchedInst* FindPatchedInst(uintptr_t addr) {
    auto it = std::lower_bound(
        g_patchedInsts.begin(), g_patchedInsts.end(), addr,
        [](const PatchedInst& e, uintptr_t target) { return e.addr < target; });
    if (it != g_patchedInsts.end() && it->addr == addr) {
        return &(*it);
    }
    return nullptr;
}

// -------------------------------------------------------------
// Shared lock-free decoded-instruction cache
// -------------------------------------------------------------
struct DecodedSite {
    uintptr_t address = 0;
    uint8_t   length  = 0;
    uint8_t   bytes[15]{};
    ZydisDecodedInstruction ins{};
    ZydisDecodedOperand operands[ZYDIS_MAX_OPERAND_COUNT]{};
};

constexpr size_t   SITE_CACHE_SLOTS = 8192; // power of two (pointers only: 64 KB)
constexpr uint32_t SITE_POOL_SIZE   = 4096; // max distinct cached sites (~3-4 MB, committed lazily)
static std::atomic<DecodedSite*> g_siteCache[SITE_CACHE_SLOTS];
static DecodedSite               g_sitePool[SITE_POOL_SIZE];
static std::atomic<uint32_t>     g_sitePoolNext{0};

// Returned pointer is valid until the next call on the same thread (scratch case)
// or forever (cached case). The VEH calls it once per exception.
static const DecodedSite* DecodeSiteCached(uintptr_t address) {
    const uint8_t* code = reinterpret_cast<const uint8_t*>(address);
    const size_t base = (size_t)((address ^ (address >> 12)) & (SITE_CACHE_SLOTS - 1));
    size_t freeSlot = (size_t)-1;

    for (size_t p = 0; p < 4; p++) { // tiny linear probe
        const size_t s = (base + p) & (SITE_CACHE_SLOTS - 1);
        DecodedSite* e = g_siteCache[s].load(std::memory_order_acquire);
        if (!e) { freeSlot = s; break; } // slots are never removed
        if (e->address == address && std::memcmp(e->bytes, code, e->length) == 0) return e;
    }

    static thread_local DecodedSite scratch;
    if (!ZYAN_SUCCESS(ZydisDecoderDecodeFull(&g_decoder, code, 15, &scratch.ins, scratch.operands))) return nullptr;
    const uint8_t len = scratch.ins.length;
    if (len == 0 || len > 15) return nullptr;
    scratch.address = address;
    scratch.length  = len;
    std::memcpy(scratch.bytes, code, len);

    if (freeSlot != (size_t)-1) {
        const uint32_t idx = g_sitePoolNext.fetch_add(1, std::memory_order_relaxed);
        if (idx < SITE_POOL_SIZE) {
            g_sitePool[idx] = scratch;
            DecodedSite* expected = nullptr;
            // If another thread won the slot, this pool entry is simply wasted.
            g_siteCache[freeSlot].compare_exchange_strong(expected, &g_sitePool[idx],
                                                          std::memory_order_release,
                                                          std::memory_order_relaxed);
        }
    }
    return &scratch;
}

static bool IsPlausibleUserCode(uintptr_t start, uintptr_t rangeEnd) {
    uintptr_t cur = start;
    for (int i = 0; i < 6; i++) {
        if (cur >= rangeEnd) return true;
        const uint8_t* p = reinterpret_cast<const uint8_t*>(cur);
        size_t avail = rangeEnd - cur;
        if (avail >= 2 && p[0] == 0x00 && p[1] == 0x00) return false;

        ZydisDecodedInstruction nextIns{};
        ZydisDecoderContext dctx{};
        if (!ZYAN_SUCCESS(ZydisDecoderDecodeInstruction(&g_decoder, &dctx, p, avail < 15 ? avail : 15, &nextIns))) {
            return false;
        }

        switch (nextIns.mnemonic) {
            case ZYDIS_MNEMONIC_HLT:
            case ZYDIS_MNEMONIC_IN:
            case ZYDIS_MNEMONIC_OUT:
            case ZYDIS_MNEMONIC_CLI:
            case ZYDIS_MNEMONIC_STI:
            case ZYDIS_MNEMONIC_IRET:
            case ZYDIS_MNEMONIC_IRETD:
            case ZYDIS_MNEMONIC_IRETQ:
            case ZYDIS_MNEMONIC_RDMSR:
            case ZYDIS_MNEMONIC_WRMSR:
            case ZYDIS_MNEMONIC_INVD:
            case ZYDIS_MNEMONIC_WBINVD:
            case ZYDIS_MNEMONIC_SWAPGS:
                return false;
            case ZYDIS_MNEMONIC_RET:
            case ZYDIS_MNEMONIC_CALL:
            case ZYDIS_MNEMONIC_INT3:
            case ZYDIS_MNEMONIC_UD2:
                return true;
            default: {
                const char* m = ZydisMnemonicGetString(nextIns.mnemonic);
                if (m && m[0] == 'j') return true;
                break;
            }
        }
        cur += nextIns.length;
    }
    return true;
}

static void ScanAndPatchLzcntTzcnt() {
    if (!g_gameBase) return;

    auto* dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(g_gameBase);
    if (dos->e_magic != IMAGE_DOS_SIGNATURE) return;

    auto* nt = reinterpret_cast<const IMAGE_NT_HEADERS64*>(g_gameBase + dos->e_lfanew);
    if (nt->Signature != IMAGE_NT_SIGNATURE ||
        nt->OptionalHeader.Magic != IMAGE_NT_OPTIONAL_HDR64_MAGIC) {
        return;
    }

    const uint32_t imageSize = nt->OptionalHeader.SizeOfImage;

    std::ofstream plog("avx2_patch.log");
    plog << "ImageBase: 0x" << std::hex << g_gameBase << " ImageSize: 0x" << imageSize << "\n";

    // 1. Only scan immutable game code (.impdata / .text). Do NOT scan .code (VMProtect RWX).
    struct AddrRange { uintptr_t begin; uintptr_t end; std::string name; };
    std::vector<AddrRange> execRanges;
    const IMAGE_SECTION_HEADER* secs = IMAGE_FIRST_SECTION(nt);
    for (WORD i = 0; i < nt->FileHeader.NumberOfSections; i++) {
        char secName[9] = {};
        std::memcpy(secName, secs[i].Name, 8);
        DWORD ch = secs[i].Characteristics;
        uint32_t va = secs[i].VirtualAddress;
        uint32_t vsize = secs[i].Misc.VirtualSize ? secs[i].Misc.VirtualSize : secs[i].SizeOfRawData;

        // Skip writable sections (0x80000000) and restrict strictly to game code
        bool isTargetCodeSec = (std::strcmp(secName, ".text") == 0 ||
                                std::strcmp(secName, ".impdata") == 0);
        bool scanIt = isTargetCodeSec &&
                      (ch & IMAGE_SCN_MEM_EXECUTE) &&
                      (ch & IMAGE_SCN_MEM_READ) &&
                      !(ch & IMAGE_SCN_MEM_WRITE) &&
                      !(ch & IMAGE_SCN_MEM_DISCARDABLE) &&
                      vsize > 0 && va < imageSize;

        plog << "Section [" << secName << "] VA=0x" << std::hex << va
             << " VSize=0x" << vsize << " Chars=0x" << ch
             << (scanIt ? " [SCAN]" : " [SKIP]") << "\n";

        if (scanIt) {
            if (vsize > imageSize - va) vsize = imageSize - va;
            uintptr_t cur = g_gameBase + va;
            uintptr_t secEnd = cur + vsize;
            while (cur < secEnd) {
                MEMORY_BASIC_INFORMATION mbi{};
                if (!VirtualQuery(reinterpret_cast<LPCVOID>(cur), &mbi, sizeof(mbi))) break;
                uintptr_t regEnd = reinterpret_cast<uintptr_t>(mbi.BaseAddress) + mbi.RegionSize;
                if (regEnd <= cur) break;
                uintptr_t chunkEnd = regEnd < secEnd ? regEnd : secEnd;
                DWORD prot = mbi.Protect & 0xFF;
                if (mbi.State == MEM_COMMIT &&
                    (prot == PAGE_EXECUTE_READ || prot == PAGE_EXECUTE_READWRITE) &&
                    !(mbi.Protect & PAGE_GUARD)) {
                    execRanges.push_back({ cur, chunkEnd, secName });
                }
                cur = chunkEnd;
            }
        }
    }
    plog.flush();

    // 2. Collect .pdata function ranges
    struct FnRange { uintptr_t begin; uintptr_t end; };
    std::vector<FnRange> pdataFuncs;
    const auto& excDir = nt->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_EXCEPTION];
    if (excDir.VirtualAddress != 0 && excDir.Size >= sizeof(IMAGE_RUNTIME_FUNCTION_ENTRY) &&
        excDir.VirtualAddress < imageSize && excDir.Size <= imageSize - excDir.VirtualAddress) {
        const auto* entries = reinterpret_cast<const IMAGE_RUNTIME_FUNCTION_ENTRY*>(g_gameBase + excDir.VirtualAddress);
        size_t count = excDir.Size / sizeof(IMAGE_RUNTIME_FUNCTION_ENTRY);
        pdataFuncs.reserve(count);
        for (size_t i = 0; i < count; i++) {
            if (entries[i].BeginAddress < entries[i].EndAddress && entries[i].EndAddress <= imageSize) {
                pdataFuncs.push_back({ g_gameBase + entries[i].BeginAddress, g_gameBase + entries[i].EndAddress });
            }
        }
        std::sort(pdataFuncs.begin(), pdataFuncs.end(),
                  [](const FnRange& a, const FnRange& b) { return a.begin < b.begin; });
    }

    auto ScanRange = [&](uintptr_t rangeStart, uintptr_t rangeEnd, const std::string& secName) {
        uintptr_t cur = rangeStart;
        while (cur < rangeEnd) {
            uint8_t b0 = *reinterpret_cast<const uint8_t*>(cur);
            if (b0 == 0xCC || b0 == 0x90 || b0 == 0x00) {
                cur++;
                continue;
            }

            size_t avail = rangeEnd - cur;
            size_t maxLen = avail < 15 ? avail : 15;
            ZydisDecodedInstruction ins{};
            ZydisDecoderContext dctx{};
            if (!ZYAN_SUCCESS(ZydisDecoderDecodeInstruction(&g_decoder, &dctx,
                                                            reinterpret_cast<const void*>(cur), maxLen, &ins))) {
                cur++;
                continue;
            }

            // Both LZCNT and TZCNT must be trapped: when input is 0, TZCNT returns
            // the operand width (32/64) and sets CF=1. Running as hardware BSF leaves 0,
            // which causes a NULL-pointer dereference (read access to 0x0 at 0x14434614f).
            if (ins.mnemonic == ZYDIS_MNEMONIC_LZCNT || ins.mnemonic == ZYDIS_MNEMONIC_TZCNT) {
                const uint8_t* raw = reinterpret_cast<const uint8_t*>(cur);
                bool validPrefix = (raw[0] == 0xF3) || (raw[0] == 0x66 && raw[1] == 0xF3);
                if (validPrefix && ins.length >= 4 && !(ins.attributes & ZYDIS_ATTRIB_HAS_LOCK)) {
                    PatchedInst pi{};
                    pi.addr = cur;
                    pi.inPdata = true;
                    std::strncpy(pi.secName, secName.c_str(), 8);
                    if (ZYAN_SUCCESS(ZydisDecoderDecodeFull(&g_decoder, reinterpret_cast<const void*>(cur),
                                                            maxLen, &pi.ins, pi.operands)) &&
                        pi.operands[0].type == ZYDIS_OPERAND_TYPE_REGISTER &&
                        (pi.operands[1].type == ZYDIS_OPERAND_TYPE_REGISTER ||
                         pi.operands[1].type == ZYDIS_OPERAND_TYPE_MEMORY) &&
                        IsPlausibleUserCode(cur + pi.ins.length, rangeEnd)) {

                        std::memcpy(pi.origBytes, raw, pi.ins.length);
                        g_patchedInsts.push_back(pi);
                    }
                }
            }
            cur += ins.length;
        }
    };

    // 3. Scan ONLY within valid .pdata function boundaries (skipping all GAPs)
    for (const auto& sec : execRanges) {
        for (const auto& fn : pdataFuncs) {
            if (fn.end <= sec.begin) continue;
            if (fn.begin >= sec.end) break;

            uintptr_t scanStart = (fn.begin > sec.begin) ? fn.begin : sec.begin;
            uintptr_t scanEnd   = (fn.end < sec.end) ? fn.end : sec.end;

            if (scanStart < scanEnd) {
                ScanRange(scanStart, scanEnd, sec.name);
            }
        }
    }

    std::sort(g_patchedInsts.begin(), g_patchedInsts.end(),
              [](const PatchedInst& a, const PatchedInst& b) { return a.addr < b.addr; });
    g_patchedInsts.erase(
        std::unique(g_patchedInsts.begin(), g_patchedInsts.end(),
                    [](const PatchedInst& a, const PatchedInst& b) { return a.addr == b.addr; }),
        g_patchedInsts.end());

    for (const auto& pi : g_patchedInsts) {
        DWORD oldProt = 0;
        if (VirtualProtect(reinterpret_cast<LPVOID>(pi.addr), 2, PAGE_EXECUTE_READWRITE, &oldProt)) {
            uint8_t* dst = reinterpret_cast<uint8_t*>(pi.addr);
            dst[0] = 0x0F; // UD2
            dst[1] = 0x0B;
            DWORD dummy = 0;
            VirtualProtect(reinterpret_cast<LPVOID>(pi.addr), 2, oldProt, &dummy);
            FlushInstructionCache(GetCurrentProcess(), reinterpret_cast<LPCVOID>(pi.addr), 2);
            if (pi.ins.mnemonic == ZYDIS_MNEMONIC_LZCNT) g_patchedLzcntCount++;
            else g_patchedTzcntCount++;
        }
    }

    plog << std::dec << "First #UD RVA: 0x" << std::hex << g_firstUdRva << std::dec << "\n"
         << "Patched LZCNT: " << g_patchedLzcntCount
         << " | Patched TZCNT: " << g_patchedTzcntCount << "\n\n"
         << "PATCHED_LIST (RVA | Sec | Scope | Mnemonic | Bytes):\n";
    for (const auto& pi : g_patchedInsts) {
        char line[128];
        int pos = std::snprintf(line, sizeof(line), "  0x%08llX | %-8s | PDATA | %-5s | ",
                                (unsigned long long)(pi.addr - g_gameBase),
                                pi.secName,
                                ZydisMnemonicGetString(pi.ins.mnemonic));
        for (uint8_t b = 0; b < pi.ins.length && b < 15; b++) {
            pos += std::snprintf(line + pos, sizeof(line) - pos, "%02X ", pi.origBytes[b]);
        }
        plog << line << "\n";
    }
    plog.flush();
}

static inline void CaptureGprs(PCONTEXT ctx, uint64_t out[16]) {
    out[0]  = ctx->Rax; out[1]  = ctx->Rcx; out[2]  = ctx->Rdx; out[3]  = ctx->Rbx;
    out[4]  = ctx->Rsp; out[5]  = ctx->Rbp; out[6]  = ctx->Rsi; out[7]  = ctx->Rdi;
    out[8]  = ctx->R8;  out[9]  = ctx->R9;  out[10] = ctx->R10; out[11] = ctx->R11;
    out[12] = ctx->R12; out[13] = ctx->R13; out[14] = ctx->R14; out[15] = ctx->R15;
}

static inline void CaptureVecState(PCONTEXT ctx, M128A xmmOut[16], M128A ymmHiOut[16], bool& hasAvxOut) {
    std::memcpy(xmmOut, &ctx->Xmm0, 16 * sizeof(M128A));
    std::memset(ymmHiOut, 0, 16 * sizeof(M128A));
    hasAvxOut = false;

    DWORD64 featureMask = GetEnabledXStateFeatures();
    if ((featureMask & XSTATE_MASK_AVX) != 0) {
        DWORD64 ctxMask = 0;
        bool hasMask = GetCtxXStateMask(ctx, &ctxMask);
        if (!hasMask || (ctxMask & XSTATE_MASK_AVX) != 0) {
            DWORD length = 0;
            PM128A ymmHi = (PM128A)LocateXStateFeature(ctx, XSTATE_AVX, &length);
            if (ymmHi) {
                std::memcpy(ymmHiOut, ymmHi, length < 256 ? length : 256);
                hasAvxOut = true;
            }
        }
    }
}

static inline void RecordTrace(
    TraceEntry& entry,
    PCONTEXT postCtx,
    bool handled
) {
    entry.handled = handled;

    // Always capture architectural GPRs and flags.
    // These are cheap context reads and are essential for crash diagnosis.
    entry.eflagsPost = postCtx->EFlags;
    CaptureGprs(postCtx, entry.gprPost);

    // SIMD state is optional because it is considerably larger.
    if (g_fullTrace) {
        CaptureVecState(
            postCtx,
            entry.xmmPost,
            entry.ymmHiPost,
            entry.avxPost
        );
    }

    ThreadTraceRing& ring = g_threadTrace;

    // Commit the completed entry before advancing the ring sequence.
    entry.seq = ring.nextSeq;

    ring.entries[entry.seq % TRACE_CAP] = entry;

    ++ring.nextSeq;

    if (ring.count < TRACE_CAP) {
        ++ring.count;
    }
}

static inline bool SafeProbeAddress(const void* ptr, size_t size) {
    uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
    if (addr < 0x10000) return false;
    MEMORY_BASIC_INFORMATION mbi{};
    if (!VirtualQuery(ptr, &mbi, sizeof(mbi))) return false;
    if (mbi.State != MEM_COMMIT) return false;
    DWORD p = mbi.Protect & 0xFF;
    if (p == PAGE_NOACCESS || p == PAGE_EXECUTE) return false;
    return (addr + size) <= (reinterpret_cast<uintptr_t>(mbi.BaseAddress) + mbi.RegionSize);
}

static bool EmulateMaskedMove(PCONTEXT ctx, const ZydisDecodedInstruction& ins, const ZydisDecodedOperand* operands) {
    bool is256 = (ins.operand_width == 256 || operands[0].size == 256 || operands[1].size == 256 || operands[2].size == 256);

    if (ins.mnemonic == ZYDIS_MNEMONIC_VMASKMOVPS || ins.mnemonic == ZYDIS_MNEMONIC_VPMASKMOVD) {
        int count = is256 ? 8 : 4;
        if (operands[0].type == ZYDIS_OPERAND_TYPE_REGISTER && operands[1].type == ZYDIS_OPERAND_TYPE_REGISTER && operands[2].type == ZYDIS_OPERAND_TYPE_MEMORY) {
            int dstIdx = GetVecRegIdx(operands[0].reg.value);
            int maskIdx = GetVecRegIdx(operands[1].reg.value);
            if (dstIdx < 0 || maskIdx < 0) return false;

            YMMReg mask = ReadYMM(ctx, maskIdx);
            YMMReg dst{};
            uint8_t* base = ResolveAddress(ctx, &operands[2].mem, ins.length);

            for (int i = 0; i < count; i++) {
                if (mask.u32[i] & 0x80000000U) {
                    uint8_t* p = base + i * 4;
                    if (SafeProbeAddress(p, 4)) {
                        std::memcpy(&dst.u32[i], p, 4);
                    } else {
                        dst.u32[i] = 0;
                    }
                }
            }
            WriteYMM(ctx, dstIdx, dst, is256);
            return true;
        } else if (operands[0].type == ZYDIS_OPERAND_TYPE_MEMORY && operands[1].type == ZYDIS_OPERAND_TYPE_REGISTER && operands[2].type == ZYDIS_OPERAND_TYPE_REGISTER) {
            int maskIdx = GetVecRegIdx(operands[1].reg.value);
            int dataIdx = GetVecRegIdx(operands[2].reg.value);
            if (dataIdx < 0 || maskIdx < 0) return false;

            YMMReg mask = ReadYMM(ctx, maskIdx);
            YMMReg data = ReadYMM(ctx, dataIdx);
            uint8_t* base = ResolveAddress(ctx, &operands[0].mem, ins.length);

            for (int i = 0; i < count; i++) {
                if (mask.u32[i] & 0x80000000U) {
                    uint8_t* p = base + i * 4;
                    if (SafeProbeAddress(p, 4)) {
                        std::memcpy(p, &data.u32[i], 4);
                    }
                }
            }
            return true;
        }
    } else if (ins.mnemonic == ZYDIS_MNEMONIC_VMASKMOVPD || ins.mnemonic == ZYDIS_MNEMONIC_VPMASKMOVQ) {
        int count = is256 ? 4 : 2;
        if (operands[0].type == ZYDIS_OPERAND_TYPE_REGISTER && operands[1].type == ZYDIS_OPERAND_TYPE_REGISTER && operands[2].type == ZYDIS_OPERAND_TYPE_MEMORY) {
            int dstIdx = GetVecRegIdx(operands[0].reg.value);
            int maskIdx = GetVecRegIdx(operands[1].reg.value);
            if (dstIdx < 0 || maskIdx < 0) return false;

            YMMReg mask = ReadYMM(ctx, maskIdx);
            YMMReg dst{};
            uint8_t* base = ResolveAddress(ctx, &operands[2].mem, ins.length);

            for (int i = 0; i < count; i++) {
                if (mask.u64[i] & 0x8000000000000000ULL) {
                    uint8_t* p = base + i * 8;
                    if (SafeProbeAddress(p, 8)) {
                        std::memcpy(&dst.u64[i], p, 8);
                    } else {
                        dst.u64[i] = 0;
                    }
                }
            }
            WriteYMM(ctx, dstIdx, dst, is256);
            return true;
        } else if (operands[0].type == ZYDIS_OPERAND_TYPE_MEMORY && operands[1].type == ZYDIS_OPERAND_TYPE_REGISTER && operands[2].type == ZYDIS_OPERAND_TYPE_REGISTER) {
            int maskIdx = GetVecRegIdx(operands[1].reg.value);
            int dataIdx = GetVecRegIdx(operands[2].reg.value);
            if (dataIdx < 0 || maskIdx < 0) return false;

            YMMReg mask = ReadYMM(ctx, maskIdx);
            YMMReg data = ReadYMM(ctx, dataIdx);
            uint8_t* base = ResolveAddress(ctx, &operands[0].mem, ins.length);

            for (int i = 0; i < count; i++) {
                if (mask.u64[i] & 0x8000000000000000ULL) {
                    uint8_t* p = base + i * 8;
                    if (SafeProbeAddress(p, 8)) {
                        std::memcpy(p, &data.u64[i], 8);
                    }
                }
            }
            return true;
        }
    }
    return false;
}

// -------------------------------------------------------------
// Crash memory and stack diagnostics
// -------------------------------------------------------------

static void DumpStackWindow(
    std::ofstream& f,
    PCONTEXT ctx,
    int beforeBytes = 0x100,
    int afterBytes = 0x100
) {
    if (!ctx || !ctx->Rsp) return;

    f << "\n=== STACK WINDOW AROUND RSP ===\n";
    f << "RSP = 0x" << std::hex << ctx->Rsp << "\n";

    for (int offset = -beforeBytes; offset <= afterBytes; offset += 8) {
        uintptr_t address = 0;

        if (offset < 0) {
            const uintptr_t distance = static_cast<uintptr_t>(-offset);

            if (ctx->Rsp < distance) continue;

            address = ctx->Rsp - distance;
        } else {
            const uintptr_t distance = static_cast<uintptr_t>(offset);

            if (ctx->Rsp > UINTPTR_MAX - distance) continue;

            address = ctx->Rsp + distance;
        }

        uint64_t value = 0;
        SIZE_T bytesRead = 0;

        const BOOL success = ReadProcessMemory(
            GetCurrentProcess(),
            reinterpret_cast<LPCVOID>(address),
            &value,
            sizeof(value),
            &bytesRead
        );

        f << "[RSP "
          << (offset < 0 ? "-" : "+")
          << "0x" << std::hex
          << (offset < 0 ? -offset : offset)
          << "] @ 0x" << address << " = ";

        if (success && bytesRead == sizeof(value)) {
            f << "0x" << std::setw(16) << std::setfill('0') << value;
        } else {
            f << "<UNREADABLE>";
        }

        f << "\n";
    }

    f << std::setfill(' ') << "\n";
}


// Print all decoded memory operands and independently reconstruct their addresses.
static void DumpFaultMemoryOperands(
    std::ofstream& f,
    PCONTEXT ctx,
    const ZydisDecodedInstruction& ins,
    const ZydisDecodedOperand* operands,
    uintptr_t faultAddress
) {
    if (!ctx || !operands) return;

    f << "\n=== DECODED MEMORY OPERANDS ===\n";

    bool found = false;

    for (uint8_t i = 0; i < ins.operand_count_visible; ++i) {
        const ZydisDecodedOperand& op = operands[i];

        if (op.type != ZYDIS_OPERAND_TYPE_MEMORY) continue;

        found = true;

        const auto& mem = op.mem;

        const char* baseName = ZydisRegisterGetString(mem.base);
        const char* indexName = ZydisRegisterGetString(mem.index);
        const char* segmentName = ZydisRegisterGetString(mem.segment);

        uint64_t baseValue = 0;
        uint64_t indexValue = 0;

        if (mem.base == ZYDIS_REGISTER_RIP) {
            baseValue = ctx->Rip + ins.length;
        } else if (mem.base != ZYDIS_REGISTER_NONE) {
            baseValue = GetGpr64Value(ctx, mem.base);
        }

        if (mem.index != ZYDIS_REGISTER_NONE) {
            indexValue = GetGpr64Value(ctx, mem.index);
        }

        const uint64_t scale = mem.scale ? mem.scale : 1;

        // x86-64 effective-address arithmetic is modulo 2^64.
        const uint64_t calculatedEA =
            baseValue +
            indexValue * scale +
            static_cast<uint64_t>(mem.disp.value);

        // Compare against the existing project's own address resolver.
        const uint64_t resolvedEA = reinterpret_cast<uintptr_t>(
            ResolveAddress(ctx, &mem, ins.length)
        );

        f << "OPERAND[" << std::dec << static_cast<unsigned>(i) << "]\n";

        f << "  SIZE       : " << op.size << " bits\n";
        f << "  BASE       : " << (baseName ? baseName : "NONE")
          << " = 0x" << std::hex << baseValue << "\n";

        f << "  INDEX      : " << (indexName ? indexName : "NONE")
          << " = 0x" << std::hex << indexValue << "\n";

        f << "  SCALE      : " << std::dec << scale << "\n";
        f << "  DISP       : 0x" << std::hex
          << static_cast<uint64_t>(mem.disp.value) << "\n";

        f << "  SEGMENT    : "
          << (segmentName ? segmentName : "NONE") << "\n";

        f << "  CALCULATED : 0x" << std::hex << calculatedEA << "\n";
        f << "  RESOLVED   : 0x" << resolvedEA << "\n";

        if (faultAddress) {
            f << "  FAULT_ADDR : 0x" << faultAddress
              << " | MATCH=" << (faultAddress == calculatedEA ? "YES" : "NO")
              << "\n";
        }

        if (mem.segment == ZYDIS_REGISTER_FS ||
            mem.segment == ZYDIS_REGISTER_GS) {
            f << "  WARNING    : FS/GS segment base must be considered "
                 "when interpreting the linear address.\n";
        }
    }

    if (!found) {
        f << "No explicit memory operand found.\n";
    }

    f << "\n";
}


// -------------------------------------------------------------
// Function Disassembly Engine for Crash Analysis
// -------------------------------------------------------------
static void DisassembleFunctionFromEntry(std::ofstream& f, uintptr_t crashRip) {
    auto* dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(g_gameBase);
    auto* nt = reinterpret_cast<const IMAGE_NT_HEADERS64*>(g_gameBase + dos->e_lfanew);
    const auto& excDir = nt->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_EXCEPTION];

    uintptr_t fnStart = 0;
    uintptr_t fnEnd = 0;
    bool pdataFound = false;

    if (excDir.VirtualAddress != 0 && excDir.Size >= sizeof(IMAGE_RUNTIME_FUNCTION_ENTRY)) {
        const auto* entries = reinterpret_cast<const IMAGE_RUNTIME_FUNCTION_ENTRY*>(g_gameBase + excDir.VirtualAddress);
        size_t count = excDir.Size / sizeof(IMAGE_RUNTIME_FUNCTION_ENTRY);
        uint32_t crashRva = static_cast<uint32_t>(crashRip - g_gameBase);

        // Binary search for the function containing crashRip
        size_t low = 0, high = count;
        while (low < high) {
            size_t mid = low + (high - low) / 2;
            if (entries[mid].BeginAddress <= crashRva) {
                if (crashRva < entries[mid].EndAddress) {
                    fnStart = g_gameBase + entries[mid].BeginAddress;
                    fnEnd = g_gameBase + entries[mid].EndAddress;
                    pdataFound = true;
                    break;
                }
                low = mid + 1;
            } else {
                high = mid;
            }
        }
    }

    if (!fnStart) {
        // Fallback: scan backwards up to 0x300 bytes for standard prologue (push rbp / sub rsp)
        fnStart = (crashRip > 0x300) ? (crashRip - 0x300) : crashRip;
        fnEnd = crashRip + 0x40;
    }

    f << "=== DISASSEMBLY OF CRASHING FUNCTION ===\n";

    f << "FUNCTION DISCOVERY: "
      << (pdataFound
            ? ".pdata runtime-function entry"
            : "NO .pdata ENTRY; FALLBACK DECODE WINDOW ONLY")
      << "\n";

    f << "Function Begin: 0x" << std::hex << fnStart
      << " (RVA: 0x" << (fnStart - g_gameBase) << ")\n";
    f << "Crash RIP:      0x" << crashRip << " (RVA: 0x" << (crashRip - g_gameBase) << ")\n";
    f << "Function End:   0x" << fnEnd << "\n\n";

    ZydisFormatter formatter;
    ZydisFormatterInit(&formatter, ZYDIS_FORMATTER_STYLE_INTEL);

    uintptr_t cur = fnStart;
    while (cur < fnEnd && cur <= crashRip + 0x20) {
        ZydisDecodedInstruction ins;
        ZydisDecodedOperand ops[ZYDIS_MAX_OPERAND_COUNT];
        ZyanStatus status = ZydisDecoderDecodeFull(&g_decoder, reinterpret_cast<const void*>(cur), 15, &ins, ops);

        if (!ZYAN_SUCCESS(status)) {
            f << "  0x" << std::hex << cur << ": <decode failure>\n";
            cur++;
            continue;
        }

        char buffer[256];
        ZydisFormatterFormatInstruction(&formatter, &ins, ops, ins.operand_count_visible, buffer, sizeof(buffer), cur, ZYAN_NULL);

        bool isCrash = (cur == crashRip);
        f << (isCrash ? "==> 0x" : "    0x") << std::hex << cur
          << " (RVA 0x" << (cur - g_gameBase) << "): "
          << buffer << "\n";

        cur += ins.length;
    }
    f << "\n";
}

static void LogCrashToCsv(PEXCEPTION_POINTERS pEx, const ZydisDecodedInstruction* ins, bool decoded)
{
    PCONTEXT ctx = pEx->ContextRecord;
    const uintptr_t rip = (uintptr_t)ctx->Rip;
    const DWORD code = pEx->ExceptionRecord->ExceptionCode;

    // Reason tag (no commas)
    char reason[96];
    if (code == EXCEPTION_ACCESS_VIOLATION && pEx->ExceptionRecord->NumberParameters >= 2) {
        ULONG_PTR t = pEx->ExceptionRecord->ExceptionInformation[0];
        std::snprintf(reason, sizeof(reason), "crash_av_%s_addr_0x%llX",
                      t == 0 ? "read" : (t == 1 ? "write" : "exec"),
                      (unsigned long long)pEx->ExceptionRecord->ExceptionInformation[1]);
    } else {
        std::snprintf(reason, sizeof(reason), "crash_exc_0x%lX", (unsigned long)code);
    }

    // Bytes at RIP
    uint8_t bytes[15] = {0};
    uint8_t len = decoded ? ins->length : 0;
    const size_t want = len ? len : 15;
    if (SafeProbeAddress((const void*)rip, want)) {
        std::memcpy(bytes, (const void*)rip, want);
    } else {
        len = 0;
    }

    // 1) The crash site itself
    Profiler::Instance().RecordCrashSite(
        rip, decoded ? ZydisMnemonicGetString(ins->mnemonic) : "UNKNOWN",
        len, bytes, "crash_av", reason, true);

    // 2) The last emulated instructions on THIS thread: the likely real culprits.
    //    Their status/handled flags stay untouched; only the Reason is tagged.
    const ThreadTraceRing& ring = g_threadTrace;
    char sreason[96];
    std::snprintf(sreason, sizeof(sreason), "crash_suspect_before_rva_%llX",
                  (unsigned long long)(rip - g_gameBase));

    uintptr_t seen[3] = {0}; int nSeen = 0;
    for (uint64_t k = 0; k < ring.count && nSeen < 3; ++k) {
        const uint64_t seq = ring.nextSeq - 1 - k;
        const TraceEntry& te = ring.entries[seq % TRACE_CAP];
        if (te.seq != seq || !te.handled) continue;
        bool dup = false;
        for (int i = 0; i < nSeen; i++) if (seen[i] == te.rva) dup = true;
        if (dup) continue;
        seen[nSeen++] = te.rva;
        Profiler::Instance().RecordCrashSite(g_gameBase + te.rva, te.mnemonic, te.len,
                                             te.bytes, nullptr, sreason, false);
    }
}

// -------------------------------------------------------------
// LLM PATCH PACK: everything needed to write a custom patch for a crash
// -------------------------------------------------------------
struct UdFrameInfo {
    uintptr_t ctxAddr = 0, recAddr = 0, rsp = 0, rva = 0;
    uintptr_t stackLo = 0, stackHi = 0;
    uint64_t  hits = 0;
};
static thread_local UdFrameInfo t_lastUd; // frame of the last #UD this thread emulated

static void PF(std::ofstream& f, const char* fmt, ...) {
    char buf[1536];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    f << buf;
}

static std::string HexStr(const uint8_t* p, size_t n) {
    std::string s;
    char b[4];
    for (size_t i = 0; i < n; i++) {
        std::snprintf(b, sizeof(b), "%02X", p[i]);
        if (i) s += ' ';
        s += b;
    }
    return s;
}

static bool RvaToFileOffset(uintptr_t modBase, uint32_t rva, uint32_t& off) {
    const auto* dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(modBase);
    if (!modBase || dos->e_magic != IMAGE_DOS_SIGNATURE) return false;
    const auto* nt = reinterpret_cast<const IMAGE_NT_HEADERS64*>(modBase + dos->e_lfanew);
    if (nt->Signature != IMAGE_NT_SIGNATURE) return false;
    const IMAGE_SECTION_HEADER* s = IMAGE_FIRST_SECTION(nt);
    for (WORD i = 0; i < nt->FileHeader.NumberOfSections; i++) {
        const uint32_t va = s[i].VirtualAddress;
        const uint32_t span = (std::max)(s[i].Misc.VirtualSize, s[i].SizeOfRawData);
        if (rva >= va && rva - va < span) {
            if (rva - va >= s[i].SizeOfRawData) return false; // virtual-only part
            off = s[i].PointerToRawData + (rva - va);
            return true;
        }
    }
    return false;
}

static bool ReadDiskBytes(uintptr_t modBase, uint32_t fileOff, uint8_t* out, size_t n) {
    char path[MAX_PATH] = {0};
    if (!GetModuleFileNameA(reinterpret_cast<HMODULE>(modBase), path, MAX_PATH)) return false;
    HANDLE h = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                           nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) return false;
    LARGE_INTEGER li;
    li.QuadPart = fileOff;
    DWORD rd = 0;
    bool ok = SetFilePointerEx(h, li, nullptr, FILE_BEGIN) &&
              ReadFile(h, out, (DWORD)n, &rd, nullptr) && rd == n;
    CloseHandle(h);
    return ok;
}

// Decode forward from `start`; true only if the stream lands exactly on `stopAt`.
static bool DecodeLandsOn(uintptr_t start, uintptr_t stopAt, std::vector<std::pair<uintptr_t, uint8_t>>& out) {
    out.clear();
    uintptr_t cur = start;
    while (cur < stopAt) {
        if (!SafeProbeAddress(reinterpret_cast<const void*>(cur), 15)) return false;
        ZydisDecodedInstruction ins;
        ZydisDecodedOperand ops[ZYDIS_MAX_OPERAND_COUNT];
        if (!ZYAN_SUCCESS(ZydisDecoderDecodeFull(&g_decoder, reinterpret_cast<const void*>(cur), 15, &ins, ops))) return false;
        out.push_back({cur, ins.length});
        cur += ins.length;
    }
    return cur == stopAt;
}

static uint8_t PrintInsn(std::ofstream& f, ZydisFormatter& fmt, uintptr_t a, bool mark) {
    const char* tag = mark ? "==> " : "    ";
    if (!SafeProbeAddress(reinterpret_cast<const void*>(a), 15)) {
        PF(f, "  %s0x%llX: <unreadable>\n", tag, (unsigned long long)a);
        return 0;
    }
    const uint8_t* p = reinterpret_cast<const uint8_t*>(a);
    ZydisDecodedInstruction ins;
    ZydisDecodedOperand ops[ZYDIS_MAX_OPERAND_COUNT];
    if (!ZYAN_SUCCESS(ZydisDecoderDecodeFull(&g_decoder, p, 15, &ins, ops))) {
        PF(f, "  %s0x%llX (RVA 0x%llX): <decode failure> %02X\n", tag, (unsigned long long)a,
           (unsigned long long)(a - g_gameBase), p[0]);
        return 1;
    }
    char text[256] = {0};
    ZydisFormatterFormatInstruction(&fmt, &ins, ops, ins.operand_count_visible, text, sizeof(text), a, ZYAN_NULL);
    PF(f, "  %s0x%llX (RVA 0x%llX): %-32s %s\n", tag, (unsigned long long)a,
       (unsigned long long)(a - g_gameBase), HexStr(p, ins.length).c_str(), text);
    return ins.length;
}

static void DumpDisasmForward(std::ofstream& f, uintptr_t addr, int count) {
    ZydisFormatter fmt;
    ZydisFormatterInit(&fmt, ZYDIS_FORMATTER_STYLE_INTEL);
    uintptr_t cur = addr;
    for (int i = 0; i < count; i++) {
        uint8_t l = PrintInsn(f, fmt, cur, false);
        if (!l) break;
        cur += l;
    }
}

// Heuristic backward disassembly (x86 cannot be decoded backwards): pick the start
// offset whose forward decode lands exactly on `addr` and yields the longest stream.
static void DumpDisasmAround(std::ofstream& f, uintptr_t addr, int nBefore, int nAfter) {
    ZydisFormatter fmt;
    ZydisFormatterInit(&fmt, ZYDIS_FORMATTER_STYLE_INTEL);
    std::vector<std::pair<uintptr_t, uint8_t>> best, tmp;
    for (int back = 96; back >= 1; --back) {
        if (DecodeLandsOn(addr - back, addr, tmp) && tmp.size() > best.size()) best = tmp;
    }
    PF(f, "(instructions BEFORE the marked one are a heuristic resync; trust the marked one and those after it)\n");
    size_t startIdx = best.size() > (size_t)nBefore ? best.size() - nBefore : 0;
    for (size_t i = startIdx; i < best.size(); i++) PrintInsn(f, fmt, best[i].first, false);
    uintptr_t cur = addr;
    for (int i = 0; i <= nAfter; i++) {
        uint8_t l = PrintInsn(f, fmt, cur, i == 0);
        if (!l) break;
        cur += l;
    }
}

static void DumpPatchSite(std::ofstream& f, const char* role, uintptr_t va, const char* mnem,
                          const uint8_t* refBytes, uint8_t refLen) {
    char modName[MAX_PATH] = {0};
    uintptr_t modBase = 0, modOff = 0;
    bool ext = false;
    GetModuleAndOffset(va, modName, sizeof(modName), modBase, modOff, ext);

    PF(f, "\n##### %s\n", role);
    PF(f, "VA=0x%llX MODULE=%s MODULE_BASE=0x%llX MODULE_RVA=0x%llX MNEMONIC=%s LEN=%u\n",
       (unsigned long long)va, modName, (unsigned long long)modBase, (unsigned long long)modOff,
       mnem ? mnem : "?", (unsigned)refLen);

    if (!modBase) {
        PF(f, "NOT INSIDE ANY MODULE: dynamically allocated code (VM/unpacker). A static file patch cannot reach it.\n");
    } else {
        char sec[9] = {0};
        uint32_t secRva = 0;
        if (GetImageSectionName(modBase, va, sec, sizeof(sec), &secRva)) PF(f, "SECTION=%s\n", sec);
    }

    uint32_t foff = 0;
    const bool hasOff = modBase && RvaToFileOffset(modBase, (uint32_t)modOff, foff);
    if (hasOff) PF(f, "FILE_OFFSET=0x%X (in the module file on disk)\n", foff);
    else        PF(f, "FILE_OFFSET=n/a\n");

    uint8_t mem[16] = {0};
    const bool memOk = SafeProbeAddress(reinterpret_cast<const void*>(va), 16);
    if (memOk) std::memcpy(mem, reinterpret_cast<const void*>(va), 16);
    uint8_t disk[16] = {0};
    const bool diskOk = hasOff && ReadDiskBytes(modBase, foff, disk, 16);

    if (refLen) PF(f, "ORIGINAL BYTES (seen at #UD time): %s\n", HexStr(refBytes, refLen).c_str());
    PF(f, "BYTES IN MEMORY NOW             : %s\n", memOk ? HexStr(mem, 16).c_str() : "<unreadable>");
    PF(f, "BYTES ON DISK (module file)     : %s\n", diskOk ? HexStr(disk, 16).c_str() : "<unavailable>");
    if (memOk && diskOk) PF(f, "DISK == MEMORY (first 8 bytes)  : %s\n", std::memcmp(mem, disk, 8) == 0 ? "YES" : "NO (runtime-modified code)");

    if (refLen && memOk) {
        if (std::memcmp(mem, refBytes, refLen) == 0) {
            PF(f, "STATE: UNPATCHED_IN_MEMORY. The original instruction bytes are still here, so this run did not use a "
                  "static patch for this site (the patcher skipped it / the old exe was loaded / the VM rewrites the bytes).\n");
        } else if (mem[0] == 0xE9) {
            const int32_t rel = *reinterpret_cast<const int32_t*>(mem + 1);
            const uintptr_t target = va + 5 + rel;
            PF(f, "STATE: PATCHED (detour jmp rel32) -> 0x%llX (RVA 0x%llX). This site no longer raises #UD; "
                  "if it is still implicated the STUB is wrong. Existing stub:\n",
               (unsigned long long)target, (unsigned long long)(target - g_gameBase));
            DumpDisasmForward(f, target, 28);
        } else if (mem[0] == 0xEB) {
            const uintptr_t cave = va + 2 + (int8_t)mem[1];
            PF(f, "STATE: PATCHED (short jmp -> cave at 0x%llX). Cave + stub:\n", (unsigned long long)cave);
            DumpDisasmForward(f, cave, 4);
            if (SafeProbeAddress(reinterpret_cast<const void*>(cave), 5) && *reinterpret_cast<const uint8_t*>(cave) == 0xE9) {
                const uintptr_t t = cave + 5 + *reinterpret_cast<const int32_t*>(cave + 1);
                PF(f, "  stub at 0x%llX:\n", (unsigned long long)t);
                DumpDisasmForward(f, t, 28);
            }
        } else {
            PF(f, "STATE: DIFFERENT_FROM_ORIGINAL (other patch or runtime mutation)\n");
        }
    }

    const uint8_t* pat = refLen ? refBytes : mem;
    const size_t patLen = refLen ? refLen : 8;
    PF(f, "GHIDRA BYTE PATTERN (Search > Memory, hex): %s\n", HexStr(pat, patLen).c_str());
    PF(f, "DISASSEMBLY AROUND SITE:\n");
    DumpDisasmAround(f, va, 16, 10);
}

static void WriteLlmPatchPack(PEXCEPTION_POINTERS pEx, const char* kind,
                              const ZydisDecodedInstruction* ins, const char* insText) {
    std::ofstream f("avx2_crash_patchpack.txt", std::ios::trunc);
    if (!f.is_open()) return;

    PCONTEXT ctx = pEx->ContextRecord;
    PEXCEPTION_RECORD rec = pEx->ExceptionRecord;
    const uintptr_t rip = (uintptr_t)ctx->Rip;
    const bool isUd = rec->ExceptionCode == EXCEPTION_ILLEGAL_INSTRUCTION;

    char exePath[MAX_PATH] = {0};
    GetModuleFileNameA(nullptr, exePath, MAX_PATH);

    PF(f, "################################################################################\n");
    PF(f, "# LLM PATCH PACK: %s\n", kind);
    PF(f, "################################################################################\n");
    PF(f, "EXE=%s\nIMAGE_BASE=0x%llX  IMAGE_SIZE=0x%X  TID=0x%lX\n", exePath,
       (unsigned long long)g_gameBase, g_gameImageSize, GetCurrentThreadId());
    PF(f, "TARGET CPU: AVX1 only (no AVX2, FMA3, BMI1, BMI2). Execution is normally rescued by a VEH emulator (#UD) or by\n"
          "static detours generated by hotpatcher.py (stubs live in section .avx2fx).\n\n");

    // ---- FAULT ----
    PF(f, "== FAULT ==\n");
    PF(f, "ExceptionCode=0x%08lX  RIP=0x%llX  RVA=0x%llX\n", rec->ExceptionCode, (unsigned long long)rip,
       (unsigned long long)(rip - g_gameBase));
    PF(f, "INSTRUCTION AT RIP: %s\n", (insText && insText[0]) ? insText : "<decode failed>");
    if (rec->ExceptionCode == EXCEPTION_ACCESS_VIOLATION && rec->NumberParameters >= 2) {
        PF(f, "ACCESS VIOLATION: %s at 0x%llX\n",
           rec->ExceptionInformation[0] == 0 ? "READ" : (rec->ExceptionInformation[0] == 1 ? "WRITE" : "EXECUTE"),
           (unsigned long long)rec->ExceptionInformation[1]);
    }
    PF(f, "EFLAGS=0x%08lX MXCSR=0x%08lX\n", ctx->EFlags, ctx->MxCsr);
    DWORD64 xmask = 0;
    if (GetCtxXStateMask(ctx, &xmask)) PF(f, "XSTATE_MASK=0x%llX (bit2 clear = YMM upper halves in init state)\n", (unsigned long long)xmask);

    uint64_t g[16];
    CaptureGprs(ctx, g);
    static const char* kN[16] = {"RAX","RCX","RDX","RBX","RSP","RBP","RSI","RDI",
                                 "R8","R9","R10","R11","R12","R13","R14","R15"};

    // ---- STACK / EXCEPTION-FRAME ANALYSIS ----
    PF(f, "\n== STACK / EXCEPTION-FRAME ANALYSIS ==\n");
    auto* tib = reinterpret_cast<NT_TIB*>(NtCurrentTeb());
    const uintptr_t sLo = (uintptr_t)tib->StackLimit, sHi = (uintptr_t)tib->StackBase;
    const uintptr_t rspNow = (uintptr_t)ctx->Rsp;
    PF(f, "thread stack [0x%llX, 0x%llX)  RSP now=0x%llX -> %s\n", (unsigned long long)sLo, (unsigned long long)sHi,
       (unsigned long long)rspNow, (rspNow >= sLo && rspNow < sHi) ? "on the thread stack" : "NOT on the thread stack (pivoted / VM stack)");

    const bool haveUd = t_lastUd.hits != 0;
    bool nearFrame = false, pivotedAtUd = false;
    uintptr_t frameLo = 0, frameHi = 0;
    if (haveUd) {
        frameLo = (std::min)(t_lastUd.ctxAddr, t_lastUd.recAddr);
        frameHi = (std::max)(t_lastUd.ctxAddr + sizeof(CONTEXT) + 0x400, t_lastUd.recAddr + sizeof(EXCEPTION_RECORD));
        pivotedAtUd = !(t_lastUd.rsp >= t_lastUd.stackLo && t_lastUd.rsp < t_lastUd.stackHi);
        PF(f, "last #UD emulated on this thread: RVA=0x%llX (total #UD on this thread: %llu)\n",
           (unsigned long long)t_lastUd.rva, (unsigned long long)t_lastUd.hits);
        PF(f, "  RSP at that #UD = 0x%llX -> %s\n", (unsigned long long)t_lastUd.rsp,
           pivotedAtUd ? "NOT on the thread stack (VM/pivoted stack)" : "on the thread stack");
        PF(f, "  CONTEXT=0x%llX EXCEPTION_RECORD=0x%llX => Windows wrote an exception frame over approx [0x%llX, 0x%llX)\n",
           (unsigned long long)t_lastUd.ctxAddr, (unsigned long long)t_lastUd.recAddr,
           (unsigned long long)frameLo, (unsigned long long)frameHi);
        const uintptr_t lo = frameLo > 0x1000 ? frameLo - 0x1000 : 0;
        for (int i = 0; i < 16; i++) {
            if (g[i] >= lo && g[i] < frameHi) {
                PF(f, "  %s=0x%llX is IN/NEAR that frame (live VM data may have been overwritten)\n", kN[i], (unsigned long long)g[i]);
                nearFrame = true;
            }
        }
    } else {
        PF(f, "no #UD was emulated on this thread before the fault.\n");
    }

    PF(f, "\nVERDICT (automatic, heuristic):\n");
    if (!isUd && (pivotedAtUd || nearFrame)) {
        PF(f, "  LIKELY CAUSE: the Windows exception frame of the last emulated #UD was written onto a VM/pivoted stack and\n"
              "  overwrote live VM data. The faulting instruction is innocent. FIX: stop raising an exception at the instruction(s)\n"
              "  listed under SUSPECTS by replacing them with a static detour/inline stub (AVX1 only, no stack frame).\n");
    } else if (!isUd) {
        PF(f, "  No evidence of frame clobbering. Compare pre/post registers in the TRACE below to look for an emulation bug\n"
              "  (wrong flags, wrong register width, missing zero-extension) in the last emulated instruction(s).\n");
    } else {
        PF(f, "  UNHANDLED #UD: the instruction at RIP is not emulated and not statically patched. Either add an emulator case or\n"
              "  write a stub for it (see FAULT SITE below).\n");
    }
    f.flush();

    // ---- FAULT SITE ----
    {
        uint8_t fb[15] = {0};
        uint8_t fl = ins ? ins->length : 0;
        if (SafeProbeAddress(reinterpret_cast<const void*>(rip), 15)) std::memcpy(fb, reinterpret_cast<const void*>(rip), 15);
        DumpPatchSite(f, isUd ? "FAULT SITE (unhandled #UD: THIS instruction needs a stub)"
                              : "FAULT SITE (native instruction: do NOT patch it, look at SUSPECTS)",
                      rip, ins ? ZydisMnemonicGetString(ins->mnemonic) : "?", isUd ? fb : nullptr, isUd ? fl : 0);
    }
    f.flush();

    // ---- SUSPECTS (last emulated instructions on this thread) ----
    PF(f, "\n== SUSPECTS: last emulated instructions on the faulting thread (newest first) ==\n");
    const ThreadTraceRing& ring = g_threadTrace;
    {
        uintptr_t seen[6] = {0};
        int nSeen = 0;
        for (uint64_t k = 0; k < ring.count && nSeen < 6; ++k) {
            const uint64_t seq = ring.nextSeq - 1 - k;
            const TraceEntry& te = ring.entries[seq % TRACE_CAP];
            if (te.seq != seq || !te.handled) continue;
            bool dup = false;
            for (int i = 0; i < nSeen; i++) if (seen[i] == te.rva) dup = true;
            if (dup) continue;
            seen[nSeen++] = te.rva;
            char role[160];
            std::snprintf(role, sizeof(role), "SUSPECT #%d (trace seq %llu, %llu emulations before the fault)", nSeen,
                          (unsigned long long)seq, (unsigned long long)k);
            DumpPatchSite(f, role, g_gameBase + te.rva, te.mnemonic, te.bytes, te.len);
            f.flush();
        }
        if (!nSeen) PF(f, "(none: no emulated instruction recorded on this thread)\n");
    }

    // ---- TRACE ----
    PF(f, "\n== TRACE (newest first, up to 14) ==\n");
    for (uint64_t k = 0; k < ring.count && k < 14; ++k) {
        const uint64_t seq = ring.nextSeq - 1 - k;
        const TraceEntry& te = ring.entries[seq % TRACE_CAP];
        if (te.seq != seq) continue;
        PF(f, "#%llu RVA=0x%llX %s [%s] (%s) RSP 0x%llX->0x%llX EFLAGS 0x%lX->0x%lX", (unsigned long long)te.seq,
           (unsigned long long)te.rva, te.mnemonic ? te.mnemonic : "?", te.handled ? "OK" : "UNHANDLED",
           HexStr(te.bytes, te.len).c_str(), (unsigned long long)te.gprPre[4], (unsigned long long)te.gprPost[4],
           te.eflagsPre, te.eflagsPost);
        for (int r = 0; r < 16; r++) {
            if (r != 4 && te.gprPre[r] != te.gprPost[r])
                PF(f, " %s:0x%llX->0x%llX", kN[r], (unsigned long long)te.gprPre[r], (unsigned long long)te.gprPost[r]);
        }
        PF(f, "\n");
    }

    // ---- REGISTERS ----
    PF(f, "\n== REGISTERS AT FAULT ==\n");
    for (int i = 0; i < 16; i += 4)
        PF(f, "%s=0x%llX %s=0x%llX %s=0x%llX %s=0x%llX\n", kN[i], (unsigned long long)g[i], kN[i + 1], (unsigned long long)g[i + 1],
           kN[i + 2], (unsigned long long)g[i + 2], kN[i + 3], (unsigned long long)g[i + 3]);

    // ---- CALLER CANDIDATES ----
    PF(f, "\n== CALLER CANDIDATES (return-address-looking qwords above RSP) ==\n");
    {
        int printed = 0;
        for (int i = 0; i < 192 && printed < 16; i++) {
            const uintptr_t slot = rspNow + (uintptr_t)i * 8;
            if (!SafeProbeAddress(reinterpret_cast<const void*>(slot), 8)) break;
            const uintptr_t v = *reinterpret_cast<const uintptr_t*>(slot);
            if (v < g_gameBase + 6 || v >= g_gameBase + g_gameImageSize) continue;
            MEMORY_BASIC_INFORMATION mbi{};
            if (!VirtualQuery(reinterpret_cast<LPCVOID>(v), &mbi, sizeof(mbi)) ||
                !(mbi.Protect & (PAGE_EXECUTE | PAGE_EXECUTE_READ | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY))) continue;
            const bool afterCall = SafeProbeAddress(reinterpret_cast<const void*>(v - 5), 5) &&
                                   *reinterpret_cast<const uint8_t*>(v - 5) == 0xE8;
            PF(f, "  [RSP+0x%X] = 0x%llX (RVA 0x%llX)%s\n", i * 8, (unsigned long long)v,
               (unsigned long long)(v - g_gameBase), afterCall ? "  <- preceded by E8 call" : "");
            printed++;
        }
        if (!printed) PF(f, "  (none found)\n");
    }

    // ---- INSTRUCTIONS FOR THE LLM ----
    PF(f, "\n################################################################################\n");
    PF(f, "# HOW TO USE THIS FILE\n");
    PF(f, "################################################################################\n");
    PF(f, "GHIDRA (do this first, then give the findings to the LLM together with this file):\n"
          "  1. Open the module and set the image base to 0x%llX (Window > Memory Map > Set Image Base) so VAs here match.\n"
          "  2. Go To (G) every VA above. This code is mutated/VM-protected code in a section outside .pdata, so Ghidra creates no\n"
          "     function there: place the cursor on an instruction boundary shown in the disassembly, press D, and F to make a function.\n"
          "  3. For each SUSPECT read what runs right AFTER it: stack pivots (xchg rsp,reg), flag consumers (jcc, cmov, adc, sbb,\n"
          "     rcr/rcl, setcc), and any [reg+disp] loads that reuse memory near RSP. Note which registers/flags/YMM are live.\n"
          "  4. Search > Memory for the GHIDRA BYTE PATTERN of each suspect: identical sites elsewhere can share the same stub.\n"
          "  5. Check the CALLER CANDIDATES to see which function/VM handler owns the stack frame.\n\n");
    PF(f, "TASK FOR THE LLM:\n"
          "  The crash is caused by an exception raised (or emulated) at the SUSPECT sites. Produce a replacement stub for each\n"
          "  suspect whose STATE is UNPATCHED_IN_MEMORY or whose existing stub is wrong, so that NO exception is raised.\n"
          "  Return one JSON object per site:\n"
          "    {\"module\":\"<MODULE>\",\"va\":\"0x...\",\"rva\":\"0x...\",\"mnemonic\":\"...\",\"note\":\"why\",\"stub_asm\":[\"...\",\"...\"]}\n"
          "RULES for stub_asm (Intel syntax, Keystone, one instruction per line):\n"
          "  - AVX1/SSE only. Never use AVX2, FMA3, BMI1/2, LZCNT, MOVBE, F16C.\n"
          "  - Do NOT add a trailing jmp: hotpatcher appends the jmp back to the next instruction.\n"
          "  - Net RSP change must be 0. Never write at or above RSP (VM data lives there). Spilling below RSP is allowed only\n"
          "    when no exception frame is needed; prefer zero stack use.\n"
          "  - EFLAGS must be unchanged unless the original instruction defines them (FMA/VMOV/shuffles leave them untouched).\n"
          "    Avoid pushfq/popfq; use instructions that do not modify flags (vmulps/vaddps/vsubps do not).\n"
          "  - Preserve every GPR and every xmm/ymm the original did not write. VEX.128 results zero bits 255:128 like the original.\n"
          "  - FMA3 approximation: mul then add/sub is accepted (up to 1 ulp rounding difference).\n"
          "  - RIP-relative operands: write them as rip@0xTARGETVA inside the memory operand (hotpatcher computes the displacement).\n"
          "  - If the correct fix is NOT a stub (e.g. the VM re-creates the bytes at runtime, or the site is not in a module),\n"
          "    say so and propose where else to hook.\n");
    f.flush();
}

LONG NTAPI Avx2VehHandler(PEXCEPTION_POINTERS pEx) {
    DWORD code = pEx->ExceptionRecord->ExceptionCode;
    t_ymmCtx = nullptr; // per-exception YMM pointer cache
    if (code != EXCEPTION_ILLEGAL_INSTRUCTION) {
        RecordExHist(code, pEx->ContextRecord, pEx->ExceptionRecord);
    }
    if (code == EXCEPTION_ACCESS_VIOLATION) {
        uint8_t* ripBytes = reinterpret_cast<uint8_t*>(pEx->ContextRecord->Rip);
        ZydisDecodedInstruction avIns;
        ZydisDecodedOperand avOps[ZYDIS_MAX_OPERAND_COUNT];
        if (ZYAN_SUCCESS(ZydisDecoderDecodeFull(&g_decoder, ripBytes, 15, &avIns, avOps))) {
            if (avIns.mnemonic == ZYDIS_MNEMONIC_VMASKMOVPS ||
                avIns.mnemonic == ZYDIS_MNEMONIC_VMASKMOVPD ||
                avIns.mnemonic == ZYDIS_MNEMONIC_VPMASKMOVD ||
                avIns.mnemonic == ZYDIS_MNEMONIC_VPMASKMOVQ) {
                if (EmulateMaskedMove(pEx->ContextRecord, avIns, avOps)) {
                    pEx->ContextRecord->Rip += avIns.length;
                    return EXCEPTION_CONTINUE_EXECUTION;
                }
            }
        }
    }
    if (code == EXCEPTION_ACCESS_VIOLATION || code == EXCEPTION_PRIV_INSTRUCTION || 
        code == EXCEPTION_INT_DIVIDE_BY_ZERO) {
        static std::atomic_flag loggedCrash = ATOMIC_FLAG_INIT;

        if (!loggedCrash.test_and_set(std::memory_order_acq_rel)) {

            PCONTEXT ctx = pEx->ContextRecord;
            uintptr_t rip = (uintptr_t)ctx->Rip;

            ZydisDecodedInstruction crashIns{};
            ZydisDecodedOperand crashOps[ZYDIS_MAX_OPERAND_COUNT]{};
            char insText[256] = {0};
            const bool crashDecoded = ZYAN_SUCCESS(ZydisDecoderDecodeFull(
                &g_decoder, (LPCVOID)rip, 15, &crashIns, crashOps));
            if (crashDecoded) {
                ZydisFormatter formatter;
                ZydisFormatterInit(&formatter, ZYDIS_FORMATTER_STYLE_INTEL);
                ZydisFormatterFormatInstruction(&formatter, &crashIns, crashOps,
                    crashIns.operand_count_visible, insText, sizeof(insText), rip, ZYAN_NULL);
            }

            // Persist the crash site + suspects FIRST (also dumps the CSV).
            LogCrashToCsv(pEx, &crashIns, crashDecoded);
            WriteLlmPatchPack(pEx, "FATAL EXCEPTION AT A NON-EMULATED INSTRUCTION",
                              crashDecoded ? &crashIns : nullptr, insText);

            std::ofstream f("avx2_crash.txt");
            WriteCrashSummary(f, pEx, &crashIns, insText);

            f << "=== FATAL ACCESS VIOLATION CRASH REPORT ===\n";
            f << "ExceptionCode: 0x" << std::hex << code
              << " | TID: 0x" << GetCurrentThreadId() << "\n";
            DisassembleFunctionFromEntry(f, rip);
            f << "Faulting RIP: 0x" << rip << " (Game RVA: 0x" << (rip - g_gameBase) << ")\n";
            if (insText[0]) {
                f << "Instruction: " << insText << "\n";
            }

            uintptr_t actualFaultAddress = 0;

            if (code == EXCEPTION_ACCESS_VIOLATION &&
                pEx->ExceptionRecord->NumberParameters >= 2) {
                actualFaultAddress = static_cast<uintptr_t>(
                    pEx->ExceptionRecord->ExceptionInformation[1]
                );
            }

            DumpFaultMemoryOperands(
                f,
                ctx,
                crashIns,
                crashOps,
                actualFaultAddress
            );

            if (code == EXCEPTION_ACCESS_VIOLATION && pEx->ExceptionRecord->NumberParameters >= 2) {
                ULONG_PTR avType = pEx->ExceptionRecord->ExceptionInformation[0];
                ULONG_PTR avAddr = pEx->ExceptionRecord->ExceptionInformation[1];
                f << "AV_TYPE: " << (avType == 0 ? "READ" : (avType == 1 ? "WRITE" : "EXEC"))
                  << " | AV_ADDR: 0x" << avAddr << "\n";
            }
            f << "EFLAGS: 0x" << ctx->EFlags << "\n";

            DWORD64 xmask = 0;
            if (GetCtxXStateMask(ctx, &xmask)) {
                f << "XStateMask: 0x" << xmask << "\n";
            }
            f << "First #UD RVA: 0x" << std::hex << g_firstUdRva << "\n";
            f << std::dec << "Patched LZCNT: " << g_patchedLzcntCount
              << " | Patched TZCNT: " << g_patchedTzcntCount << std::hex << "\n";
            f << "\n";

            f << "REGISTERS:\n";
            f << "RAX: 0x" << ctx->Rax << "  RBX: 0x" << ctx->Rbx << "\n";
            f << "RCX: 0x" << ctx->Rcx << "  RDX: 0x" << ctx->Rdx << "\n";
            f << "RSI: 0x" << ctx->Rsi << "  RDI: 0x" << ctx->Rdi << "\n";
            f << "R8:  0x" << ctx->R8  << "  R9:  0x" << ctx->R9  << "\n";
            f << "R10: 0x" << ctx->R10 << "  R11: 0x" << ctx->R11 << "\n";
            f << "R12: 0x" << ctx->R12 << "  R13: 0x" << ctx->R13 << "\n";
            f << "R14: 0x" << ctx->R14 << "  R15: 0x" << ctx->R15 << "\n";
            f << "RBP: 0x" << ctx->Rbp << "  RSP: 0x" << ctx->Rsp << "\n\n";

            M128A xmmDump[16]{};
            M128A ymmHiDump[16]{};
            bool hasAvxDump = false;
            CaptureVecState(ctx, xmmDump, ymmHiDump, hasAvxDump);
            f << "VECTOR REGISTERS:\n";
            for (int i = 0; i < 16; i++) {
                uint64_t xlo = (uint64_t)xmmDump[i].Low;
                uint64_t xhi = (uint64_t)xmmDump[i].High;
                uint64_t ylo = (uint64_t)ymmHiDump[i].Low;
                uint64_t yhi = (uint64_t)ymmHiDump[i].High;
                char buf[128];
                if (hasAvxDump) {
                    std::snprintf(buf, sizeof(buf), "YMM%-2d: %016llX %016llX | %016llX %016llX\n",
                                  i, (unsigned long long)yhi, (unsigned long long)ylo,
                                  (unsigned long long)xhi, (unsigned long long)xlo);
                } else {
                    std::snprintf(buf, sizeof(buf), "XMM%-2d: %016llX %016llX\n",
                                  i, (unsigned long long)xhi, (unsigned long long)xlo);
                }
                f << buf;
            }
            f << "\n";

            auto IsReadable = [](uintptr_t addr, size_t len) -> bool {
                if (addr < 0x10000) return false;
                MEMORY_BASIC_INFORMATION mbi{};
                if (!VirtualQuery((LPCVOID)addr, &mbi, sizeof(mbi))) return false;
                if (mbi.State != MEM_COMMIT) return false;
                DWORD p = mbi.Protect & 0xFF;
                if (p == PAGE_NOACCESS || p == PAGE_EXECUTE) return false;
                return (addr + len) <= ((uintptr_t)mbi.BaseAddress + mbi.RegionSize);
            };

            auto IsExecutable = [](uintptr_t addr) -> bool {
                MEMORY_BASIC_INFORMATION mbi{};
                if (!VirtualQuery((LPCVOID)addr, &mbi, sizeof(mbi))) return false;
                return (mbi.State == MEM_COMMIT) &&
                       (mbi.Protect & (PAGE_EXECUTE | PAGE_EXECUTE_READ | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY));
            };

            auto DumpMemRegion = [&](const char* label, uintptr_t base, size_t size) {
                if (!IsReadable(base, size)) return;
                f << label << " @ 0x" << std::hex << base;
                if (base >= g_gameBase && base < (g_gameBase + 0x20000000)) {
                    f << " (Game RVA: 0x" << (base - g_gameBase) << ")";
                }
                f << ":\n";
                const uint8_t* p = reinterpret_cast<const uint8_t*>(base);
                for (size_t off = 0; off < size; off += 16) {
                    char line[128];
                    int pos = std::snprintf(line, sizeof(line), "  0x%012llX (+0x%03zX): ",
                                            (unsigned long long)(base + off), off);
                    for (size_t j = 0; j < 16 && (off + j) < size; j++) {
                        pos += std::snprintf(line + pos, sizeof(line) - pos, "%02X ", p[off + j]);
                    }
                    if (off + 8 <= size) {
                        uint64_t q0 = *(const uint64_t*)(p + off);
                        uint64_t q1 = (off + 16 <= size) ? *(const uint64_t*)(p + off + 8) : 0;
                        std::snprintf(line + pos, sizeof(line) - pos, " | %016llX %016llX",
                                      (unsigned long long)q0, (unsigned long long)q1);
                    }
                    f << line << "\n";
                }
            };

            f << "REGISTER MEMORY DUMPS (64 bytes each if readable):\n";
            DumpMemRegion("RSI", ctx->Rsi, 64);
            DumpMemRegion("R14", ctx->R14, 64);
            DumpMemRegion("RAX", ctx->Rax, 64);
            DumpMemRegion("RBX", ctx->Rbx, 64);
            DumpMemRegion("RCX", ctx->Rcx, 64);
            DumpMemRegion("RDX", ctx->Rdx, 64);
            DumpMemRegion("RDI", ctx->Rdi, 64);
            DumpMemRegion("R8",  ctx->R8,  64);
            DumpMemRegion("R9",  ctx->R9,  64);
            DumpMemRegion("R10", ctx->R10, 64);
            DumpMemRegion("R11", ctx->R11, 64);
            DumpMemRegion("R12", ctx->R12, 64);
            DumpMemRegion("R13", ctx->R13, 64);
            DumpMemRegion("R15", ctx->R15, 64);
            DumpMemRegion("RBP", ctx->Rbp, 64);
            f << "\n";

            auto DumpCodeWindow = [&](const char* label, uintptr_t target, size_t backBytes, size_t fwdBytes) {
                uintptr_t start = (target > backBytes) ? (target - backBytes) : 0;
                size_t total = backBytes + fwdBytes;
                if (!IsReadable(start, total)) {
                    // Fallback to smaller window if near section start
                    backBytes = 0x40;
                    fwdBytes = 0x20;
                    start = (target > backBytes) ? (target - backBytes) : 0;
                    total = backBytes + fwdBytes;
                    if (!IsReadable(start, total)) return;
                }
                f << label << " @ 0x" << std::hex << target << " (RVA: 0x" << (target - g_gameBase) << ")\n";
                const uint8_t* p = reinterpret_cast<const uint8_t*>(start);
                for (size_t off = 0; off < total; off += 16) {
                    uintptr_t lineAddr = start + off;
                    char hdr[64];
                    std::snprintf(hdr, sizeof(hdr), "  0x%llX (RVA 0x%llX): ",
                                  (unsigned long long)lineAddr,
                                  (unsigned long long)(lineAddr - g_gameBase));
                    f << hdr;
                    for (size_t j = 0; j < 16 && (off + j) < total; j++) {
                        char bbuf[4];
                        std::snprintf(bbuf, sizeof(bbuf), "%02X ", p[off + j]);
                        f << bbuf;
                    }
                    f << "\n";
                }
            };

            // Win64 Unwound Call Stack
            f << "UNWOUND CALL STACK (Win64):\n";
            using FnLookup = void*(NTAPI*)(DWORD64, PDWORD64, void*);
            using FnUnwind = void*(NTAPI*)(DWORD, DWORD64, DWORD64, void*, PCONTEXT, PVOID*, PDWORD64, void*);
            HMODULE ntdll = GetModuleHandleA("ntdll.dll");
            FnLookup fnLookup = ntdll ? (FnLookup)GetProcAddress(ntdll, "RtlLookupFunctionEntry") : nullptr;
            FnUnwind fnUnwind = ntdll ? (FnUnwind)GetProcAddress(ntdll, "RtlVirtualUnwind") : nullptr;

            std::vector<uintptr_t> unwoundGameAddrs;
            if (fnLookup && fnUnwind) {
                CONTEXT uctx = *ctx;
                for (int frame = 0; frame < 24; frame++) {
                    uintptr_t pc = (uintptr_t)uctx.Rip;
                    f << "  #" << std::dec << frame << " RIP=0x" << std::hex << pc;
                    if (pc >= g_gameBase && pc < (g_gameBase + 0x20000000)) {
                        f << " (Game RVA: 0x" << (pc - g_gameBase) << ")";
                        if (frame > 0) unwoundGameAddrs.push_back(pc);
                    }
                    f << " | RSP=0x" << uctx.Rsp << "\n";

                    DWORD64 imgBase = 0;
                    void* rf = fnLookup(pc, &imgBase, nullptr);
                    if (rf) {
                        PVOID hdata = nullptr;
                        DWORD64 estFrame = 0;
                        fnUnwind(0, imgBase, pc, rf, &uctx, &hdata, &estFrame, nullptr);
                    } else {
                        if (!IsReadable((uintptr_t)uctx.Rsp, sizeof(DWORD64))) break;
                        uctx.Rip = *(DWORD64*)uctx.Rsp;
                        uctx.Rsp += 8;
                    }
                    if (uctx.Rip == 0 || uctx.Rsp == 0) break;
                }
            } else {
                f << "  (RtlLookupFunctionEntry/RtlVirtualUnwind unavailable)\n";
            }
            f << "\n";

            DumpStackWindow(f, ctx, 0x100, 0x100);

            f << "RAW STACK (128 qwords from RSP):\n";
            uintptr_t* stack = reinterpret_cast<uintptr_t*>(ctx->Rsp);
            std::vector<uintptr_t> stackGameAddrs;
            for (int i = 0; i < 128; i++) {
                if (!IsReadable((uintptr_t)&stack[i], sizeof(uintptr_t))) break;
                uintptr_t val = stack[i];
                f << "[RSP + 0x" << std::hex << (i * 8) << "] = 0x" << val;
                if (val >= g_gameBase && val < (g_gameBase + 0x20000000)) {
                    f << "  <-- (Game RVA: 0x" << (val - g_gameBase) << ")";
                    if (IsExecutable(val)) stackGameAddrs.push_back(val);
                }
                f << "\n";
            }
            f << "\n";

            DumpCodeWindow("FAULT_CODE", rip, 0x100, 0x40);
            f << "\nCALLER CODE WINDOWS:\n";
            const auto& callerList = !unwoundGameAddrs.empty() ? unwoundGameAddrs : stackGameAddrs;
            for (size_t i = 0; i < callerList.size() && i < 6; i++) {
                size_t back = (i == 0) ? 0x240 : 0x100;
                DumpCodeWindow(i == 0 ? "IMMEDIATE_CALLER" : "CALLER", callerList[i], back, 0x40);
            }
            f << "\n";

            // Dump Chronological Emulation Trace Ring Buffer
            {
                std::lock_guard<std::mutex> lock(g_exHistMutex);
                uint64_t totalEx = g_exHistSeq;
                size_t exCount = (totalEx < EX_HIST_CAP) ? (size_t)totalEx : EX_HIST_CAP;
                uint64_t exStart = totalEx - exCount;
                f << "NON-#UD EXCEPTION HISTORY (last " << std::dec << exCount << "):\n";
                for (size_t i = 0; i < exCount; i++) {
                    const auto& ex = g_exHist[(exStart + i) % EX_HIST_CAP];
                    f << "  #" << std::dec << ex.seq
                      << " code=0x" << std::hex << ex.code
                      << " TID=0x" << ex.tid
                      << " RIP=0x" << ex.rip
                      << " (RVA: 0x" << ex.rva << ")"
                      << " info1=0x" << ex.avAddr << "\n";
                }
                f << "\n";
            }

            std::vector<TraceEntry> traceSnap;

            {
                const ThreadTraceRing& ring = g_threadTrace;

                const size_t count = ring.count;
                const uint64_t firstSeq = ring.nextSeq - count;

                traceSnap.reserve(count);

                for (uint64_t seq = firstSeq; seq < ring.nextSeq; ++seq) {
                    const TraceEntry& entry =
                        ring.entries[seq % TRACE_CAP];

                    // Only accept the fully committed entry for this sequence.
                    if (entry.seq == seq) {
                        traceSnap.push_back(entry);
                    }
                }
            }

            f << "LAST TRACE CODE WINDOWS (up to 4 unique recent RVAs):\n";
            std::vector<uintptr_t> seenTraceRvas;
            for (auto it = traceSnap.rbegin(); it != traceSnap.rend() && seenTraceRvas.size() < 4; ++it) {
                if (std::find(seenTraceRvas.begin(), seenTraceRvas.end(), it->rva) == seenTraceRvas.end()) {
                    seenTraceRvas.push_back(it->rva);
                    DumpCodeWindow("TRACE_RVA", g_gameBase + it->rva, 0x40, 0x80);
                }
            }
            f << "\n";

            auto DumpNearbyPatches = [&](const char* label, uintptr_t target) {
                uintptr_t lo = (target > 0x400) ? (target - 0x400) : 0;
                uintptr_t hi = target + 0x400;
                auto it = std::lower_bound(
                    g_patchedInsts.begin(), g_patchedInsts.end(), lo,
                    [](const PatchedInst& e, uintptr_t v) { return e.addr < v; });
                for (; it != g_patchedInsts.end() && it->addr <= hi; ++it) {
                    f << "  NEAR [" << label << "] RVA=0x" << std::hex << (it->addr - g_gameBase)
                      << " (" << it->secName << "/" << (it->inPdata ? "PDATA" : "GAP")
                      << ") " << ZydisMnemonicGetString(it->ins.mnemonic) << "\n";
                }
            };
            f << "PATCHED INSTRUCTIONS NEAR CRASH/CALLERS/RECENT TRACE (+/-0x400):\n";
            DumpNearbyPatches("FAULT_RIP", rip);
            for (size_t i = 0; i < callerList.size() && i < 4; i++) {
                DumpNearbyPatches("CALLER", callerList[i]);
            }
            for (uintptr_t trva : seenTraceRvas) {
                DumpNearbyPatches("TRACE", g_gameBase + trva);
            }
            f << "\n";

            static const char* kGprNames[16] = {
                "RAX","RCX","RDX","RBX","RSP","RBP","RSI","RDI",
                "R8","R9","R10","R11","R12","R13","R14","R15"
            };

            f << "CHRONOLOGICAL EMULATION TRACE (last " << std::dec << traceSnap.size() << " hits):\n";
            for (const auto& te : traceSnap) {
                f << "#" << std::dec << te.seq
                  << " TID=0x" << std::hex << te.tid
                  << " RVA=0x" << te.rva
                  << " " << (te.mnemonic ? te.mnemonic : "?")
                  << " [" << (te.handled ? "OK" : "UNHANDLED") << "] (";
                for (int b = 0; b < te.len; b++) {
                    char bbuf[4];
                    std::snprintf(bbuf, sizeof(bbuf), "%02X%s", te.bytes[b], (b + 1 < te.len) ? " " : "");
                    f << bbuf;
                }
                f << ")";

                if (te.eflagsPre != te.eflagsPost) {
                    f << " | EFLAGS:0x" << te.eflagsPre << "->0x" << te.eflagsPost;
                }
                for (int g = 0; g < 16; g++) {
                    if (te.gprPre[g] != te.gprPost[g]) {
                        f << " | " << kGprNames[g] << ":0x" << te.gprPre[g] << "->0x" << te.gprPost[g];
                    }
                }
                for (int v = 0; v < 16; v++) {
                    bool xmmChanged = (te.xmmPre[v].Low != te.xmmPost[v].Low) || (te.xmmPre[v].High != te.xmmPost[v].High);
                    bool ymmChanged = (te.ymmHiPre[v].Low != te.ymmHiPost[v].Low) || (te.ymmHiPre[v].High != te.ymmHiPost[v].High) || (te.avxPre != te.avxPost);
                    if (xmmChanged || ymmChanged) {
                        char vbuf[160];
                        std::snprintf(vbuf, sizeof(vbuf),
                                      " | YMM%d:%016llX_%016llX_%016llX_%016llX->%016llX_%016llX_%016llX_%016llX",
                                      v,
                                      (unsigned long long)te.ymmHiPre[v].High, (unsigned long long)te.ymmHiPre[v].Low,
                                      (unsigned long long)te.xmmPre[v].High, (unsigned long long)te.xmmPre[v].Low,
                                      (unsigned long long)te.ymmHiPost[v].High, (unsigned long long)te.ymmHiPost[v].Low,
                                      (unsigned long long)te.xmmPost[v].High, (unsigned long long)te.xmmPost[v].Low);
                        f << vbuf;
                    }
                }
                f << "\n";
            }

            f.flush();

            // Retener el proceso para asegurar que el sistema operativo complete 
            // el vaciado de los buffers de disco antes de terminar el proceso
            Sleep(10000);
        }
        return EXCEPTION_CONTINUE_SEARCH;
    }
    if (code != EXCEPTION_ILLEGAL_INSTRUCTION) {
        return EXCEPTION_CONTINUE_SEARCH;
    }

    std::call_once(g_patchOnce, [&]() {
        g_firstUdRva = reinterpret_cast<uintptr_t>(pEx->ContextRecord->Rip) - g_gameBase;
        ScanAndPatchLzcntTzcnt();
    });

    uint8_t* rip = reinterpret_cast<uint8_t*>(pEx->ContextRecord->Rip);
    const PatchedInst* patched = nullptr;
    if (rip[0] == 0x0F && rip[1] == 0x0B) {
        patched = FindPatchedInst(reinterpret_cast<uintptr_t>(rip));
    }
    const bool isPatched = (patched != nullptr);

    const ZydisDecodedInstruction* insPtr = nullptr;
    const ZydisDecodedOperand* operands = nullptr;
    const uint8_t* insBytes = rip;

    if (isPatched) {
        // Decoded once at startup: reference it, no copy.
        insPtr   = &patched->ins;
        operands = patched->operands;
        insBytes = patched->origBytes;
    } else {
        const DecodedSite* site = DecodeSiteCached(reinterpret_cast<uintptr_t>(rip));
        if (!site) return EXCEPTION_CONTINUE_SEARCH;
        insPtr   = &site->ins;
        operands = site->operands;
    }
    const ZydisDecodedInstruction& ins = *insPtr;

    TraceEntry tracePre{};
    tracePre.tid = GetCurrentThreadId();
    tracePre.rva = (uintptr_t)rip - g_gameBase;
    tracePre.mnemonic = ZydisMnemonicGetString(ins.mnemonic);
    tracePre.len = ins.length;
    std::memcpy(tracePre.bytes, insBytes, ins.length < 15 ? ins.length : 15);
    tracePre.eflagsPre = pEx->ContextRecord->EFlags;
    {
        auto* tibUd = reinterpret_cast<NT_TIB*>(NtCurrentTeb());
        t_lastUd.ctxAddr = (uintptr_t)pEx->ContextRecord;
        t_lastUd.recAddr = (uintptr_t)pEx->ExceptionRecord;
        t_lastUd.rsp     = (uintptr_t)pEx->ContextRecord->Rsp;
        t_lastUd.rva     = tracePre.rva;
        t_lastUd.stackLo = (uintptr_t)tibUd->StackLimit;
        t_lastUd.stackHi = (uintptr_t)tibUd->StackBase;
        t_lastUd.hits++;
    }

    // Always capture GPRs, even with FullTrace=0.
    CaptureGprs(pEx->ContextRecord, tracePre.gprPre);

    if (g_fullTrace) {
        CaptureVecState(
            pEx->ContextRecord,
            tracePre.xmmPre,
            tracePre.ymmHiPre,
            tracePre.avxPre
        );
    }

    bool handled = false;
    bool is256 = (ins.operand_width == 256) || (operands[0].size == 256);

    // 1. Try universal FMA3 handler
    if (EmulateFMA(pEx->ContextRecord, ins, operands)) {
        handled = true;
    }

    // 2. Try F16C
    if (!handled) {
        if (ins.mnemonic == ZYDIS_MNEMONIC_VCVTPH2PS) {
            int dstIdx = operands[0].reg.value - (is256 ? ZYDIS_REGISTER_YMM0 : ZYDIS_REGISTER_XMM0);
            YMMReg dst{};
            uint16_t halfs[8] = {0};
            if (operands[1].type == ZYDIS_OPERAND_TYPE_MEMORY) {
                uint8_t* addr = ResolveAddress(pEx->ContextRecord, &operands[1].mem, ins.length);
                std::memcpy(halfs, addr, is256 ? 16 : 8);
            } else {
                int srcIdx = operands[1].reg.value - ZYDIS_REGISTER_XMM0;
                YMMReg src = ReadYMM(pEx->ContextRecord, srcIdx);
                std::memcpy(halfs, src.u16, 16);
            }
            int count = is256 ? 8 : 4;
            for (int i = 0; i < count; i++) dst.f32[i] = HalfToFloat(halfs[i]);
            WriteYMM(pEx->ContextRecord, dstIdx, dst, is256);
            handled = true;
        } else if (ins.mnemonic == ZYDIS_MNEMONIC_VCVTPS2PH) {
            YMMReg src{};
            if (operands[1].type == ZYDIS_OPERAND_TYPE_MEMORY) {
                uint8_t* addr = ResolveAddress(pEx->ContextRecord, &operands[1].mem, ins.length);
                std::memcpy(&src, addr, is256 ? 32 : 16);
            } else {
                int srcIdx = operands[1].reg.value - (is256 ? ZYDIS_REGISTER_YMM0 : ZYDIS_REGISTER_XMM0);
                src = ReadYMM(pEx->ContextRecord, srcIdx);
            }
            uint16_t halfs[8] = {0};
            int count = is256 ? 8 : 4;
            for (int i = 0; i < count; i++) halfs[i] = FloatToHalf(src.f32[i]);
            if (operands[0].type == ZYDIS_OPERAND_TYPE_MEMORY) {
                uint8_t* addr = ResolveAddress(pEx->ContextRecord, &operands[0].mem, ins.length);
                std::memcpy(addr, halfs, count * 2);
            } else {
                int dstIdx = operands[0].reg.value - ZYDIS_REGISTER_XMM0;
                YMMReg dst{};
                std::memcpy(dst.u16, halfs, count * 2);
                WriteYMM(pEx->ContextRecord, dstIdx, dst, false);
            }
            handled = true;
        }
    }

    // 3. Try AVX2 Integer & Bitwise ops
    if (!handled && (ins.mnemonic == ZYDIS_MNEMONIC_VPXOR || ins.mnemonic == ZYDIS_MNEMONIC_VPAND ||
                     ins.mnemonic == ZYDIS_MNEMONIC_VPOR  || ins.mnemonic == ZYDIS_MNEMONIC_VPANDN ||
                     ins.mnemonic == ZYDIS_MNEMONIC_VPADDB || ins.mnemonic == ZYDIS_MNEMONIC_VPADDW ||
                     ins.mnemonic == ZYDIS_MNEMONIC_VPADDD || ins.mnemonic == ZYDIS_MNEMONIC_VPADDQ ||
                     ins.mnemonic == ZYDIS_MNEMONIC_VPSUBB || ins.mnemonic == ZYDIS_MNEMONIC_VPSUBW ||
                     ins.mnemonic == ZYDIS_MNEMONIC_VPSUBD || ins.mnemonic == ZYDIS_MNEMONIC_VPSUBQ ||
                     ins.mnemonic == ZYDIS_MNEMONIC_VPMULLW || ins.mnemonic == ZYDIS_MNEMONIC_VPMULLD ||
                     ins.mnemonic == ZYDIS_MNEMONIC_VPMULDQ || ins.mnemonic == ZYDIS_MNEMONIC_VPMULUDQ ||
                     ins.mnemonic == ZYDIS_MNEMONIC_VPMADDWD || ins.mnemonic == ZYDIS_MNEMONIC_VPMADDUBSW ||
                     ins.mnemonic == ZYDIS_MNEMONIC_VPCMPEQB || ins.mnemonic == ZYDIS_MNEMONIC_VPCMPEQW ||
                     ins.mnemonic == ZYDIS_MNEMONIC_VPCMPEQD || ins.mnemonic == ZYDIS_MNEMONIC_VPCMPEQQ ||
                     ins.mnemonic == ZYDIS_MNEMONIC_VPCMPGTB || ins.mnemonic == ZYDIS_MNEMONIC_VPCMPGTW ||
                     ins.mnemonic == ZYDIS_MNEMONIC_VPCMPGTD || ins.mnemonic == ZYDIS_MNEMONIC_VPCMPGTQ ||
                     ins.mnemonic == ZYDIS_MNEMONIC_VPMINUB || ins.mnemonic == ZYDIS_MNEMONIC_VPMAXUB ||
                     ins.mnemonic == ZYDIS_MNEMONIC_VPMINSD || ins.mnemonic == ZYDIS_MNEMONIC_VPMAXSD ||
                     ins.mnemonic == ZYDIS_MNEMONIC_VPMINUD || ins.mnemonic == ZYDIS_MNEMONIC_VPMAXUD ||
                     ins.mnemonic == ZYDIS_MNEMONIC_VPSADBW ||
                     ins.mnemonic == ZYDIS_MNEMONIC_VPBROADCASTB || ins.mnemonic == ZYDIS_MNEMONIC_VPBROADCASTW ||
                     ins.mnemonic == ZYDIS_MNEMONIC_VPBROADCASTD || ins.mnemonic == ZYDIS_MNEMONIC_VPBROADCASTQ ||
                     ins.mnemonic == ZYDIS_MNEMONIC_VBROADCASTSS || ins.mnemonic == ZYDIS_MNEMONIC_VBROADCASTSD ||
                     ins.mnemonic == ZYDIS_MNEMONIC_VBROADCASTI128 || ins.mnemonic == ZYDIS_MNEMONIC_VBROADCASTF128 ||
                     ins.mnemonic == ZYDIS_MNEMONIC_VPERMD || ins.mnemonic == ZYDIS_MNEMONIC_VPERMPS ||
                     ins.mnemonic == ZYDIS_MNEMONIC_VPERMQ || ins.mnemonic == ZYDIS_MNEMONIC_VPERMPD ||
                     ins.mnemonic == ZYDIS_MNEMONIC_VPSHUFD ||
                     ins.mnemonic == ZYDIS_MNEMONIC_VPSHUFHW ||
                     ins.mnemonic == ZYDIS_MNEMONIC_VPSHUFLW ||
                     ins.mnemonic == ZYDIS_MNEMONIC_VPSHUFB ||
                     ins.mnemonic == ZYDIS_MNEMONIC_VPBLENDD ||
                     ins.mnemonic == ZYDIS_MNEMONIC_VPBLENDW ||
                     ins.mnemonic == ZYDIS_MNEMONIC_VPBLENDVB ||
                     ins.mnemonic == ZYDIS_MNEMONIC_VPALIGNR || ins.mnemonic == ZYDIS_MNEMONIC_VINSERTI128 ||
                     ins.mnemonic == ZYDIS_MNEMONIC_VPUNPCKLBW || ins.mnemonic == ZYDIS_MNEMONIC_VPUNPCKHBW ||
                     ins.mnemonic == ZYDIS_MNEMONIC_VPUNPCKLWD || ins.mnemonic == ZYDIS_MNEMONIC_VPUNPCKHWD ||
                     ins.mnemonic == ZYDIS_MNEMONIC_VPUNPCKLDQ || ins.mnemonic == ZYDIS_MNEMONIC_VPUNPCKHDQ ||
                     ins.mnemonic == ZYDIS_MNEMONIC_VPUNPCKLQDQ || ins.mnemonic == ZYDIS_MNEMONIC_VPUNPCKHQDQ ||
                     ins.mnemonic == ZYDIS_MNEMONIC_VPACKSSDW || ins.mnemonic == ZYDIS_MNEMONIC_VPACKUSDW ||
                     ins.mnemonic == ZYDIS_MNEMONIC_VPACKSSWB || ins.mnemonic == ZYDIS_MNEMONIC_VPACKUSWB ||
                     ins.mnemonic == ZYDIS_MNEMONIC_VPERM2I128 ||
                     ins.mnemonic == ZYDIS_MNEMONIC_VPSRLD || ins.mnemonic == ZYDIS_MNEMONIC_VPSLLD ||
                     ins.mnemonic == ZYDIS_MNEMONIC_VPSRAD || ins.mnemonic == ZYDIS_MNEMONIC_VPSRLQ ||
                     ins.mnemonic == ZYDIS_MNEMONIC_VPSLLQ || ins.mnemonic == ZYDIS_MNEMONIC_VPSRLW ||
                     ins.mnemonic == ZYDIS_MNEMONIC_VPSLLW || ins.mnemonic == ZYDIS_MNEMONIC_VPSRLVD ||
                     ins.mnemonic == ZYDIS_MNEMONIC_VPSLLVD || ins.mnemonic == ZYDIS_MNEMONIC_VPSRAVD)) {

        int dstIdx = GetVecRegIdx(operands[0].reg.value);
        YMMReg dst{};
        YMMReg src1{};
        YMMReg src2{};

        if (operands[1].type == ZYDIS_OPERAND_TYPE_REGISTER) {
            src1 = ReadYMM(pEx->ContextRecord, GetVecRegIdx(operands[1].reg.value));
        } else if (operands[1].type == ZYDIS_OPERAND_TYPE_MEMORY &&
                   ins.mnemonic != ZYDIS_MNEMONIC_VPBROADCASTB &&
                   ins.mnemonic != ZYDIS_MNEMONIC_VPBROADCASTW &&
                   ins.mnemonic != ZYDIS_MNEMONIC_VPBROADCASTD &&
                   ins.mnemonic != ZYDIS_MNEMONIC_VPBROADCASTQ &&
                   ins.mnemonic != ZYDIS_MNEMONIC_VBROADCASTSS &&
                   ins.mnemonic != ZYDIS_MNEMONIC_VBROADCASTSD &&
                   ins.mnemonic != ZYDIS_MNEMONIC_VBROADCASTI128 &&
                   ins.mnemonic != ZYDIS_MNEMONIC_VBROADCASTF128) {
            uint8_t* addr = ResolveAddress(pEx->ContextRecord, &operands[1].mem, ins.length);
            std::memcpy(&src1, addr, is256 ? 32 : 16);
        }

        if (operands[2].type == ZYDIS_OPERAND_TYPE_MEMORY) {
            uint8_t* addr = ResolveAddress(pEx->ContextRecord, &operands[2].mem, ins.length);
            bool is128ShiftCount = (ins.mnemonic == ZYDIS_MNEMONIC_VPSRLD ||
                                    ins.mnemonic == ZYDIS_MNEMONIC_VPSLLD ||
                                    ins.mnemonic == ZYDIS_MNEMONIC_VPSRAD ||
                                    ins.mnemonic == ZYDIS_MNEMONIC_VPSRLQ ||
                                    ins.mnemonic == ZYDIS_MNEMONIC_VPSLLQ ||
                                    ins.mnemonic == ZYDIS_MNEMONIC_VPSRLW ||
                                    ins.mnemonic == ZYDIS_MNEMONIC_VPSLLW);
            size_t memBytes = (ins.mnemonic == ZYDIS_MNEMONIC_VINSERTI128 || is128ShiftCount) ? 16 : (is256 ? 32 : 16);
            std::memcpy(&src2, addr, memBytes);
        } else if (operands[2].type == ZYDIS_OPERAND_TYPE_REGISTER) {
            src2 = ReadYMM(pEx->ContextRecord, GetVecRegIdx(operands[2].reg.value));
        }

        auto GetShiftCount = [&]() -> uint64_t {
            if (operands[2].type == ZYDIS_OPERAND_TYPE_IMMEDIATE) {
                return operands[2].imm.value.u;
            }
            if (operands[2].type == ZYDIS_OPERAND_TYPE_MEMORY) {
                return *(uint64_t*)ResolveAddress(pEx->ContextRecord, &operands[2].mem, ins.length);
            }
            return ReadYMM(pEx->ContextRecord, GetVecRegIdx(operands[2].reg.value)).u64[0];
        };

        switch (ins.mnemonic) {
            case ZYDIS_MNEMONIC_VPXOR:
                for (int i = 0; i < 4; i++) dst.u64[i] = src1.u64[i] ^ src2.u64[i];
                break;
            case ZYDIS_MNEMONIC_VPAND:
                for (int i = 0; i < 4; i++) dst.u64[i] = src1.u64[i] & src2.u64[i];
                break;
            case ZYDIS_MNEMONIC_VPOR:
                for (int i = 0; i < 4; i++) dst.u64[i] = src1.u64[i] | src2.u64[i];
                break;
            case ZYDIS_MNEMONIC_VPANDN:
                for (int i = 0; i < 4; i++) dst.u64[i] = (~src1.u64[i]) & src2.u64[i];
                break;
            case ZYDIS_MNEMONIC_VPADDB:
                for (int i = 0; i < 32; i++) dst.u8[i] = src1.u8[i] + src2.u8[i];
                break;
            case ZYDIS_MNEMONIC_VPADDW:
                for (int i = 0; i < 16; i++) dst.u16[i] = src1.u16[i] + src2.u16[i];
                break;
            case ZYDIS_MNEMONIC_VPADDD:
                for (int i = 0; i < 8; i++) dst.u32[i] = src1.u32[i] + src2.u32[i];
                break;
            case ZYDIS_MNEMONIC_VPADDQ:
                for (int i = 0; i < 4; i++) dst.u64[i] = src1.u64[i] + src2.u64[i];
                break;
            case ZYDIS_MNEMONIC_VPSUBB:
                for (int i = 0; i < 32; i++) dst.u8[i] = src1.u8[i] - src2.u8[i];
                break;
            case ZYDIS_MNEMONIC_VPSUBW:
                for (int i = 0; i < 16; i++) dst.u16[i] = src1.u16[i] - src2.u16[i];
                break;
            case ZYDIS_MNEMONIC_VPSUBD:
                for (int i = 0; i < 8; i++) dst.u32[i] = src1.u32[i] - src2.u32[i];
                break;
            case ZYDIS_MNEMONIC_VPSUBQ:
                for (int i = 0; i < 4; i++) dst.u64[i] = src1.u64[i] - src2.u64[i];
                break;
            case ZYDIS_MNEMONIC_VPMULLW:
                for (int i = 0; i < 16; i++) dst.u16[i] = (uint16_t)((int16_t)src1.u16[i] * (int16_t)src2.u16[i]);
                break;
            case ZYDIS_MNEMONIC_VPMULLD:
                for (int i = 0; i < 8; i++) dst.i32[i] = src1.i32[i] * src2.i32[i];
                break;
            case ZYDIS_MNEMONIC_VPMULDQ:
                for (int i = 0; i < 4; i++) dst.i64[i] = (int64_t)src1.i32[i * 2] * (int64_t)src2.i32[i * 2];
                break;
            case ZYDIS_MNEMONIC_VPMULUDQ:
                for (int i = 0; i < 4; i++) dst.u64[i] = (uint64_t)src1.u32[i * 2] * (uint64_t)src2.u32[i * 2];
                break;
            case ZYDIS_MNEMONIC_VPMADDWD: {
                int count = is256 ? 8 : 4;
                for (int i = 0; i < count; i++) {
                    int32_t prod0 = (int32_t)(int16_t)src1.u16[2 * i] * (int32_t)(int16_t)src2.u16[2 * i];
                    int32_t prod1 = (int32_t)(int16_t)src1.u16[2 * i + 1] * (int32_t)(int16_t)src2.u16[2 * i + 1];
                    dst.u32[i] = (uint32_t)(prod0 + prod1);
                }
                break;
            }
            case ZYDIS_MNEMONIC_VPMADDUBSW: {
                int count = is256 ? 16 : 8;
                for (int i = 0; i < count; i++) {
                    int32_t prod0 = (int32_t)src1.u8[2 * i] * (int32_t)(int8_t)src2.u8[2 * i];
                    int32_t prod1 = (int32_t)src1.u8[2 * i + 1] * (int32_t)(int8_t)src2.u8[2 * i + 1];
                    int32_t sum = prod0 + prod1;
                    if (sum > 32767) sum = 32767;
                    else if (sum < -32768) sum = -32768;
                    dst.u16[i] = (uint16_t)(int16_t)sum;
                }
                break;
            }
            case ZYDIS_MNEMONIC_VPCMPEQB:
                for (int i = 0; i < 32; i++) dst.u8[i] = (src1.u8[i] == src2.u8[i]) ? 0xFF : 0;
                break;
            case ZYDIS_MNEMONIC_VPCMPEQW:
                for (int i = 0; i < 16; i++) dst.u16[i] = (src1.u16[i] == src2.u16[i]) ? 0xFFFF : 0;
                break;
            case ZYDIS_MNEMONIC_VPCMPEQD:
                for (int i = 0; i < 8; i++) dst.u32[i] = (src1.u32[i] == src2.u32[i]) ? 0xFFFFFFFFU : 0;
                break;
            case ZYDIS_MNEMONIC_VPCMPEQQ:
                for (int i = 0; i < 4; i++) dst.u64[i] = (src1.u64[i] == src2.u64[i]) ? 0xFFFFFFFFFFFFFFFFULL : 0;
                break;
            case ZYDIS_MNEMONIC_VPCMPGTB:
                for (int i = 0; i < 32; i++) dst.u8[i] = ((int8_t)src1.u8[i] > (int8_t)src2.u8[i]) ? 0xFF : 0;
                break;
            case ZYDIS_MNEMONIC_VPCMPGTW:
                for (int i = 0; i < 16; i++) dst.u16[i] = ((int16_t)src1.u16[i] > (int16_t)src2.u16[i]) ? 0xFFFF : 0;
                break;
            case ZYDIS_MNEMONIC_VPCMPGTD:
                for (int i = 0; i < 8; i++) dst.u32[i] = (src1.i32[i] > src2.i32[i]) ? 0xFFFFFFFFU : 0;
                break;
            case ZYDIS_MNEMONIC_VPCMPGTQ:
                for (int i = 0; i < 4; i++) dst.u64[i] = (src1.i64[i] > src2.i64[i]) ? 0xFFFFFFFFFFFFFFFFULL : 0;
                break;
            case ZYDIS_MNEMONIC_VPMINUB:
                for (int i = 0; i < 32; i++) dst.u8[i] = (src1.u8[i] < src2.u8[i]) ? src1.u8[i] : src2.u8[i];
                break;
            case ZYDIS_MNEMONIC_VPMAXUB:
                for (int i = 0; i < 32; i++) dst.u8[i] = (src1.u8[i] > src2.u8[i]) ? src1.u8[i] : src2.u8[i];
                break;
            case ZYDIS_MNEMONIC_VPMINSD:
                for (int i = 0; i < 8; i++) dst.i32[i] = (src1.i32[i] < src2.i32[i]) ? src1.i32[i] : src2.i32[i];
                break;
            case ZYDIS_MNEMONIC_VPMAXSD:
                for (int i = 0; i < 8; i++) dst.i32[i] = (src1.i32[i] > src2.i32[i]) ? src1.i32[i] : src2.i32[i];
                break;
            case ZYDIS_MNEMONIC_VPMINUD:
                for (int i = 0; i < 8; i++) dst.u32[i] = (src1.u32[i] < src2.u32[i]) ? src1.u32[i] : src2.u32[i];
                break;
            case ZYDIS_MNEMONIC_VPMAXUD:
                for (int i = 0; i < 8; i++) dst.u32[i] = (src1.u32[i] > src2.u32[i]) ? src1.u32[i] : src2.u32[i];
                break;
            case ZYDIS_MNEMONIC_VPSADBW: {
                int lanes = is256 ? 2 : 1;
                for (int l = 0; l < lanes; l++) {
                    uint16_t sum0 = 0;
                    uint16_t sum1 = 0;
                    for (int i = 0; i < 8; i++) {
                        int diff0 = (int)src1.u8[l * 16 + i] - (int)src2.u8[l * 16 + i];
                        sum0 += (uint16_t)(diff0 < 0 ? -diff0 : diff0);

                        int diff1 = (int)src1.u8[l * 16 + 8 + i] - (int)src2.u8[l * 16 + 8 + i];
                        sum1 += (uint16_t)(diff1 < 0 ? -diff1 : diff1);
                    }
                    dst.u64[l * 2 + 0] = sum0;
                    dst.u64[l * 2 + 1] = sum1;
                }
                break;
            }
            case ZYDIS_MNEMONIC_VPBROADCASTB: {
                uint8_t val = (operands[1].type == ZYDIS_OPERAND_TYPE_MEMORY) ? *ResolveAddress(pEx->ContextRecord, &operands[1].mem, ins.length) : src1.u8[0];
                for (int i = 0; i < (is256 ? 32 : 16); i++) dst.u8[i] = val;
                break;
            }
            case ZYDIS_MNEMONIC_VPBROADCASTW: {
                uint16_t val = (operands[1].type == ZYDIS_OPERAND_TYPE_MEMORY) ? *(uint16_t*)ResolveAddress(pEx->ContextRecord, &operands[1].mem, ins.length) : src1.u16[0];
                for (int i = 0; i < (is256 ? 16 : 8); i++) dst.u16[i] = val;
                break;
            }
            case ZYDIS_MNEMONIC_VPBROADCASTD: {
                uint32_t val = (operands[1].type == ZYDIS_OPERAND_TYPE_MEMORY) ? *(uint32_t*)ResolveAddress(pEx->ContextRecord, &operands[1].mem, ins.length) : src1.u32[0];
                for (int i = 0; i < (is256 ? 8 : 4); i++) dst.u32[i] = val;
                break;
            }
            case ZYDIS_MNEMONIC_VPBROADCASTQ: {
                uint64_t val = (operands[1].type == ZYDIS_OPERAND_TYPE_MEMORY) ? *(uint64_t*)ResolveAddress(pEx->ContextRecord, &operands[1].mem, ins.length) : src1.u64[0];
                for (int i = 0; i < (is256 ? 4 : 2); i++) dst.u64[i] = val;
                break;
            }
            case ZYDIS_MNEMONIC_VBROADCASTF128:
            case ZYDIS_MNEMONIC_VBROADCASTI128: {
                // Load exactly 128 bits and duplicate into both YMM halves.
                uint8_t* addr = ResolveAddress(
                    pEx->ContextRecord,
                    &operands[1].mem,
                    ins.length
                );

                std::memcpy(&dst.xmm[0], addr, 16);
                dst.xmm[1] = dst.xmm[0];
                break;
            }
            case ZYDIS_MNEMONIC_VBROADCASTSS: {
                uint32_t val = (operands[1].type == ZYDIS_OPERAND_TYPE_MEMORY)
                    ? *(uint32_t*)ResolveAddress(pEx->ContextRecord, &operands[1].mem, ins.length)
                    : src1.u32[0];

                int count = is256 ? 8 : 4;
                for (int i = 0; i < count; i++) {
                    dst.u32[i] = val;
                }
                break;
            }
            case ZYDIS_MNEMONIC_VBROADCASTSD: {
                uint64_t val = (operands[1].type == ZYDIS_OPERAND_TYPE_MEMORY)
                    ? *(uint64_t*)ResolveAddress(pEx->ContextRecord, &operands[1].mem, ins.length)
                    : src1.u64[0];

                int count = is256 ? 4 : 2;
                for (int i = 0; i < count; i++) {
                    dst.u64[i] = val;
                }
                break;
            }
            case ZYDIS_MNEMONIC_VPERMD:
            case ZYDIS_MNEMONIC_VPERMPS:
                for (int i = 0; i < 8; i++) dst.u32[i] = src2.u32[src1.u32[i] & 7];
                break;
            case ZYDIS_MNEMONIC_VPERMQ:
            case ZYDIS_MNEMONIC_VPERMPD: {
                uint8_t imm = (uint8_t)operands[2].imm.value.u;
                for (int i = 0; i < 4; i++) dst.u64[i] = src1.u64[(imm >> (i * 2)) & 3];
                break;
            }
            case ZYDIS_MNEMONIC_VPSHUFD: {
                uint8_t imm = (uint8_t)operands[2].imm.value.u;
                int count = is256 ? 8 : 4;
                for (int i = 0; i < count; i++) {
                    int laneBase = (i / 4) * 4;
                    int sel = (imm >> ((i % 4) * 2)) & 3;
                    dst.u32[i] = src1.u32[laneBase + sel];
                }
                break;
            }
            case ZYDIS_MNEMONIC_VPSHUFHW: {
                // Shuffle the upper four 16-bit words independently
                // inside each 128-bit lane. The lower four words remain unchanged.
                uint8_t imm = (uint8_t)operands[2].imm.value.u;

                dst = src1;

                int lanes = is256 ? 2 : 1;

                for (int l = 0; l < lanes; l++) {
                    int laneBase = l * 8;

                    for (int i = 0; i < 4; i++) {
                        int sel = (imm >> (i * 2)) & 3;

                        dst.u16[laneBase + 4 + i] =
                            src1.u16[laneBase + 4 + sel];
                    }
                }
                break;
            }
            case ZYDIS_MNEMONIC_VPSHUFLW: {
                // Shuffle the lower four 16-bit words independently
                // inside each 128-bit lane. The upper four words remain unchanged.
                uint8_t imm = (uint8_t)operands[2].imm.value.u;

                dst = src1;

                int lanes = is256 ? 2 : 1;

                for (int l = 0; l < lanes; l++) {
                    int laneBase = l * 8;

                    for (int i = 0; i < 4; i++) {
                        int sel = (imm >> (i * 2)) & 3;

                        dst.u16[laneBase + i] =
                            src1.u16[laneBase + sel];
                    }
                }
                break;
            }
            case ZYDIS_MNEMONIC_VPSHUFB: {
                int lanes = is256 ? 2 : 1;
                for (int l = 0; l < lanes; l++) {
                    for (int i = 0; i < 16; i++) {
                        uint8_t ctrl = src2.u8[l * 16 + i];
                        dst.u8[l * 16 + i] = (ctrl & 0x80) ? 0 : src1.u8[l * 16 + (ctrl & 0x0F)];
                    }
                }
                break;
            }
            case ZYDIS_MNEMONIC_VPBLENDD: {
                uint8_t mask = (uint8_t)operands[3].imm.value.u;
                int count = is256 ? 8 : 4;
                for (int i = 0; i < count; i++) {
                    dst.u32[i] = ((mask >> i) & 1) ? src2.u32[i] : src1.u32[i];
                }
                break;
            }
            case ZYDIS_MNEMONIC_VPBLENDW: {
                uint8_t mask = (uint8_t)operands[3].imm.value.u;
                int lanes = is256 ? 2 : 1;
                for (int l = 0; l < lanes; l++) {
                    int laneBase = l * 8;
                    for (int i = 0; i < 8; i++) {
                        dst.u16[laneBase + i] = ((mask >> i) & 1) ? src2.u16[laneBase + i] : src1.u16[laneBase + i];
                    }
                }
                break;
            }
            case ZYDIS_MNEMONIC_VPBLENDVB: {
                YMMReg mask = ReadYMM(pEx->ContextRecord, GetVecRegIdx(operands[3].reg.value));
                int count = is256 ? 32 : 16;
                for (int i = 0; i < count; i++) {
                    dst.u8[i] = (mask.u8[i] & 0x80) ? src2.u8[i] : src1.u8[i];
                }
                break;
            }
            case ZYDIS_MNEMONIC_VPALIGNR: {
                uint8_t imm = (uint8_t)operands[3].imm.value.u;
                int lanes = is256 ? 2 : 1;
                for (int l = 0; l < lanes; l++) {
                    uint8_t buf[32];
                    std::memcpy(buf, &src2.u8[l * 16], 16);
                    std::memcpy(buf + 16, &src1.u8[l * 16], 16);
                    for (int j = 0; j < 16; j++) {
                        dst.u8[l * 16 + j] = (imm + j < 32) ? buf[imm + j] : 0;
                    }
                }
                break;
            }
            case ZYDIS_MNEMONIC_VINSERTI128: {
                dst = src1;
                uint8_t sel = (uint8_t)operands[3].imm.value.u & 1;
                dst.xmm[sel] = src2.xmm[0];
                break;
            }
            case ZYDIS_MNEMONIC_VPUNPCKLBW: {
                int lanes = is256 ? 2 : 1;
                for (int l = 0; l < lanes; l++) {
                    for (int i = 0; i < 8; i++) {
                        dst.u8[l * 16 + i * 2]     = src1.u8[l * 16 + i];
                        dst.u8[l * 16 + i * 2 + 1] = src2.u8[l * 16 + i];
                    }
                }
                break;
            }
            case ZYDIS_MNEMONIC_VPUNPCKHBW: {
                int lanes = is256 ? 2 : 1;
                for (int l = 0; l < lanes; l++) {
                    for (int i = 0; i < 8; i++) {
                        dst.u8[l * 16 + i * 2]     = src1.u8[l * 16 + 8 + i];
                        dst.u8[l * 16 + i * 2 + 1] = src2.u8[l * 16 + 8 + i];
                    }
                }
                break;
            }
            case ZYDIS_MNEMONIC_VPUNPCKLWD: {
                int lanes = is256 ? 2 : 1;
                for (int l = 0; l < lanes; l++) {
                    for (int i = 0; i < 4; i++) {
                        dst.u16[l * 8 + i * 2]     = src1.u16[l * 8 + i];
                        dst.u16[l * 8 + i * 2 + 1] = src2.u16[l * 8 + i];
                    }
                }
                break;
            }
            case ZYDIS_MNEMONIC_VPUNPCKHWD: {
                int lanes = is256 ? 2 : 1;
                for (int l = 0; l < lanes; l++) {
                    for (int i = 0; i < 4; i++) {
                        dst.u16[l * 8 + i * 2]     = src1.u16[l * 8 + 4 + i];
                        dst.u16[l * 8 + i * 2 + 1] = src2.u16[l * 8 + 4 + i];
                    }
                }
                break;
            }
            case ZYDIS_MNEMONIC_VPUNPCKLDQ: {
                int lanes = is256 ? 2 : 1;
                for (int l = 0; l < lanes; l++) {
                    for (int i = 0; i < 2; i++) {
                        dst.u32[l * 4 + i * 2]     = src1.u32[l * 4 + i];
                        dst.u32[l * 4 + i * 2 + 1] = src2.u32[l * 4 + i];
                    }
                }
                break;
            }
            case ZYDIS_MNEMONIC_VPUNPCKHDQ: {
                int lanes = is256 ? 2 : 1;
                for (int l = 0; l < lanes; l++) {
                    for (int i = 0; i < 2; i++) {
                        dst.u32[l * 4 + i * 2]     = src1.u32[l * 4 + 2 + i];
                        dst.u32[l * 4 + i * 2 + 1] = src2.u32[l * 4 + 2 + i];
                    }
                }
                break;
            }
            case ZYDIS_MNEMONIC_VPUNPCKLQDQ: {
                int lanes = is256 ? 2 : 1;
                for (int l = 0; l < lanes; l++) {
                    dst.u64[l * 2]     = src1.u64[l * 2];
                    dst.u64[l * 2 + 1] = src2.u64[l * 2];
                }
                break;
            }
            case ZYDIS_MNEMONIC_VPUNPCKHQDQ: {
                int lanes = is256 ? 2 : 1;
                for (int l = 0; l < lanes; l++) {
                    dst.u64[l * 2]     = src1.u64[l * 2 + 1];
                    dst.u64[l * 2 + 1] = src2.u64[l * 2 + 1];
                }
                break;
            }
            case ZYDIS_MNEMONIC_VPACKSSDW: {
                auto ClampI16 = [](int32_t v) -> uint16_t {
                    return (uint16_t)(v > 32767 ? 32767 : (v < -32768 ? -32768 : v));
                };
                int lanes = is256 ? 2 : 1;
                for (int l = 0; l < lanes; l++) {
                    for (int i = 0; i < 4; i++) {
                        dst.u16[l * 8 + i]     = ClampI16(src1.i32[l * 4 + i]);
                        dst.u16[l * 8 + 4 + i] = ClampI16(src2.i32[l * 4 + i]);
                    }
                }
                break;
            }
            case ZYDIS_MNEMONIC_VPACKUSDW: {
                auto ClampU16 = [](int32_t v) -> uint16_t {
                    return (uint16_t)(v > 65535 ? 65535 : (v < 0 ? 0 : v));
                };
                int lanes = is256 ? 2 : 1;
                for (int l = 0; l < lanes; l++) {
                    for (int i = 0; i < 4; i++) {
                        dst.u16[l * 8 + i]     = ClampU16(src1.i32[l * 4 + i]);
                        dst.u16[l * 8 + 4 + i] = ClampU16(src2.i32[l * 4 + i]);
                    }
                }
                break;
            }
            case ZYDIS_MNEMONIC_VPACKSSWB: {
                auto ClampI8 = [](int16_t v) -> uint8_t {
                    return (uint8_t)(v > 127 ? 127 : (v < -128 ? -128 : v));
                };
                int lanes = is256 ? 2 : 1;
                for (int l = 0; l < lanes; l++) {
                    for (int i = 0; i < 8; i++) {
                        dst.u8[l * 16 + i]     = ClampI8((int16_t)src1.u16[l * 8 + i]);
                        dst.u8[l * 16 + 8 + i] = ClampI8((int16_t)src2.u16[l * 8 + i]);
                    }
                }
                break;
            }
            case ZYDIS_MNEMONIC_VPACKUSWB: {
                auto ClampU8 = [](int16_t v) -> uint8_t {
                    return (uint8_t)(v > 255 ? 255 : (v < 0 ? 0 : v));
                };
                int lanes = is256 ? 2 : 1;
                for (int l = 0; l < lanes; l++) {
                    for (int i = 0; i < 8; i++) {
                        dst.u8[l * 16 + i]     = ClampU8((int16_t)src1.u16[l * 8 + i]);
                        dst.u8[l * 16 + 8 + i] = ClampU8((int16_t)src2.u16[l * 8 + i]);
                    }
                }
                break;
            }
            case ZYDIS_MNEMONIC_VPERM2I128: {
                uint8_t imm = (uint8_t)operands[3].imm.value.u;
                auto SelectLane = [&](uint8_t sel) -> __m128 {
                    if (sel & 0x08) return _mm_setzero_ps();
                    switch (sel & 0x03) {
                        case 0: return src1.xmm[0];
                        case 1: return src1.xmm[1];
                        case 2: return src2.xmm[0];
                        case 3: return src2.xmm[1];
                    }
                    return _mm_setzero_ps();
                };
                dst.xmm[0] = SelectLane(imm & 0x0F);
                dst.xmm[1] = SelectLane((imm >> 4) & 0x0F);
                break;
            }
            case ZYDIS_MNEMONIC_VPSRLD: {
                uint64_t shift = GetShiftCount();
                int count = is256 ? 8 : 4;
                for (int i = 0; i < count; i++) {
                    dst.u32[i] = (shift >= 32) ? 0 : (src1.u32[i] >> shift);
                }
                break;
            }
            case ZYDIS_MNEMONIC_VPSLLD: {
                uint64_t shift = GetShiftCount();
                int count = is256 ? 8 : 4;
                for (int i = 0; i < count; i++) {
                    dst.u32[i] = (shift >= 32) ? 0 : (src1.u32[i] << shift);
                }
                break;
            }
            case ZYDIS_MNEMONIC_VPSRAD: {
                uint64_t shift = GetShiftCount();
                int count = is256 ? 8 : 4;
                for (int i = 0; i < count; i++) {
                    dst.i32[i] = (shift >= 32) ? (src1.i32[i] < 0 ? -1 : 0) : (src1.i32[i] >> shift);
                }
                break;
            }
            case ZYDIS_MNEMONIC_VPSRLQ: {
                uint64_t shift = GetShiftCount();
                int count = is256 ? 4 : 2;
                for (int i = 0; i < count; i++) {
                    dst.u64[i] = (shift >= 64) ? 0 : (src1.u64[i] >> shift);
                }
                break;
            }
            case ZYDIS_MNEMONIC_VPSLLQ: {
                uint64_t shift = GetShiftCount();
                int count = is256 ? 4 : 2;
                for (int i = 0; i < count; i++) {
                    dst.u64[i] = (shift >= 64) ? 0 : (src1.u64[i] << shift);
                }
                break;
            }
            case ZYDIS_MNEMONIC_VPSRLW: {
                uint64_t shift = GetShiftCount();
                int count = is256 ? 16 : 8;
                for (int i = 0; i < count; i++) {
                    dst.u16[i] = (shift >= 16) ? 0 : (src1.u16[i] >> shift);
                }
                break;
            }
            case ZYDIS_MNEMONIC_VPSLLW: {
                uint64_t shift = GetShiftCount();
                int count = is256 ? 16 : 8;
                for (int i = 0; i < count; i++) {
                    dst.u16[i] = (shift >= 16) ? 0 : (src1.u16[i] << shift);
                }
                break;
            }
            case ZYDIS_MNEMONIC_VPSRLVD: {
                int count = is256 ? 8 : 4;
                for (int i = 0; i < count; i++) {
                    uint32_t shift = src2.u32[i];
                    dst.u32[i] = (shift >= 32) ? 0 : (src1.u32[i] >> shift);
                }
                break;
            }
            case ZYDIS_MNEMONIC_VPSLLVD: {
                int count = is256 ? 8 : 4;
                for (int i = 0; i < count; i++) {
                    uint32_t shift = src2.u32[i];
                    dst.u32[i] = (shift >= 32) ? 0 : (src1.u32[i] << shift);
                }
                break;
            }
            case ZYDIS_MNEMONIC_VPSRAVD: {
                int count = is256 ? 8 : 4;
                for (int i = 0; i < count; i++) {
                    uint32_t shift = src2.u32[i];
                    dst.i32[i] = (shift >= 32) ? (src1.i32[i] < 0 ? -1 : 0) : (src1.i32[i] >> shift);
                }
                break;
            }
            default: break;
        }

        WriteYMM(pEx->ContextRecord, dstIdx, dst, is256);
        handled = true;
    }

    // 3b. AVX2 Cross-Domain (GPR destination / memory lane extract)
    if (!handled && ins.mnemonic == ZYDIS_MNEMONIC_VPMOVMSKB) {
        bool srcIs256 = (operands[1].size == 256);
        YMMReg src = ReadYMM(pEx->ContextRecord, GetVecRegIdx(operands[1].reg.value));
        uint32_t mask = 0;
        int count = srcIs256 ? 32 : 16;
        for (int i = 0; i < count; i++) {
            if (src.u8[i] & 0x80) mask |= (1U << i);
        }
        SetGprValueWidth(pEx->ContextRecord, operands[0].reg.value, mask, 32);
        handled = true;
    }

    // Masked move operations (VMASKMOVPS, VMASKMOVPD, VPMASKMOVD, VPMASKMOVQ)
    if (!handled && (ins.mnemonic == ZYDIS_MNEMONIC_VMASKMOVPS ||
                     ins.mnemonic == ZYDIS_MNEMONIC_VMASKMOVPD ||
                     ins.mnemonic == ZYDIS_MNEMONIC_VPMASKMOVD ||
                     ins.mnemonic == ZYDIS_MNEMONIC_VPMASKMOVQ)) {
        if (EmulateMaskedMove(pEx->ContextRecord, ins, operands)) {
            handled = true;
        }
    }

    // AVX2 VSIB Gather instructions (VGATHER* / VPGATHER*)
    if (!handled && (ins.mnemonic == ZYDIS_MNEMONIC_VGATHERDPS ||
                     ins.mnemonic == ZYDIS_MNEMONIC_VGATHERDPD ||
                     ins.mnemonic == ZYDIS_MNEMONIC_VGATHERQPS ||
                     ins.mnemonic == ZYDIS_MNEMONIC_VGATHERQPD ||
                     ins.mnemonic == ZYDIS_MNEMONIC_VPGATHERDD ||
                     ins.mnemonic == ZYDIS_MNEMONIC_VPGATHERDQ ||
                     ins.mnemonic == ZYDIS_MNEMONIC_VPGATHERQD ||
                     ins.mnemonic == ZYDIS_MNEMONIC_VPGATHERQQ)) {
        int dstIdx = GetVecRegIdx(operands[0].reg.value);
        int idxIdx = GetVecRegIdx(operands[1].mem.index);
        int maskIdx = GetVecRegIdx(operands[2].reg.value);

        if (dstIdx >= 0 && idxIdx >= 0 && maskIdx >= 0 && operands[1].type == ZYDIS_OPERAND_TYPE_MEMORY) {
            bool dstIs256 = (operands[0].size == 256);
            bool maskIs256 = (operands[2].size == 256);
            bool idxIs256 = (operands[1].mem.index >= ZYDIS_REGISTER_YMM0 && operands[1].mem.index <= ZYDIS_REGISTER_YMM15);

            YMMReg dst = ReadYMM(pEx->ContextRecord, dstIdx);
            YMMReg idxReg = ReadYMM(pEx->ContextRecord, idxIdx);
            YMMReg mask = ReadYMM(pEx->ContextRecord, maskIdx);

            uint64_t baseAddr = 0;
            if (operands[1].mem.base != ZYDIS_REGISTER_NONE) {
                baseAddr = GetGpr64Value(pEx->ContextRecord, operands[1].mem.base);
            }
            uint64_t scale = operands[1].mem.scale ? operands[1].mem.scale : 1;
            int64_t disp = operands[1].mem.disp.value;

            bool is64Elem = (ins.mnemonic == ZYDIS_MNEMONIC_VGATHERDPD ||
                             ins.mnemonic == ZYDIS_MNEMONIC_VGATHERQPD ||
                             ins.mnemonic == ZYDIS_MNEMONIC_VPGATHERDQ ||
                             ins.mnemonic == ZYDIS_MNEMONIC_VPGATHERQQ);
            bool is64Idx = (ins.mnemonic == ZYDIS_MNEMONIC_VGATHERQPS ||
                            ins.mnemonic == ZYDIS_MNEMONIC_VGATHERQPD ||
                            ins.mnemonic == ZYDIS_MNEMONIC_VPGATHERQD ||
                            ins.mnemonic == ZYDIS_MNEMONIC_VPGATHERQQ);

            if (is64Elem) {
                int count = dstIs256 ? 4 : 2;
                for (int i = 0; i < count; i++) {
                    if (mask.u64[i] & 0x8000000000000000ULL) {
                        int64_t offsetIdx = is64Idx ? idxReg.i64[i] : (int64_t)idxReg.i32[i];
                        uint8_t* addr = reinterpret_cast<uint8_t*>(baseAddr + static_cast<uint64_t>(offsetIdx * (int64_t)scale) + disp);
                        std::memcpy(&dst.u64[i], addr, 8);
                    }
                }
            } else {
                int count = is64Idx ? (idxIs256 ? 4 : 2) : (dstIs256 ? 8 : 4);
                for (int i = 0; i < count; i++) {
                    if (mask.u32[i] & 0x80000000U) {
                        int64_t offsetIdx = is64Idx ? idxReg.i64[i] : (int64_t)idxReg.i32[i];
                        uint8_t* addr = reinterpret_cast<uint8_t*>(baseAddr + static_cast<uint64_t>(offsetIdx * (int64_t)scale) + disp);
                        std::memcpy(&dst.u32[i], addr, 4);
                    }
                }
                if (is64Idx && !idxIs256) {
                    dst.u32[2] = 0;
                    dst.u32[3] = 0;
                }
            }

            YMMReg zeroMask{};
            WriteYMM(pEx->ContextRecord, dstIdx, dst, dstIs256);
            WriteYMM(pEx->ContextRecord, maskIdx, zeroMask, maskIs256);
            handled = true;
        }
    }

    // Unified AVX2 Zero-Extension & Sign-Extension Handlers (VPMOVZX / VPMOVSX)
    if (!handled && (ins.mnemonic == ZYDIS_MNEMONIC_VPMOVZXBD ||
                     ins.mnemonic == ZYDIS_MNEMONIC_VPMOVZXBQ ||
                     ins.mnemonic == ZYDIS_MNEMONIC_VPMOVZXBW ||
                     ins.mnemonic == ZYDIS_MNEMONIC_VPMOVZXWD ||
                     ins.mnemonic == ZYDIS_MNEMONIC_VPMOVZXWQ ||
                     ins.mnemonic == ZYDIS_MNEMONIC_VPMOVZXDQ ||
                     ins.mnemonic == ZYDIS_MNEMONIC_VPMOVSXBD ||
                     ins.mnemonic == ZYDIS_MNEMONIC_VPMOVSXBQ ||
                     ins.mnemonic == ZYDIS_MNEMONIC_VPMOVSXBW ||
                     ins.mnemonic == ZYDIS_MNEMONIC_VPMOVSXWD ||
                     ins.mnemonic == ZYDIS_MNEMONIC_VPMOVSXWQ ||
                     ins.mnemonic == ZYDIS_MNEMONIC_VPMOVSXDQ)) {

        bool dstIs256 = (operands[0].size == 256);
        int dstIdx = GetVecRegIdx(operands[0].reg.value);

        if (dstIdx >= 0) {
            YMMReg src{};
            YMMReg dst{};

            size_t srcBytes = 0;
            switch (ins.mnemonic) {
                case ZYDIS_MNEMONIC_VPMOVZXBW:
                case ZYDIS_MNEMONIC_VPMOVSXBW: srcBytes = dstIs256 ? 16 : 8; break;
                case ZYDIS_MNEMONIC_VPMOVZXBD:
                case ZYDIS_MNEMONIC_VPMOVSXBD: srcBytes = dstIs256 ? 8  : 4; break;
                case ZYDIS_MNEMONIC_VPMOVZXBQ:
                case ZYDIS_MNEMONIC_VPMOVSXBQ: srcBytes = dstIs256 ? 4  : 2; break;
                case ZYDIS_MNEMONIC_VPMOVZXWD:
                case ZYDIS_MNEMONIC_VPMOVSXWD: srcBytes = dstIs256 ? 16 : 8; break;
                case ZYDIS_MNEMONIC_VPMOVZXWQ:
                case ZYDIS_MNEMONIC_VPMOVSXWQ: srcBytes = dstIs256 ? 8  : 4; break;
                case ZYDIS_MNEMONIC_VPMOVZXDQ:
                case ZYDIS_MNEMONIC_VPMOVSXDQ: srcBytes = dstIs256 ? 16 : 8; break;
                default: break;
            }

            if (operands[1].type == ZYDIS_OPERAND_TYPE_MEMORY) {
                uint8_t* addr = ResolveAddress(pEx->ContextRecord, &operands[1].mem, ins.length);
                std::memcpy(&src, addr, srcBytes);
            } else if (operands[1].type == ZYDIS_OPERAND_TYPE_REGISTER) {
                int srcIdx = GetVecRegIdx(operands[1].reg.value);
                if (srcIdx >= 0) src = ReadYMM(pEx->ContextRecord, srcIdx);
                else return EXCEPTION_CONTINUE_SEARCH;
            } else {
                return EXCEPTION_CONTINUE_SEARCH;
            }

            switch (ins.mnemonic) {
                case ZYDIS_MNEMONIC_VPMOVZXBW: {
                    int count = dstIs256 ? 16 : 8;
                    for (int i = 0; i < count; i++) dst.u16[i] = (uint16_t)src.u8[i];
                    break;
                }
                case ZYDIS_MNEMONIC_VPMOVSXBW: {
                    int count = dstIs256 ? 16 : 8;
                    for (int i = 0; i < count; i++) dst.u16[i] = (uint16_t)(int16_t)(int8_t)src.u8[i];
                    break;
                }
                case ZYDIS_MNEMONIC_VPMOVZXBD: {
                    int count = dstIs256 ? 8 : 4;
                    for (int i = 0; i < count; i++) dst.u32[i] = (uint32_t)src.u8[i];
                    break;
                }
                case ZYDIS_MNEMONIC_VPMOVSXBD: {
                    int count = dstIs256 ? 8 : 4;
                    for (int i = 0; i < count; i++) dst.i32[i] = (int32_t)(int8_t)src.u8[i];
                    break;
                }
                case ZYDIS_MNEMONIC_VPMOVZXBQ: {
                    int count = dstIs256 ? 4 : 2;
                    for (int i = 0; i < count; i++) dst.u64[i] = (uint64_t)src.u8[i];
                    break;
                }
                case ZYDIS_MNEMONIC_VPMOVSXBQ: {
                    int count = dstIs256 ? 4 : 2;
                    for (int i = 0; i < count; i++) dst.i64[i] = (int64_t)(int8_t)src.u8[i];
                    break;
                }
                case ZYDIS_MNEMONIC_VPMOVZXWD: {
                    int count = dstIs256 ? 8 : 4;
                    for (int i = 0; i < count; i++) dst.u32[i] = (uint32_t)src.u16[i];
                    break;
                }
                case ZYDIS_MNEMONIC_VPMOVSXWD: {
                    int count = dstIs256 ? 8 : 4;
                    for (int i = 0; i < count; i++) dst.i32[i] = (int32_t)(int16_t)src.u16[i];
                    break;
                }
                case ZYDIS_MNEMONIC_VPMOVZXWQ: {
                    int count = dstIs256 ? 4 : 2;
                    for (int i = 0; i < count; i++) dst.u64[i] = (uint64_t)src.u16[i];
                    break;
                }
                case ZYDIS_MNEMONIC_VPMOVSXWQ: {
                    int count = dstIs256 ? 4 : 2;
                    for (int i = 0; i < count; i++) dst.i64[i] = (int64_t)(int16_t)src.u16[i];
                    break;
                }
                case ZYDIS_MNEMONIC_VPMOVZXDQ: {
                    int count = dstIs256 ? 4 : 2;
                    for (int i = 0; i < count; i++) dst.u64[i] = (uint64_t)src.u32[i];
                    break;
                }
                case ZYDIS_MNEMONIC_VPMOVSXDQ: {
                    int count = dstIs256 ? 4 : 2;
                    for (int i = 0; i < count; i++) dst.i64[i] = (int64_t)src.i32[i];
                    break;
                }
                default: break;
            }

            WriteYMM(pEx->ContextRecord, dstIdx, dst, dstIs256);
            handled = true;
        }
    }

    if (!handled && (ins.mnemonic == ZYDIS_MNEMONIC_VEXTRACTI128 || ins.mnemonic == ZYDIS_MNEMONIC_VEXTRACTF128)) {
        YMMReg src = ReadYMM(pEx->ContextRecord, GetVecRegIdx(operands[1].reg.value));
        uint8_t sel = (uint8_t)operands[2].imm.value.u & 1;
        if (operands[0].type == ZYDIS_OPERAND_TYPE_MEMORY) {
            uint8_t* addr = ResolveAddress(pEx->ContextRecord, &operands[0].mem, ins.length);
            std::memcpy(addr, &src.xmm[sel], 16);
        } else {
            YMMReg dst{};
            dst.xmm[0] = src.xmm[sel];
            WriteYMM(pEx->ContextRecord, GetVecRegIdx(operands[0].reg.value), dst, false);
        }
        handled = true;
    }

    // 4. Try BMI1 / BMI2 Instructions & MOVBE
    if (!handled && (ins.mnemonic == ZYDIS_MNEMONIC_SHRX   ||
                     ins.mnemonic == ZYDIS_MNEMONIC_SHLX   ||
                     ins.mnemonic == ZYDIS_MNEMONIC_SARX   ||
                     ins.mnemonic == ZYDIS_MNEMONIC_RORX   ||
                     ins.mnemonic == ZYDIS_MNEMONIC_MULX   ||
                     ins.mnemonic == ZYDIS_MNEMONIC_PEXT   ||
                     ins.mnemonic == ZYDIS_MNEMONIC_PDEP   ||
                     ins.mnemonic == ZYDIS_MNEMONIC_ANDN   ||
                     ins.mnemonic == ZYDIS_MNEMONIC_BZHI   ||
                     ins.mnemonic == ZYDIS_MNEMONIC_TZCNT  ||
                     ins.mnemonic == ZYDIS_MNEMONIC_LZCNT  ||
                     ins.mnemonic == ZYDIS_MNEMONIC_BLSI   ||
                     ins.mnemonic == ZYDIS_MNEMONIC_BLSMSK ||
                     ins.mnemonic == ZYDIS_MNEMONIC_BLSR   ||
                     ins.mnemonic == ZYDIS_MNEMONIC_MOVBE)) {

        // Explicitly determine width from operand size (16, 32, or 64 bits)
        uint16_t width = operands[0].size;
        if (width == 0) {
            width = operands[1].size;
        }
        if (width == 0) {
            width = ins.operand_width;
        }

        auto GetOpVal = [&](const ZydisDecodedOperand& op) -> uint64_t {
            if (op.type == ZYDIS_OPERAND_TYPE_MEMORY) {
                uint8_t* addr = ResolveAddress(pEx->ContextRecord, &op.mem, ins.length);
                if (width == 64) return *(uint64_t*)addr;
                if (width == 32) return *(uint32_t*)addr;
                if (width == 16) return *(uint16_t*)addr;
                return *addr;
            }
            if (width == 64) {
                return GetGpr64Value(pEx->ContextRecord, op.reg.value);
            } else if (width == 32) {
                return (uint32_t)GetGprValue(pEx->ContextRecord, op.reg.value);
            } else {
                return (uint16_t)GetGprValue(pEx->ContextRecord, op.reg.value);
            }
        };

        auto Swap64 = [](uint64_t v) -> uint64_t {
#if defined(_MSC_VER)
            return _byteswap_uint64(v);
#else
            return __builtin_bswap64(v);
#endif
        };

        auto Swap32 = [](uint32_t v) -> uint32_t {
#if defined(_MSC_VER)
            return _byteswap_ulong(v);
#else
            return __builtin_bswap32(v);
#endif
        };

        auto Swap16 = [](uint16_t v) -> uint16_t {
#if defined(_MSC_VER)
            return _byteswap_ushort(v);
#else
            return __builtin_bswap16(v);
#endif
        };

        if (ins.mnemonic == ZYDIS_MNEMONIC_MULX) {
            // mulx dst_hi, dst_lo, src (implicit: RDX/EDX)
            // Write dst_lo FIRST, dst_hi SECOND so when dst_hi == dst_lo, hi wins (Intel SDM)
            uint64_t src = GetOpVal(operands[2]);
            if (width == 64) {
                uint64_t rdx = pEx->ContextRecord->Rdx;
                unsigned __int128 product = (unsigned __int128)rdx * (unsigned __int128)src;
                uint64_t hi = (uint64_t)(product >> 64);
                uint64_t lo = (uint64_t)product;
                SetGprValueWidth(pEx->ContextRecord, operands[1].reg.value, lo, 64);
                SetGprValueWidth(pEx->ContextRecord, operands[0].reg.value, hi, 64);
            } else {
                uint32_t edx = (uint32_t)pEx->ContextRecord->Rdx;
                uint64_t product = (uint64_t)edx * (uint64_t)(uint32_t)src;
                uint32_t hi = (uint32_t)(product >> 32);
                uint32_t lo = (uint32_t)product;
                SetGprValueWidth(pEx->ContextRecord, operands[1].reg.value, lo, 32);
                SetGprValueWidth(pEx->ContextRecord, operands[0].reg.value, hi, 32);
            }
            handled = true;
        }
        else if (ins.mnemonic == ZYDIS_MNEMONIC_SHRX) {
            uint64_t src   = GetOpVal(operands[1]);
            uint64_t count = GetGpr64Value(pEx->ContextRecord, operands[2].reg.value);
            uint64_t res   = (width == 64) ? (src >> (count & 63))
                                           : ((uint32_t)src >> (count & 31));
            SetGprValueWidth(pEx->ContextRecord, operands[0].reg.value, res, width);
            handled = true;
        }
        else if (ins.mnemonic == ZYDIS_MNEMONIC_SHLX) {
            uint64_t src   = GetOpVal(operands[1]);
            uint64_t count = GetGpr64Value(pEx->ContextRecord, operands[2].reg.value);
            uint64_t res   = (width == 64) ? (src << (count & 63))
                                           : ((uint32_t)src << (count & 31));
            SetGprValueWidth(pEx->ContextRecord, operands[0].reg.value, res, width);
            handled = true;
        }
        else if (ins.mnemonic == ZYDIS_MNEMONIC_SARX) {
            uint64_t src   = GetOpVal(operands[1]);
            uint64_t count = GetGpr64Value(pEx->ContextRecord, operands[2].reg.value);
            uint64_t res   = (width == 64) ? (uint64_t)((int64_t)src >> (count & 63))
                                           : (uint32_t)((int32_t)(uint32_t)src >> (count & 31));
            SetGprValueWidth(pEx->ContextRecord, operands[0].reg.value, res, width);
            handled = true;
        }
        else if (ins.mnemonic == ZYDIS_MNEMONIC_RORX) {
            uint64_t src   = GetOpVal(operands[1]);
            uint8_t shift  = (uint8_t)operands[2].imm.value.u;
            uint64_t res   = (width == 64) ? _rotr64(src, shift & 63)
                                           : _rotr((uint32_t)src, shift & 31);
            SetGprValueWidth(pEx->ContextRecord, operands[0].reg.value, res, width);
            handled = true;
        }
        else if (ins.mnemonic == ZYDIS_MNEMONIC_PEXT) {
            uint64_t src  = GetOpVal(operands[1]);
            uint64_t mask = GetOpVal(operands[2]);
            uint64_t res  = EmulatePext(src, mask);
            SetGprValueWidth(pEx->ContextRecord, operands[0].reg.value, res, width);
            handled = true;
        }
        else if (ins.mnemonic == ZYDIS_MNEMONIC_PDEP) {
            uint64_t src  = GetOpVal(operands[1]);
            uint64_t mask = GetOpVal(operands[2]);
            uint64_t res  = EmulatePdep(src, mask);
            SetGprValueWidth(pEx->ContextRecord, operands[0].reg.value, res, width);
            handled = true;
        }
        else if (ins.mnemonic == ZYDIS_MNEMONIC_ANDN) {
            uint64_t s1  = GetOpVal(operands[1]);
            uint64_t s2  = GetOpVal(operands[2]);
            uint64_t res = (~s1) & s2;
            SetGprValueWidth(pEx->ContextRecord, operands[0].reg.value, res, width);

            // Intel SDM: OF=0, CF=0, ZF=(res==0), SF=(sign bit)
            pEx->ContextRecord->EFlags &= ~(EFLAGS_CF | EFLAGS_OF | EFLAGS_ZF | EFLAGS_SF);
            if (res == 0) {
                pEx->ContextRecord->EFlags |= EFLAGS_ZF;
            }
            if ((width == 64 && (int64_t)res < 0) || (width == 32 && (int32_t)res < 0)) {
                pEx->ContextRecord->EFlags |= EFLAGS_SF;
            }

            handled = true;
        }
        else if (ins.mnemonic == ZYDIS_MNEMONIC_TZCNT) {
            uint64_t val = GetOpVal(operands[1]);
            unsigned long idx = 0;
            uint64_t res = 0;

            pEx->ContextRecord->EFlags &= ~(EFLAGS_CF | EFLAGS_ZF | EFLAGS_OF | EFLAGS_SF | EFLAGS_AF | EFLAGS_PF);
            if (val == 0) {
                res = width;
                pEx->ContextRecord->EFlags |= EFLAGS_CF;
            } else {
                if (width == 64) {
                    res = _BitScanForward64(&idx, val) ? idx : 64;
                } else if (width == 32) {
                    res = _BitScanForward(&idx, (uint32_t)val) ? idx : 32;
                } else {
                    res = _BitScanForward(&idx, (uint32_t)(uint16_t)val) ? idx : 16;
                }
            }
            if (res == 0) {
                pEx->ContextRecord->EFlags |= EFLAGS_ZF;
            }
            SetGprValueWidth(pEx->ContextRecord, operands[0].reg.value, res, width);
            handled = true;
        }
        else if (ins.mnemonic == ZYDIS_MNEMONIC_LZCNT) {
            uint64_t val = GetOpVal(operands[1]);
            unsigned long idx = 0;
            uint64_t res = 0;

            pEx->ContextRecord->EFlags &= ~(EFLAGS_CF | EFLAGS_ZF | EFLAGS_OF | EFLAGS_SF | EFLAGS_AF | EFLAGS_PF);
            if (val == 0) {
                res = width;
                pEx->ContextRecord->EFlags |= EFLAGS_CF;
            } else {
                if (width == 64) {
                    res = _BitScanReverse64(&idx, val) ? (63 - idx) : 64;
                } else if (width == 32) {
                    res = _BitScanReverse(&idx, (uint32_t)val) ? (31 - idx) : 32;
                } else {
                    res = _BitScanReverse(&idx, (uint32_t)(uint16_t)val) ? (15 - idx) : 16;
                }
            }
            if (res == 0) {
                pEx->ContextRecord->EFlags |= EFLAGS_ZF;
            }
            SetGprValueWidth(pEx->ContextRecord, operands[0].reg.value, res, width);
            handled = true;
        }
        else if (ins.mnemonic == ZYDIS_MNEMONIC_BLSI) {
            uint64_t src = GetOpVal(operands[1]);
            uint64_t res = (-src) & src;
            SetGprValueWidth(pEx->ContextRecord, operands[0].reg.value, res, width);

            pEx->ContextRecord->EFlags &= ~(EFLAGS_CF | EFLAGS_OF | EFLAGS_ZF | EFLAGS_SF);
            if (src != 0) pEx->ContextRecord->EFlags |= EFLAGS_CF;
            if (res == 0) pEx->ContextRecord->EFlags |= EFLAGS_ZF;
            if ((width == 64 && (int64_t)res < 0) || (width == 32 && (int32_t)res < 0)) pEx->ContextRecord->EFlags |= EFLAGS_SF;
            handled = true;
        }
        else if (ins.mnemonic == ZYDIS_MNEMONIC_BLSMSK) {
            uint64_t src = GetOpVal(operands[1]);
            uint64_t res = (src - 1) ^ src;
            SetGprValueWidth(pEx->ContextRecord, operands[0].reg.value, res, width);

            pEx->ContextRecord->EFlags &= ~(EFLAGS_CF | EFLAGS_OF | EFLAGS_ZF | EFLAGS_SF);
            if (src == 0) pEx->ContextRecord->EFlags |= EFLAGS_CF;
            if ((width == 64 && (int64_t)res < 0) || (width == 32 && (int32_t)res < 0)) pEx->ContextRecord->EFlags |= EFLAGS_SF;
            handled = true;
        }
        else if (ins.mnemonic == ZYDIS_MNEMONIC_BLSR) {
            uint64_t src = GetOpVal(operands[1]);
            uint64_t res = (src - 1) & src;
            SetGprValueWidth(pEx->ContextRecord, operands[0].reg.value, res, width);

            pEx->ContextRecord->EFlags &= ~(EFLAGS_CF | EFLAGS_OF | EFLAGS_ZF | EFLAGS_SF);
            if (src == 0) pEx->ContextRecord->EFlags |= EFLAGS_CF;
            if (res == 0) pEx->ContextRecord->EFlags |= EFLAGS_ZF;
            if ((width == 64 && (int64_t)res < 0) || (width == 32 && (int32_t)res < 0)) pEx->ContextRecord->EFlags |= EFLAGS_SF;
            handled = true;
        }
        else if (ins.mnemonic == ZYDIS_MNEMONIC_BZHI) {
            uint64_t src   = GetOpVal(operands[1]);
            uint8_t index  = (uint8_t)(GetGpr64Value(pEx->ContextRecord, operands[2].reg.value) & 0xFF);
            uint64_t res   = (index < width) ? (src & ((1ULL << index) - 1)) : src;
            SetGprValueWidth(pEx->ContextRecord, operands[0].reg.value, res, width);

            pEx->ContextRecord->EFlags &= ~(EFLAGS_CF | EFLAGS_OF | EFLAGS_ZF | EFLAGS_SF);
            if (index >= width) pEx->ContextRecord->EFlags |= EFLAGS_CF;
            if (res == 0) pEx->ContextRecord->EFlags |= EFLAGS_ZF;
            if ((width == 64 && (int64_t)res < 0) || (width == 32 && (int32_t)res < 0)) pEx->ContextRecord->EFlags |= EFLAGS_SF;
            handled = true;
        }
        else if (ins.mnemonic == ZYDIS_MNEMONIC_MOVBE) {
            if (operands[0].type == ZYDIS_OPERAND_TYPE_MEMORY) {
                // Store: movbe [mem], reg (width is determined by operands[1].size)
                uint16_t storeWidth = operands[1].size ? operands[1].size : width;
                uint8_t* addr = ResolveAddress(pEx->ContextRecord, &operands[0].mem, ins.length);
                uint64_t regVal = (storeWidth == 64) ? GetGpr64Value(pEx->ContextRecord, operands[1].reg.value)
                                                     : GetGprValue(pEx->ContextRecord, operands[1].reg.value);
                if (storeWidth == 64) {
                    *(uint64_t*)addr = Swap64(regVal);
                } else if (storeWidth == 32) {
                    *(uint32_t*)addr = Swap32((uint32_t)regVal);
                } else if (storeWidth == 16) {
                    *(uint16_t*)addr = Swap16((uint16_t)regVal);
                }
            } else {
                // Load: movbe reg, [mem] (width is determined by operands[0].size)
                uint16_t loadWidth = operands[0].size ? operands[0].size : width;
                uint8_t* addr = ResolveAddress(pEx->ContextRecord, &operands[1].mem, ins.length);
                uint64_t res = 0;
                if (loadWidth == 64) {
                    res = Swap64(*(uint64_t*)addr);
                } else if (loadWidth == 32) {
                    res = (uint64_t)Swap32(*(uint32_t*)addr); // Zero-extended to 64 bits
                } else if (loadWidth == 16) {
                    res = (uint64_t)Swap16(*(uint16_t*)addr);
                }
                SetGprValueWidth(pEx->ContextRecord, operands[0].reg.value, res, loadWidth);
            }
            handled = true;
        }
    }

    if (handled) {
        RecordTrace(tracePre, pEx->ContextRecord, true);
        Profiler::Instance().RecordHit((uintptr_t)rip, ZydisMnemonicGetString(ins.mnemonic), ins.length, insBytes, true);
        pEx->ContextRecord->Rip += ins.length;
        return EXCEPTION_CONTINUE_EXECUTION;
    }

    // Unhandled instruction - record in Profiler/CSV and write crash summary before failing
    RecordTrace(tracePre, pEx->ContextRecord, false);
    Profiler::Instance().RecordHit((uintptr_t)rip, ZydisMnemonicGetString(ins.mnemonic), ins.length, insBytes, false);
    Profiler::Instance().DumpReport();

    static std::atomic_flag loggedUdCrash = ATOMIC_FLAG_INIT;
    if (!loggedUdCrash.test_and_set(std::memory_order_acq_rel)) {
        std::ofstream f("avx2_crash.txt");
        char insText[256] = {0};
        ZydisFormatter formatter;
        ZydisFormatterInit(&formatter, ZYDIS_FORMATTER_STYLE_INTEL);
        ZydisFormatterFormatInstruction(&formatter, &ins, operands, ins.operand_count_visible, insText, sizeof(insText), (uintptr_t)rip, ZYAN_NULL);

        WriteCrashSummary(f, pEx, &ins, insText);
        WriteLlmPatchPack(pEx, "UNHANDLED ILLEGAL INSTRUCTION", &ins, insText);

        f << "=== UNHANDLED ILLEGAL INSTRUCTION REPORT ===\n";
        f << "ExceptionCode: 0x" << std::hex << code
          << " | TID: 0x" << GetCurrentThreadId() << "\n";
        DisassembleFunctionFromEntry(f, (uintptr_t)rip);
        f << "Faulting RIP: 0x" << (uintptr_t)rip << " (Game RVA: 0x" << ((uintptr_t)rip - g_gameBase) << ")\n";
        f << "Instruction: " << insText << "\n";
        f.flush();
        Sleep(5000);
    }

    return EXCEPTION_CONTINUE_SEARCH;
}

// Dummy export for PE import table
extern "C" __declspec(dllexport) void InitAvxFix() {}

BOOL APIENTRY DllMain(HMODULE hModule, DWORD ul_reason_for_call, LPVOID lpReserved) {
    if (ul_reason_for_call == DLL_PROCESS_ATTACH) {
        DisableThreadLibraryCalls(hModule);
        g_gameBase = (uintptr_t)GetModuleHandle(NULL);
        if (g_gameBase) {
            auto* dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(g_gameBase);
            if (dos->e_magic == IMAGE_DOS_SIGNATURE) {
                auto* nt = reinterpret_cast<const IMAGE_NT_HEADERS64*>(g_gameBase + dos->e_lfanew);
                if (nt->Signature == IMAGE_NT_SIGNATURE) {
                    g_gameImageSize = nt->OptionalHeader.SizeOfImage;
                }
            }
        }
        ZydisDecoderInit(&g_decoder, ZYDIS_MACHINE_MODE_LONG_64, ZYDIS_STACK_WIDTH_64);

        Profiler::Instance().Init(hModule, g_gameBase);
        g_fullTrace = Profiler::Instance().FullTrace();
        g_vehHandle = AddVectoredExceptionHandler(1, Avx2VehHandler);
    } 
    else if (ul_reason_for_call == DLL_PROCESS_DETACH) {
        if (g_vehHandle) {
            RemoveVectoredExceptionHandler(g_vehHandle);
        }
        Profiler::Instance().Shutdown();
    }
    return TRUE;
}