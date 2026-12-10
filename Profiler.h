// Profiler.h
#pragma once
#include <windows.h>
#include <unordered_map>
#include <vector>
#include <fstream>
#include <string>
#include <mutex>
#include <cstring>
#include <cstdio>
#include <sstream>
#include <algorithm>
#include <atomic>
#include <cstdarg>
#include <cstdint>

struct FaultSiteInfo {
    uint64_t hitCount = 0;
    uintptr_t rva = 0;
    uintptr_t va = 0;
    std::string mnemonic;
    uint8_t length = 0;
    uint8_t bytes[15] = {0};
    bool handled = false;
    bool sessionSeen = false; // true after the first hit in THIS session
    bool isExternal = false;
    std::string moduleName = "MAIN";
    std::string status = "handled";
    std::string reason;
};

class Profiler {
private:
    std::unordered_map<uintptr_t, FaultSiteInfo> m_sites;
    std::unordered_map<std::string, FaultSiteInfo> m_extSites;
    std::unordered_map<uintptr_t, std::pair<std::string, uintptr_t>> m_extResolveCache;
    std::mutex m_mutex;
    uintptr_t m_baseModule = 0;
    uint32_t m_imageSize = 0;
    char m_logDir[MAX_PATH] = {0};
    std::atomic<bool> m_dirty{false};
    std::atomic<bool> m_running{false};
    HANDLE m_flushThread = NULL;

    bool m_enableCsvLog = true;
    bool m_longTermMode = true;
    bool m_fullTrace = false;

    // Per-thread pre/post emulation state history.
    bool m_enableStateTrace = true;
    std::atomic<uint64_t> m_traceSequence{0};

    uint32_t m_flushIntervalMs = 5000;
    HANDLE m_stopEvent = NULL;         // wakes the flush thread instantly on shutdown
    std::mutex m_dumpMutex;            // never write the CSV from two threads at once

    static inline std::string Trim(const std::string& str) {
        size_t start = str.find_first_not_of(" \t\r\n");
        if (start == std::string::npos) return "";
        size_t end = str.find_last_not_of(" \t\r\n");
        return str.substr(start, end - start + 1);
    }

    static inline uint64_t ParseIntSafe(std::string str, int defaultBase = 10) {
        str = Trim(str);
        if (str.empty()) return 0;
        int base = defaultBase;
        if (str.size() > 2 && str[0] == '0' && (str[1] == 'x' || str[1] == 'X')) {
            base = 16;
        }
        try {
            return std::stoull(str, nullptr, base);
        } catch (...) {
            return 0;
        }
    }

    void DetectImageSize() {
        if (!m_baseModule) return;
        auto* dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(m_baseModule);
        if (dos->e_magic == IMAGE_DOS_SIGNATURE) {
            auto* nt = reinterpret_cast<const IMAGE_NT_HEADERS64*>(m_baseModule + dos->e_lfanew);
            if (nt->Signature == IMAGE_NT_SIGNATURE) {
                m_imageSize = nt->OptionalHeader.SizeOfImage;
            }
        }
    }

    void LoadConfig() {
        char iniPath[MAX_PATH];
        sprintf_s(iniPath, "%s\\avx2_fix.ini", m_logDir);

        if (GetFileAttributesA(iniPath) == INVALID_FILE_ATTRIBUTES) {
            std::ofstream ini(iniPath);
            ini << "[Logging]\n"
                << "; 1 = ON (Log exceptions to avx2_hotspots.csv)\n"
                << "; 0 = OFF (Disable CSV logging completely for max performance)\n"
                << "EnableCsvLog=0\n\n"
                << "; 1 = Long-term (Keep CSV and accumulate new hits to previous totals)\n"
                << "; 0 = Short-term (Delete CSV on every launch, current session only)\n"
                << "LongTermMode=1\n\n"
                << "; 1 = Keep a bounded per-thread pre/post GPR history of emulated instructions\n"
                << "; 0 = Disable the additional state history\n"
                << "StateTrace=1\n\n"
                << "; 1 = Also capture XMM/MXCSR before and after emulation (more overhead)\n"
                << "; 0 = Capture GPRs and RFLAGS only\n"
                << "FullTrace=1\n\n"
                << "; How often (milliseconds) the background thread rewrites avx2_hotspots.csv.\n"
                << "; Higher = less overhead. Minimum 250. 0 = only at game exit / crash / first unhandled instruction.\n"
                << "FlushIntervalMs=30000\n";
            ini.flush();
        }

        m_enableCsvLog = GetPrivateProfileIntA("Logging", "EnableCsvLog", 1, iniPath) != 0;
        m_longTermMode = GetPrivateProfileIntA("Logging", "LongTermMode", 1, iniPath) != 0;
        m_fullTrace = GetPrivateProfileIntA("Logging", "FullTrace", 0, iniPath) != 0;
        m_enableStateTrace = GetPrivateProfileIntA("Logging", "StateTrace", 1, iniPath) != 0;
        {
            int iv = (int)GetPrivateProfileIntA("Logging", "FlushIntervalMs", 5000, iniPath);
            m_flushIntervalMs = (iv <= 0) ? 0u
                              : (uint32_t)(std::min)((std::max)(iv, 250), 3600000);
        }
    }

    static inline std::string MakeExtKey(const std::string& mod, uintptr_t rva) {
        std::string lower = mod;
        std::transform(lower.begin(), lower.end(), lower.begin(), ::tolower);
        char buf[32];
        std::snprintf(buf, sizeof(buf), "|0x%llX", (unsigned long long)rva);
        return lower + buf;
    }

    static inline void ResolveExternalModule(uintptr_t rip, std::string& outMod, uintptr_t& outRva) {
        HMODULE hMod = NULL;
        if (GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                               GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                               reinterpret_cast<LPCSTR>(rip), &hMod) && hMod) {
            char path[MAX_PATH] = {0};
            if (GetModuleFileNameA(hMod, path, MAX_PATH) > 0) {
                const char* slash = strrchr(path, '\\');
                if (!slash) slash = strrchr(path, '/');
                outMod = slash ? (slash + 1) : path;
            } else {
                outMod = "UNKNOWN_EXTERNAL";
            }
            outRva = rip - reinterpret_cast<uintptr_t>(hMod);
        } else {
            outMod = "UNKNOWN_EXTERNAL";
            outRva = rip;
        }
    }

    void LoadExistingCsv(const char* csvPath) {
        std::ifstream csv(csvPath);
        if (!csv.is_open()) return;

        std::string headerLine;
        if (!std::getline(csv, headerLine)) return;

        // Detect column order (supports both new HitCount-first and legacy RVA-first CSVs)
        std::vector<std::string> headers;
        {
            std::stringstream hs(headerLine);
            std::string col;
            while (std::getline(hs, col, ',')) {
                headers.push_back(Trim(col));
            }
        }
        bool newFormat = (!headers.empty() && headers[0] == "HitCount");

        std::string line;
        while (std::getline(csv, line)) {
            line = Trim(line);
            if (line.empty()) continue;

            std::vector<std::string> cols;
            {
                std::stringstream ss(line);
                std::string col;
                while (std::getline(ss, col, ',')) {
                    cols.push_back(Trim(col));
                }
            }
            if (cols.size() < 7) continue;

            std::string colHits, colRva, colVa, colHandled, colMnem, colLen, colBytes;
            std::string colModule = "MAIN", colStatus, colReason;

            if (newFormat) {
                colHits    = cols[0];
                colRva     = cols[1];
                colVa      = cols[2];
                colHandled = cols[3];
                colMnem    = cols[4];
                colLen     = cols[5];
                colBytes   = cols[6];
                if (cols.size() > 7 && !cols[7].empty()) colModule = cols[7];
                if (cols.size() > 8) colStatus = cols[8];
                if (cols.size() > 9) colReason = cols[9];
            } else {
                colRva     = cols[0];
                colVa      = cols[1];
                colHits    = cols[2];
                colHandled = cols[3];
                colMnem    = cols[4];
                colLen     = cols[5];
                colBytes   = cols[6];
                if (cols.size() > 7 && !cols[7].empty()) colModule = cols[7];
                if (cols.size() > 8) colStatus = cols[8];
                if (cols.size() > 9) colReason = cols[9];
            }

            if (colRva.empty() || colHits.empty()) continue;

            uintptr_t rva = ParseIntSafe(colRva, 16);
            uintptr_t va  = ParseIntSafe(colVa, 16);
            bool isExt = (colModule != "MAIN" && !colModule.empty()) ||
                         (colStatus == "need_external_patch") ||
                         (colReason == "need_external_patch");

            if (!isExt && m_imageSize > 0 && rva >= m_imageSize) {
                continue; // Ignore stale or invalid out-of-bounds main RVAs
            }

            FaultSiteInfo info;
            info.hitCount = ParseIntSafe(colHits, 10);
            info.rva = rva;
            info.va = va ? va : (m_baseModule + rva);
            info.handled = (colHandled == "YES" || colHandled == "yes" || colHandled == "1");
            info.mnemonic = colMnem;
            info.length = static_cast<uint8_t>(ParseIntSafe(colLen, 10));
            info.isExternal = isExt;
            info.moduleName = colModule;
            info.status = colStatus.empty() ? (info.handled ? "handled" : "unhandled") : colStatus;
            info.reason = colReason;

            std::stringstream bs(colBytes);
            std::string byteHex;
            int idx = 0;
            while (bs >> byteHex && idx < 15) {
                info.bytes[idx++] = static_cast<uint8_t>(ParseIntSafe(byteHex, 16));
            }

            if (isExt) {
                std::string key = MakeExtKey(info.moduleName, rva);
                auto it = m_extSites.find(key);
                if (it != m_extSites.end()) {
                    it->second.hitCount = (std::max)(it->second.hitCount, info.hitCount);
                } else {
                    m_extSites[key] = info;
                }
            } else {
                auto it = m_sites.find(rva);
                if (it != m_sites.end()) {
                    it->second.hitCount = (std::max)(it->second.hitCount, info.hitCount);
                    if (it->second.length == 0 && info.length > 0) {
                        it->second = info;
                    }
                } else {
                    m_sites[rva] = info;
                }
            }
        }
    }

    static DWORD WINAPI AutoFlushThread(LPVOID param) {
        auto* self = static_cast<Profiler*>(param);
        while (self->m_running) {
            // Returns early (WAIT_OBJECT_0) when Shutdown() signals the event.
            if (WaitForSingleObject(self->m_stopEvent, self->m_flushIntervalMs) == WAIT_OBJECT_0) break;
            if (self->m_dirty.exchange(false)) {
                self->DumpReportInternal();
            }
        }
        return 0;
    }

    void DumpReportInternal() {
        std::lock_guard<std::mutex> dumpLock(m_dumpMutex);
        char csvPath[MAX_PATH];
        char tmpPath[MAX_PATH];
        sprintf_s(csvPath, "%s\\avx2_hotspots.csv", m_logDir);
        sprintf_s(tmpPath, "%s\\avx2_hotspots.csv.tmp", m_logDir);

        // 1. Snapshot both main and external site maps under a quick lock
        std::vector<FaultSiteInfo> snapshot;
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            snapshot.reserve(m_sites.size() + m_extSites.size());
            for (const auto& kv : m_sites) {
                FaultSiteInfo item = kv.second;
                item.rva = kv.first;
                item.va = m_baseModule + kv.first;
                snapshot.push_back(std::move(item));
            }
            for (const auto& kv : m_extSites) {
                snapshot.push_back(kv.second);
            }
        }

        // 2. Deterministically sort: MAIN first by RVA, then external modules by (moduleName, RVA)
        std::sort(snapshot.begin(), snapshot.end(), [](const FaultSiteInfo& a, const FaultSiteInfo& b) {
            if (a.isExternal != b.isExternal) return !a.isExternal;
            if (a.moduleName != b.moduleName) return a.moduleName < b.moduleName;
            return a.rva < b.rva;
        });

        // 3. Write CSV with Module/Status/Reason columns
        {
            std::ofstream csv(csvPath, std::ios::trunc);
            if (csv.is_open()) {
                csv << "HitCount,RVA,VA,Handled,Mnemonic,Length,Bytes,Module,Status,Reason\n";
                for (const auto& info : snapshot) {
                    csv << std::dec << info.hitCount << ","
                        << "0x" << std::uppercase << std::hex << info.rva << ","
                        << "0x" << info.va << ","
                        << (info.handled ? "YES" : "NO") << ","
                        << info.mnemonic << ","
                        << std::dec << (int)info.length << ",";
                    for (int i = 0; i < info.length; i++) {
                        char buf[4];
                        std::snprintf(buf, sizeof(buf), "%02X%s", info.bytes[i], (i + 1 < info.length) ? " " : "");
                        csv << buf;
                    }
                    csv << "," << info.moduleName
                        << "," << info.status
                        << "," << info.reason << "\n";
                }
                csv.flush();
            }
        }
    }

private:
    static constexpr uint32_t kTraceCapacity = 128;

    struct RegisterSnapshot {
        uint64_t rax = 0;
        uint64_t rbx = 0;
        uint64_t rcx = 0;
        uint64_t rdx = 0;

        uint64_t rsi = 0;
        uint64_t rdi = 0;
        uint64_t rbp = 0;
        uint64_t rsp = 0;

        uint64_t r8 = 0;
        uint64_t r9 = 0;
        uint64_t r10 = 0;
        uint64_t r11 = 0;

        uint64_t r12 = 0;
        uint64_t r13 = 0;
        uint64_t r14 = 0;
        uint64_t r15 = 0;

        uint64_t rip = 0;
        uint64_t rflags = 0;

        uint32_t mxcsr = 0;

        bool xmmValid = false;
        M128A xmm[16]{};
    };

    struct TraceEntry {
        uint64_t sequence = 0;
        DWORD threadId = 0;

        uintptr_t ip = 0;
        uint8_t length = 0;
        uint8_t bytes[15]{};
        char mnemonic[24]{};

        RegisterSnapshot before{};
        RegisterSnapshot after{};
    };

    struct ThreadTraceRing {
        uint32_t next = 0;
        uint32_t count = 0;
        TraceEntry entries[kTraceCapacity]{};
    };

    // A different ring exists for each thread.
    // The crashing thread can dump its own ring without acquiring m_mutex.
    static ThreadTraceRing& CurrentThreadTraceRing() {
        static thread_local ThreadTraceRing ring{};
        return ring;
    }

    static void CaptureContextSnapshot(
        const CONTEXT& c,
        RegisterSnapshot& s,
        bool includeXmm
    ) {
        s.rax = c.Rax;
        s.rbx = c.Rbx;
        s.rcx = c.Rcx;
        s.rdx = c.Rdx;

        s.rsi = c.Rsi;
        s.rdi = c.Rdi;
        s.rbp = c.Rbp;
        s.rsp = c.Rsp;

        s.r8 = c.R8;
        s.r9 = c.R9;
        s.r10 = c.R10;
        s.r11 = c.R11;

        s.r12 = c.R12;
        s.r13 = c.R13;
        s.r14 = c.R14;
        s.r15 = c.R15;

        s.rip = c.Rip;
        s.rflags = c.EFlags;
        s.mxcsr = c.MxCsr;

        s.xmmValid = includeXmm;

        if (includeXmm) {
            s.xmm[0] = c.Xmm0;
            s.xmm[1] = c.Xmm1;
            s.xmm[2] = c.Xmm2;
            s.xmm[3] = c.Xmm3;
            s.xmm[4] = c.Xmm4;
            s.xmm[5] = c.Xmm5;
            s.xmm[6] = c.Xmm6;
            s.xmm[7] = c.Xmm7;
            s.xmm[8] = c.Xmm8;
            s.xmm[9] = c.Xmm9;
            s.xmm[10] = c.Xmm10;
            s.xmm[11] = c.Xmm11;
            s.xmm[12] = c.Xmm12;
            s.xmm[13] = c.Xmm13;
            s.xmm[14] = c.Xmm14;
            s.xmm[15] = c.Xmm15;
        }
    }

    static void WriteCrashText(HANDLE file, const char* format, ...) {
        if (file == INVALID_HANDLE_VALUE) return;

        char buffer[2048]{};

        va_list args;
        va_start(args, format);
        int length = vsnprintf_s(buffer, sizeof(buffer), _TRUNCATE, format, args);
        va_end(args);

        if (length <= 0) return;

        DWORD written = 0;
        WriteFile(file, buffer, static_cast<DWORD>(length), &written, nullptr);
    }

    static void WriteRegisterSnapshot(
        HANDLE file,
        const char* label,
        const RegisterSnapshot& s
    ) {
        WriteCrashText(
            file,
            "\n[%s]\n"
            "RAX=%016llX RBX=%016llX RCX=%016llX RDX=%016llX\n"
            "RSI=%016llX RDI=%016llX RBP=%016llX RSP=%016llX\n"
            "R8 =%016llX R9 =%016llX R10=%016llX R11=%016llX\n"
            "R12=%016llX R13=%016llX R14=%016llX R15=%016llX\n"
            "RIP=%016llX RFLAGS=%08llX MXCSR=%08lX\n",

            label,

            static_cast<unsigned long long>(s.rax),
            static_cast<unsigned long long>(s.rbx),
            static_cast<unsigned long long>(s.rcx),
            static_cast<unsigned long long>(s.rdx),

            static_cast<unsigned long long>(s.rsi),
            static_cast<unsigned long long>(s.rdi),
            static_cast<unsigned long long>(s.rbp),
            static_cast<unsigned long long>(s.rsp),

            static_cast<unsigned long long>(s.r8),
            static_cast<unsigned long long>(s.r9),
            static_cast<unsigned long long>(s.r10),
            static_cast<unsigned long long>(s.r11),

            static_cast<unsigned long long>(s.r12),
            static_cast<unsigned long long>(s.r13),
            static_cast<unsigned long long>(s.r14),
            static_cast<unsigned long long>(s.r15),

            static_cast<unsigned long long>(s.rip),
            static_cast<unsigned long long>(s.rflags),
            static_cast<unsigned long>(s.mxcsr)
        );

        if (s.xmmValid) {
            for (unsigned i = 0; i < 16; ++i) {
                WriteCrashText(
                    file,
                    "XMM%u=%016llX%016llX\n",
                    i,
                    static_cast<unsigned long long>(s.xmm[i].High),
                    static_cast<unsigned long long>(s.xmm[i].Low)
                );
            }
        }
    }

public:
    bool FullTrace() const { return m_fullTrace; }

    // Call after emulation, supplying the context immediately before
    // emulation and the context immediately after it.
    void RecordEmulation(
        uintptr_t rip,
        const char* mnemonic,
        uint8_t len,
        const uint8_t* rawBytes,
        const CONTEXT* before,
        const CONTEXT* after
    ) {
        if (!m_enableStateTrace || !before || !after) return;

        ThreadTraceRing& ring = CurrentThreadTraceRing();

        TraceEntry& entry = ring.entries[ring.next];
        entry = TraceEntry{};

        entry.sequence = m_traceSequence.fetch_add(1, std::memory_order_relaxed) + 1;
        entry.threadId = GetCurrentThreadId();
        entry.ip = rip;

        entry.length = (len > 15) ? 15 : len;

        if (rawBytes && entry.length) {
            std::memcpy(entry.bytes, rawBytes, entry.length);
        }

        std::snprintf(
            entry.mnemonic,
            sizeof(entry.mnemonic),
            "%s",
            (mnemonic && mnemonic[0]) ? mnemonic : "UNKNOWN"
        );

        CaptureContextSnapshot(*before, entry.before, m_fullTrace);
        CaptureContextSnapshot(*after, entry.after, m_fullTrace);

        ring.next = (ring.next + 1) % kTraceCapacity;

        if (ring.count < kTraceCapacity) {
            ++ring.count;
        }
    }

    // Call from the fatal exception path, before the handler continues
    // exception dispatch or terminates the process.
    void WriteCrashDetail(EXCEPTION_POINTERS* exception) {
        if (!exception || !exception->ExceptionRecord || !exception->ContextRecord) {
            return;
        }

        const EXCEPTION_RECORD* er = exception->ExceptionRecord;
        const CONTEXT& ctx = *exception->ContextRecord;

        char path[MAX_PATH]{};
        const char* directory = m_logDir[0] ? m_logDir : ".";

        if (sprintf_s(
                path,
                MAX_PATH,
                "%s\\avx2_crash_detail.txt",
                directory
            ) < 0) {
            return;
        }

        HANDLE file = CreateFileA(
            path,
            GENERIC_WRITE,
            FILE_SHARE_READ,
            nullptr,
            CREATE_ALWAYS,
            FILE_ATTRIBUTE_NORMAL,
            nullptr
        );

        if (file == INVALID_HANDLE_VALUE) return;

        WriteCrashText(file, "=== DETAILED CRASH EVIDENCE ===\n");
        WriteCrashText(file, "ThreadId: 0x%lX\n", GetCurrentThreadId());
        WriteCrashText(file, "ExceptionCode: 0x%08lX\n", er->ExceptionCode);

        WriteCrashText(
            file,
            "ExceptionAddress: 0x%016llX\n",
            static_cast<unsigned long long>(
                reinterpret_cast<uintptr_t>(er->ExceptionAddress)
            )
        );

        WriteCrashText(
            file,
            "ContextFlags: 0x%08lX\n",
            static_cast<unsigned long>(ctx.ContextFlags)
        );

        uintptr_t faultAddress = 0;

        if (er->ExceptionCode == EXCEPTION_ACCESS_VIOLATION
            && er->NumberParameters >= 2) {

            const ULONG_PTR accessType = er->ExceptionInformation[0];
            faultAddress = static_cast<uintptr_t>(er->ExceptionInformation[1]);

            const char* accessName =
                accessType == 0 ? "READ" :
                accessType == 1 ? "WRITE" :
                accessType == 8 ? "EXECUTE" : "UNKNOWN";

            WriteCrashText(file, "AccessType: %s\n", accessName);
            WriteCrashText(
                file,
                "FaultAddress: 0x%016llX\n",
                static_cast<unsigned long long>(faultAddress)
            );
        }

        RegisterSnapshot current{};
        CaptureContextSnapshot(ctx, current, true);
        WriteRegisterSnapshot(file, "FAULT_CONTEXT", current);

        // Capture the actual bytes around RIP without directly dereferencing
        // an arbitrary address in the exception handler.
        uint8_t codeBytes[16]{};
        SIZE_T codeRead = 0;

        if (ReadProcessMemory(
                GetCurrentProcess(),
                reinterpret_cast<LPCVOID>(ctx.Rip),
                codeBytes,
                sizeof(codeBytes),
                &codeRead
            )) {

            WriteCrashText(file, "\nINSTRUCTION_BYTES: ");

            for (SIZE_T i = 0; i < codeRead; ++i) {
                WriteCrashText(file, "%02X ", codeBytes[i]);
            }

            WriteCrashText(file, "\n");
        }

        // Identify the memory region containing the fault address.
        if (faultAddress) {
            MEMORY_BASIC_INFORMATION mbi{};

            if (VirtualQuery(
                    reinterpret_cast<LPCVOID>(faultAddress),
                    &mbi,
                    sizeof(mbi)
                )) {

                WriteCrashText(
                    file,
                    "\nFAULT_MEMORY_REGION:\n"
                    "BaseAddress=%p AllocationBase=%p RegionSize=0x%llX\n"
                    "State=0x%lX Protect=0x%lX Type=0x%lX\n",

                    mbi.BaseAddress,
                    mbi.AllocationBase,
                    static_cast<unsigned long long>(mbi.RegionSize),
                    static_cast<unsigned long>(mbi.State),
                    static_cast<unsigned long>(mbi.Protect),
                    static_cast<unsigned long>(mbi.Type)
                );
            }
        }

        // A missing runtime-function entry explains why Windows may fail
        // to unwind through dynamically generated .avx2fx code.
#if defined(_M_X64)
        DWORD64 imageBase = 0;
        PRUNTIME_FUNCTION functionEntry =
            RtlLookupFunctionEntry(ctx.Rip, &imageBase, nullptr);

        if (functionEntry) {
            WriteCrashText(
                file,
                "\nUNWIND_ENTRY: PRESENT\n"
                "ImageBase=0x%016llX Begin=0x%08lX End=0x%08lX\n",

                static_cast<unsigned long long>(imageBase),
                static_cast<unsigned long>(functionEntry->BeginAddress),
                static_cast<unsigned long>(functionEntry->EndAddress)
            );
        } else {
            WriteCrashText(
                file,
                "\nUNWIND_ENTRY: NOT FOUND "
                "(possibly generated code without .pdata)\n"
            );
        }
#endif

        // IMPORTANT: include memory BELOW RSP.
        // This captures stack slots that were consumed by POP instructions.
        WriteCrashText(file, "\nSTACK_WINDOW_AROUND_RSP:\n");

        for (int offset = -0x80; offset <= 0x180; offset += 8) {
            if (offset < 0 && ctx.Rsp < static_cast<uintptr_t>(-offset)) {
                continue;
            }

            const uintptr_t address = offset < 0
                ? ctx.Rsp - static_cast<uintptr_t>(-offset)
                : ctx.Rsp + static_cast<uintptr_t>(offset);

            uint64_t value = 0;
            SIZE_T bytesRead = 0;

            if (ReadProcessMemory(
                    GetCurrentProcess(),
                    reinterpret_cast<LPCVOID>(address),
                    &value,
                    sizeof(value),
                    &bytesRead
                ) && bytesRead == sizeof(value)) {

                WriteCrashText(
                    file,
                    "RSP%+d @ %016llX = %016llX\n",
                    offset,
                    static_cast<unsigned long long>(address),
                    static_cast<unsigned long long>(value)
                );
            } else {
                WriteCrashText(file, "RSP%+d = <unreadable>\n", offset);
            }
        }

        // Dump the latest emulated-instruction history for this thread.
        ThreadTraceRing& ring = CurrentThreadTraceRing();

        WriteCrashText(
            file,
            "\n=== LAST %lu EMULATED INSTRUCTIONS ===\n",
            static_cast<unsigned long>(ring.count)
        );

        const uint32_t first =
            (ring.next + kTraceCapacity - ring.count) % kTraceCapacity;

        for (uint32_t i = 0; i < ring.count; ++i) {
            const TraceEntry& entry =
                ring.entries[(first + i) % kTraceCapacity];

            WriteCrashText(
                file,
                "\nEVENT #%llu TID=0x%lX RIP=0x%016llX "
                "MNEMONIC=%s LENGTH=%u BYTES=",

                static_cast<unsigned long long>(entry.sequence),
                static_cast<unsigned long>(entry.threadId),
                static_cast<unsigned long long>(entry.ip),
                entry.mnemonic,
                static_cast<unsigned>(entry.length)
            );

            for (unsigned b = 0; b < entry.length; ++b) {
                WriteCrashText(file, "%02X ", entry.bytes[b]);
            }

            WriteCrashText(file, "\n");

            WriteRegisterSnapshot(file, "PRE_EMULATION", entry.before);
            WriteRegisterSnapshot(file, "POST_EMULATION", entry.after);
        }

        WriteCrashText(file, "\n=== END DETAILED CRASH EVIDENCE ===\n");

        FlushFileBuffers(file);
        CloseHandle(file);
    }

    static Profiler& Instance() {
        static Profiler inst;
        return inst;
    }

    void Init(HMODULE hDll, uintptr_t moduleBase) {
        std::lock_guard<std::mutex> lock(m_mutex);
        m_baseModule = moduleBase;
        m_sites.clear();
        m_extSites.clear();
        m_extResolveCache.clear();
        DetectImageSize();

        // Get directory of DLL
        char dllPath[MAX_PATH] = {0};
        GetModuleFileNameA(hDll, dllPath, MAX_PATH);
        char* lastSlash = strrchr(dllPath, '\\');
        if (!lastSlash) lastSlash = strrchr(dllPath, '/');
        if (lastSlash) {
            *lastSlash = '\0';
            strcpy_s(m_logDir, dllPath);
        } else {
            strcpy_s(m_logDir, ".");
        }

        LoadConfig();

        char crashPath[MAX_PATH];
        sprintf_s(crashPath, "%s\\avx2_crash.txt", m_logDir);
        DeleteFileA(crashPath);

        char startLog[MAX_PATH];
        sprintf_s(startLog, "%s\\avx2_fix_loaded.txt", m_logDir);
        std::ofstream f(startLog, std::ios::trunc);
        f << "avx2_fix.dll loaded successfully at module base: 0x"
          << std::hex << m_baseModule << " (Size: 0x" << m_imageSize << ")"
          << " | CSV Log: " << (m_enableCsvLog ? "ON" : "OFF")
          << " | Mode: " << (m_longTermMode ? "Long-Term" : "Short-Term") << std::endl;
        f.flush();

        if (!m_enableCsvLog) return;

        char csvPath[MAX_PATH];
        sprintf_s(csvPath, "%s\\avx2_hotspots.csv", m_logDir);

        if (m_longTermMode) {
            LoadExistingCsv(csvPath);
        } else {
            DeleteFileA(csvPath);
        }

        m_running = true;
        m_dirty = false;
        if (m_flushIntervalMs > 0 && (m_stopEvent = CreateEventA(NULL, TRUE, FALSE, NULL)) != NULL) {
            m_flushThread = CreateThread(NULL, 0, AutoFlushThread, this, 0, NULL);
            if (m_flushThread) SetThreadPriority(m_flushThread, THREAD_PRIORITY_BELOW_NORMAL);
        }
    }

    void Shutdown() {
        if (!m_enableCsvLog) return;
        m_running = false;
        if (m_stopEvent) SetEvent(m_stopEvent);
        if (m_flushThread) {
            WaitForSingleObject(m_flushThread, 1500);
            CloseHandle(m_flushThread);
            m_flushThread = NULL;
        }
        if (m_stopEvent) { CloseHandle(m_stopEvent); m_stopEvent = NULL; }
        DumpReportInternal();
    }

    void RecordHit(
        uintptr_t rip,
        const char* mnemonic,
        uint8_t len,
        const uint8_t* rawBytes,
        bool handled,
        const CONTEXT* contextBefore = nullptr,
        const CONTEXT* contextAfter = nullptr
    ) {
        if (contextBefore && contextAfter) {
            RecordEmulation(
                rip,
                mnemonic,
                len,
                rawBytes,
                contextBefore,
                contextAfter
            );
        }

        if (!m_enableCsvLog) return;

        const bool isExternal = (m_imageSize > 0) && (rip < m_baseModule || (rip - m_baseModule) >= m_imageSize);
        bool flushNow = false;

        {
            std::lock_guard<std::mutex> lock(m_mutex);

            FaultSiteInfo* entryPtr = nullptr;
            if (!isExternal) {
                uintptr_t rva = rip - m_baseModule;
                auto& entry = m_sites[rva];
                entry.rva = rva;
                entry.va = rip;
                entry.isExternal = false;
                entry.moduleName = "MAIN";
                entry.status = handled ? "handled" : "unhandled";
                entry.reason = handled ? "" : "unhandled_instruction";
                entryPtr = &entry;
            } else {
                std::string modName;
                uintptr_t modRva = 0;
                auto cacheIt = m_extResolveCache.find(rip);
                if (cacheIt != m_extResolveCache.end()) {
                    modName = cacheIt->second.first;
                    modRva = cacheIt->second.second;
                } else {
                    ResolveExternalModule(rip, modName, modRva);
                    m_extResolveCache.emplace(rip, std::make_pair(modName, modRva));
                }

                std::string key = MakeExtKey(modName, modRva);
                auto& entry = m_extSites[key];
                entry.rva = modRva;
                entry.va = rip;
                entry.isExternal = true;
                entry.moduleName = modName;
                entry.status = "need_external_patch";
                entry.reason = "need_external_patch";
                entryPtr = &entry;
                if (!entry.sessionSeen) flushNow = true; // persist newly discovered external site immediately
            }

            entryPtr->hitCount++;
            entryPtr->handled = handled;
            if (!handled && !entryPtr->sessionSeen) flushNow = true;
            entryPtr->sessionSeen = true;

            if (entryPtr->hitCount == 1 || entryPtr->length == 0) {
                entryPtr->mnemonic = (mnemonic && mnemonic[0]) ? mnemonic : "UNKNOWN";
                entryPtr->length = (len <= 15) ? len : 15;
                if (rawBytes && len > 0) {
                    std::memcpy(entryPtr->bytes, rawBytes, entryPtr->length);
                }
            }
            if (!m_dirty.load(std::memory_order_relaxed)) m_dirty.store(true, std::memory_order_relaxed);
        }

        if (flushNow) {
            DumpReportInternal();
        }
    }

    // Crash-safe site recorder. Unlike RecordHit it works even when the site was
    // never an emulated #UD, writes the CSV synchronously, and never blocks forever.
    // status == nullptr  -> keep existing status/handled (used for "suspect" rows)
    // Reason strings must not contain commas (CSV is comma-split).
    void RecordCrashSite(uintptr_t rip, const char* mnemonic, uint8_t len,
                         const uint8_t* rawBytes, const char* status,
                         const char* reason, bool countHit)
    {
        std::unique_lock<std::mutex> lock(m_mutex, std::defer_lock);
        bool locked = false;
        for (int i = 0; i < 200 && !(locked = lock.try_lock()); ++i) Sleep(5);
        if (!locked) return; // another thread is stuck inside the profiler; give up

        const bool isExternal = (m_imageSize > 0) &&
            (rip < m_baseModule || (rip - m_baseModule) >= m_imageSize);

        FaultSiteInfo* e = nullptr;
        if (!isExternal) {
            const uintptr_t rva = rip - m_baseModule;
            e = &m_sites[rva];
            e->rva = rva; e->va = rip;
            e->isExternal = false; e->moduleName = "MAIN";
            if (status) e->status = status;
        } else {
            std::string mod; uintptr_t modRva = 0;
            ResolveExternalModule(rip, mod, modRva);
            e = &m_extSites[MakeExtKey(mod, modRva)];
            e->rva = modRva; e->va = rip;
            e->isExternal = true; e->moduleName = mod;
            e->status = "need_external_patch";
        }

        if (countHit) e->hitCount++;
        else if (e->hitCount == 0) e->hitCount = 1;
        if (status) e->handled = false;
        if (reason) e->reason = reason;
        e->sessionSeen = true;

        if (e->length == 0) {
            e->mnemonic = (mnemonic && mnemonic[0]) ? mnemonic : "UNKNOWN";
            e->length = (len <= 15) ? len : 15;
            if (rawBytes && e->length) std::memcpy(e->bytes, rawBytes, e->length);
        }
        lock.unlock();

        DumpReportInternal(); // synchronous: the process is about to die
    }

    void DumpReport() {
        DumpReportInternal();
    }
};