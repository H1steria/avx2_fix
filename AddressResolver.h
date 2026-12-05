// AddressResolver.h
#pragma once
#include <windows.h>
#include <Zydis/Zydis.h>
#include <cstdint>

static inline uint64_t* GetGprContextPtr(PCONTEXT ctx, ZydisRegister reg) {
    switch (reg) {
        case ZYDIS_REGISTER_RAX: case ZYDIS_REGISTER_EAX: case ZYDIS_REGISTER_AX: case ZYDIS_REGISTER_AL: case ZYDIS_REGISTER_AH:
            return &ctx->Rax;
        case ZYDIS_REGISTER_RCX: case ZYDIS_REGISTER_ECX: case ZYDIS_REGISTER_CX: case ZYDIS_REGISTER_CL: case ZYDIS_REGISTER_CH:
            return &ctx->Rcx;
        case ZYDIS_REGISTER_RDX: case ZYDIS_REGISTER_EDX: case ZYDIS_REGISTER_DX: case ZYDIS_REGISTER_DL: case ZYDIS_REGISTER_DH:
            return &ctx->Rdx;
        case ZYDIS_REGISTER_RBX: case ZYDIS_REGISTER_EBX: case ZYDIS_REGISTER_BX: case ZYDIS_REGISTER_BL: case ZYDIS_REGISTER_BH:
            return &ctx->Rbx;
        case ZYDIS_REGISTER_RSP: case ZYDIS_REGISTER_ESP: case ZYDIS_REGISTER_SP: case ZYDIS_REGISTER_SPL:
            return &ctx->Rsp;
        case ZYDIS_REGISTER_RBP: case ZYDIS_REGISTER_EBP: case ZYDIS_REGISTER_BP: case ZYDIS_REGISTER_BPL:
            return &ctx->Rbp;
        case ZYDIS_REGISTER_RSI: case ZYDIS_REGISTER_ESI: case ZYDIS_REGISTER_SI: case ZYDIS_REGISTER_SIL:
            return &ctx->Rsi;
        case ZYDIS_REGISTER_RDI: case ZYDIS_REGISTER_EDI: case ZYDIS_REGISTER_DI: case ZYDIS_REGISTER_DIL:
            return &ctx->Rdi;
        case ZYDIS_REGISTER_R8:  case ZYDIS_REGISTER_R8D:  case ZYDIS_REGISTER_R8W:  case ZYDIS_REGISTER_R8B:
            return &ctx->R8;
        case ZYDIS_REGISTER_R9:  case ZYDIS_REGISTER_R9D:  case ZYDIS_REGISTER_R9W:  case ZYDIS_REGISTER_R9B:
            return &ctx->R9;
        case ZYDIS_REGISTER_R10: case ZYDIS_REGISTER_R10D: case ZYDIS_REGISTER_R10W: case ZYDIS_REGISTER_R10B:
            return &ctx->R10;
        case ZYDIS_REGISTER_R11: case ZYDIS_REGISTER_R11D: case ZYDIS_REGISTER_R11W: case ZYDIS_REGISTER_R11B:
            return &ctx->R11;
        case ZYDIS_REGISTER_R12: case ZYDIS_REGISTER_R12D: case ZYDIS_REGISTER_R12W: case ZYDIS_REGISTER_R12B:
            return &ctx->R12;
        case ZYDIS_REGISTER_R13: case ZYDIS_REGISTER_R13D: case ZYDIS_REGISTER_R13W: case ZYDIS_REGISTER_R13B:
            return &ctx->R13;
        case ZYDIS_REGISTER_R14: case ZYDIS_REGISTER_R14D: case ZYDIS_REGISTER_R14W: case ZYDIS_REGISTER_R14B:
            return &ctx->R14;
        case ZYDIS_REGISTER_R15: case ZYDIS_REGISTER_R15D: case ZYDIS_REGISTER_R15W: case ZYDIS_REGISTER_R15B:
            return &ctx->R15;
        default:
            return nullptr;
    }
}

static inline uint64_t GetGpr64Value(PCONTEXT ctx, ZydisRegister reg) {
    uint64_t* p = GetGprContextPtr(ctx, reg);
    return p ? *p : 0;
}

inline uint8_t* ResolveAddress(PCONTEXT ctx, const ZydisDecodedOperandMem* mem, uint8_t insLength) {
    uint64_t addr = 0;
    if (mem->base == ZYDIS_REGISTER_RIP) {
        addr = ctx->Rip + insLength + mem->disp.value;
    } else {
        if (mem->base != ZYDIS_REGISTER_NONE) {
            addr += GetGpr64Value(ctx, mem->base);
        }
        if (mem->index != ZYDIS_REGISTER_NONE) {
            uint64_t idx = GetGpr64Value(ctx, mem->index);
            addr += idx * (mem->scale ? mem->scale : 1);
        }
        addr += mem->disp.value;
    }
    return reinterpret_cast<uint8_t*>(addr);
}