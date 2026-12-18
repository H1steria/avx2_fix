"""
llm_patch_pack.py

  pack   : reads hotpatcher JSON reports (*.non_optimal_patches.json and *.manual_patches.json, or
           *.patch_report.json which contains both) and writes compact batches ready to paste into an LLM.
  check  : reads the LLM JSON response, validates it AND verifies it by native execution (hardware/baseline
           oracle, strict mode) in one step, and writes verified.json for `hotpatcher.py --overrides`.

  python llm_patch_pack.py pack  X.non_optimal_patches.json X.manual_patches.json --out packs/
         [--mode addr|class] [--max-items 6] [--max-chars 12000] [--min-weight 0] [--min-hits 0]
         [--skip-tags COALESCED_OR_STOLEN,BRANCHES] [--limit 0]
  python llm_patch_pack.py check response.json --reports X.non_optimal_patches.json X.manual_patches.json
         --out verified.json [--tests 3000] [--jobs 4] [--oracle auto|baseline|hardware] [--timeout 120] [--seed 1]

LLM response format (JSON):
  {"patches": [
     {"module": "x.exe", "rva": "0x225226", "action": "replace", "stub_asm": ["...", "..."], "note": "why"},
     {"module": "x.exe", "rvas": ["0x1234560", "0x1234588"], "action": "skip", "note": "shared reason"}
  ]}
  "rvas" groups all entries that share module+action+note (and the same stub_asm when action is replace):
  common fields are written only once (fewer tokens). Unmentioned entries count as skip.

"""
from __future__ import annotations
import argparse, ctypes, hashlib, json, os, platform, random, struct, subprocess, sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

RULES = """\
You are an x86-64 / PE expert. A hotpatcher replaces AVX2/FMA/BMI instructions with stubs compatible with
CPUs that only have AVX1/SSE (VPADDD ymm -> 2x128 bit, VFMADD231PS -> vmulps+vaddps, TZCNT -> BSF+fixup, ...).
For EACH entry in ENTRIES, write a custom, optimal patch (analyze each one separately).

Fields of each entry: site rva/va, instruction + original_bytes (what is being replaced), return_va (where
the stub returns to; the final `jmp` is added by the hotpatcher: do NOT write it), stub_asm (current stub, "non_optimal"),
after_site (instructions following the site, informational), rip_target_vas (absolute VAs of the original
[rip+..] operands), and in "manual": reason, branches_to_site/next, nearby_caves, context, stub_error.

IMPORTANT: your response is NOT trusted. Each patch is subsequently executed against the original (or against the current stub)
over thousands of random and edge-case states (registers, flags, YMM, memory, reads with guard pages), and the ENTIRE
state is compared; any difference discards it. By default, NO register or flag counts as dead:
the state must remain identical to the original except for the instruction's destination (your liveness deduction
does not exempt anything). Edge cases (zero, all ones, NaN, sign)
are tested: do not overlook them. If in doubt, respond with skip: a skip costs nothing, an error is discarded.

Rules:
1. Same semantics as the original instruction (destination registers, flags, memory). ALL registers, flags,
   and YMMs are considered LIVE: if you need a temporary, save and restore it (stack / push-pop); if you touch flags,
   preserve them (pushfq/popfq) or do not touch them. VEX zero-extends YMM; legacy SSE does not.
2. Minimize without breaking rule 1: prefer direct `[rip@VA]` (does not use a register) and avoid internal jumps if
   there is an alternative. If you cannot guarantee the semantics, respond with action "skip".
3. AVX1/SSE/legacy GPR only: no AVX2, FMA, BMI1/2, or AVX-512.
4. RIP-relative operands: NEVER write raw `[rip +- disp]`. Use `[rip@0xVA]` with the absolute VA of the data
   (the hotpatcher calculates the displacement). With rip@, the stub must be linear (no labels). An operand
   like [rip@VA+0x10] does not exist: use the already-summed VA (e.g., rip@0x142174DB0).
5. Internal jumps: with simple labels (`ok:` on its own line), never with absolute addresses.
6. stub_asm in your response = FULL new stub body (not a diff), one instruction per element.

Token economy:
- Do NOT repeat fields that entries share. Put every set of entries with the same module, action and note
  (and, for replace, the identical stub_asm) in ONE item with an "rvas" list; write the shared fields once.
- Keep each note to one short line (max ~12 words). Entries you do not mention are treated as skip, so you may omit them.
- No explanatory text unless it is essential.

Response:
````
{"patches":[{"module":"<same as entry>","rva":"0x...","action":"replace","stub_asm":["..."],"note":"1 line"},
            {"module":"<same as entries>","rvas":["0x...","0x...","0x..."],"action":"skip","note":"shared reason"}]}
````
"""


# ----------------------------------------------------------------------------- load
def load_reports(paths):
    entries = []
    for p in paths:
        data = json.loads(Path(p).read_text(encoding="utf-8"))
        # module = input binary filename (exe or external dll); RVAs are only unique within a module
        module = Path(str(data.get("input", ""))).name.lower()
        for e in data.get("non_optimal_patches", []):
            e["_kind"] = "non_optimal"; e["_module"] = module; entries.append(e)
        for e in data.get("manual_patches", []):
            e["_kind"] = "manual"; e["_module"] = module; entries.append(e)
    return entries


def base_tags(e):
    return [t.split("(", 1)[0] for t in e.get("tags", [])]


def strip_final_jmp(asm, ret):
    if asm and ret and asm[-1].strip().lower() == f"jmp {ret}".lower():
        return asm[:-1]
    return list(asm)


def slim(e):
    """Compact version of an entry (only what the LLM needs)."""
    if e["_kind"] == "non_optimal":
        out = {"module": e["_module"], "rva": e["rva"], "va": e["va"], "kind": "non_optimal", "hits": e["hits"],
               "instruction": f"{e['mnemonic']} {e.get('operands', '')}".strip(),
               "original_bytes": e["original_bytes"], "return_va": e["return_va"],
               "tags": e.get("tags", []), "hint": e.get("hint", ""),
               "cost": {"stack_bytes": e["stack_bytes"], "ymm_spills": e["ymm_spills"],
                        "gpr_spills": e["gpr_spills"], "pushfq": e["uses_pushfq"]},
               "stub_va": e.get("stub_va"), "stub_asm": strip_final_jmp(e["stub_asm"], e["return_va"]),
               "rip_target_vas": e.get("rip_target_vas", []),
               "after_site": e.get("after_site", [])}
    else:
        caves = [c for c in e.get("nearby_caves", []) if c.get("usable_rva")] or e.get("nearby_caves", [])
        out = {"module": e["_module"], "rva": e["rva"], "va": e.get("va"), "kind": "manual", "hits": e.get("hits", 0),
               "instruction": f"{e.get('mnemonic', '?')} {e.get('operands', '')}".strip(),
               "original_bytes": e.get("original_bytes"), "length": e.get("length"),
               "return_va": e.get("return_va"), "reason": e.get("reason"),
               "pdata_function": e.get("pdata_function"),
               "rip_target_vas": e.get("rip_target_vas", []),
               "branches_to_site": e.get("incoming_branches_to_site"),
               "branches_to_next": e.get("incoming_branches_to_next"),
               "table_targets_nearby": e.get("table_targets_nearby"), "nearby_caves": caves[:3],
               "stub_asm": e.get("stub_asm"), "stub_error": e.get("stub_error"),
               "hint": e.get("manual_hint"), "context": (e.get("context") or [])[:14]}
    return {k: v for k, v in out.items() if v not in (None, [], "", {})}


def class_key(e):
    mn = e["mnemonic"].upper()
    if e["_kind"] == "non_optimal":
        return f"non_optimal / {mn} / {','.join(sorted(base_tags(e)))}"
    return f"manual / {mn} / {e.get('reason', '')[:60]}"


# ----------------------------------------------------------------------------- pack
def cmd_pack(a):
    entries = load_reports(a.reports)
    skip = set(a.skip_tags.split(",")) if a.skip_tags else set()
    sel = []
    for e in entries:
        if a.module and e["_module"] != a.module.lower(): continue
        if e.get("hits", 0) < a.min_hits: continue
        if e["_kind"] == "non_optimal":
            if e["slow_weight"] < a.min_weight: continue
            if skip and set(base_tags(e)) <= skip: continue
        sel.append(e)
    sel.sort(key=lambda e: (-e.get("hits", 0), -e.get("slow_weight", 0), int(e["rva"], 16)))
    if a.limit: sel = sel[:a.limit]

    groups = defaultdict(list)
    for e in sel: groups[class_key(e)].append(e)
    batches, cur, size = [], [], 0
    for key, members in sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        for i, e in enumerate(members):
            item = slim(e)
            if a.mode == "class" and i > 0:
                item.pop("stub_asm", None)  # same shape as the first entry in this class: omit duplicate stub
                item["same_stub_shape_as"] = members[0]["rva"]
            line = json.dumps(item, separators=(",", ":"))
            if cur and (len(cur) >= a.max_items or size + len(line) > a.max_chars):
                batches.append(cur); cur, size = [], 0
            cur.append((e["rva"], line)); size += len(line)
    if cur: batches.append(cur)

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    index = {}
    for i, b in enumerate(batches, 1):
        name = f"batch_{i:04d}.txt"
        note = ("\nIn class mode, entries with `same_stub_shape_as` have the same stub shape as that RVA with different "
                "registers/offsets: still provide one patch per RVA, adapted to its instruction and after_site.\n"
                if a.mode == "class" else "")
        (out / name).write_text(RULES + note + "\nENTRIES:\n[\n" + ",\n".join(l for _, l in b) + "\n]\n",
                                encoding="utf-8")
        for rva, _ in b: index[rva] = name
    (out / "index.json").write_text(json.dumps(index, indent=1), encoding="utf-8")
    summary = {k: len(v) for k, v in sorted(groups.items(), key=lambda kv: -len(kv[1]))}
    (out / "overview.json").write_text(json.dumps({"entries": len(sel), "of": len(entries),
                                                   "batches": len(batches), "classes": summary}, indent=1),
                                       encoding="utf-8")
    print(f"{len(sel)}/{len(entries)} entries -> {len(batches)} batches in {out}/")


# ----------------------------------------------------------------------------- check
def rip_tokens(line):
    """Return (targets, raw_rip) without regex: targets = VAs of `rip@0x...`; raw_rip = raw [rip +- n] present."""
    targets, rest = [], line
    while "rip@" in rest:
        _, rest = rest.split("rip@", 1)
        n = 2 if rest[:2].lower() == "0x" else 0
        while n < len(rest) and rest[n] in "0123456789abcdefABCDEF": n += 1
        if n == 0 or rest[:n].lower() == "0x": return targets, True
        targets.append(int(rest[:n], 16)); rest = rest[n:]
    return targets, "rip" in rest.lower()


def extract_json(text):
    s, e = text.find("{"), text.rfind("}")
    if s < 0 or e < s: raise ValueError("response does not contain a JSON object")
    return json.loads(text[s:e + 1])  # tolerates surrounding ```json ... ``` fences


def expand(resp):
    """Expand grouped items ({"rvas": [...], ...}) into one patch per RVA. Plain "rva" items pass through."""
    out = []
    for p in resp.get("patches", []):
        rvas = p.get("rvas")
        if rvas is None and isinstance(p.get("rva"), list): rvas = p["rva"]
        if rvas is None: out.append(p); continue
        base = {k: v for k, v in p.items() if k not in ("rvas", "rva")}
        for r in (rvas if isinstance(rvas, list) else [rvas]): out.append({**base, "rva": r})
    return out


def cmd_check(a):
    ents = {(e["_module"], e["rva"].lower()): e for e in load_reports(a.reports)}
    modules = {m for m, _ in ents}
    by_rva = defaultdict(list)
    for (m, r), e in ents.items(): by_rva[r].append(e)
    ks = None
    try:
        from keystone import Ks, KS_ARCH_X86, KS_MODE_64
        ks = Ks(KS_ARCH_X86, KS_MODE_64)
    except Exception:
        print("warning: keystone unavailable, skipping assembly validation", file=sys.stderr)
    resp = extract_json(Path(a.response).read_text(encoding="utf-8"))
    ok, rejected = [], []
    for p in expand(resp):
        rva = str(p.get("rva", "")).lower()
        mod = str(p.get("module", "")).lower()
        def rej(why): rejected.append({"module": p.get("module"), "rva": p.get("rva"), "error": why})
        if mod:
            e = ents.get((mod, rva))
        else:  # no "module": valid only if RVA is unique across all reports
            cands = by_rva.get(rva, [])
            if len(cands) > 1: rej("ambiguous rva across modules: include the module field"); continue
            e = cands[0] if cands else None
        if e is None: rej("module/rva not found in reports"); continue
        if p.get("action") == "skip":
            ok.append({"module": e["_module"], "rva": e["rva"], "va": e.get("va"), "status": "skip",
                       "note": p.get("note", "")}); continue
        if p.get("action") != "replace": rej("action must be replace or skip"); continue
        asm = p.get("stub_asm")
        if not isinstance(asm, list) or not asm or not all(isinstance(x, str) and x.strip() for x in asm):
            rej("stub_asm must be a non-empty list of strings"); continue
        asm = [x.strip() for x in asm]
        asm = strip_final_jmp(asm, e.get("return_va"))
        if any(x.lower().split()[0] in ("ret", "retn") for x in asm): rej("ret is not allowed in stub"); continue
        has_label = any(x.endswith(":") for x in asm)
        bad, used_tok = None, False
        allowed = [int(t, 16) for t in e.get("rip_target_vas", [])]
        for x in asm:
            tg, raw = rip_tokens(x)
            if raw: bad = f"raw or malformed rip operand in `{x}` (use rip@0xVA)"; break
            for t in tg:
                used_tok = True
                if allowed and not any(b <= t < b + 0x40 for b in allowed):
                    bad = f"rip@0x{t:X} is not near any rip_target_vas {e.get('rip_target_vas')}"
        if bad: rej(bad); continue
        if used_tok and has_label: rej("rip@ cannot be combined with labels"); continue
        if ks:
            probe = []
            for x in asm:  # actual displacement is computed by hotpatcher; here we only verify it assembles
                s = x
                while "rip@" in s:
                    h, r = s.split("rip@", 1)
                    n = 2 if r[:2].lower() == "0x" else 0
                    while n < len(r) and r[n] in "0123456789abcdefABCDEF": n += 1
                    s = h + "rip + 0" + r[n:]
                probe.append(s)
            try:
                ks.asm("\n".join(probe), 0x140000000)
            except Exception as ex:
                rej(f"failed to assemble: {ex}"); continue
        old = strip_final_jmp(e.get("stub_asm") or [], e.get("return_va")) if e["_kind"] == "non_optimal" else []
        ok.append({"module": e["_module"], "rva": e["rva"], "va": e["va"], "status": "ok", "kind": e["_kind"],
                   "stub_asm": asm,
                   "old_stub_asm": old, "note": p.get("note", "")})
    todo = [o for o in ok if o["status"] == "ok"]
    print(f"ok={len(todo)} skip={len(ok) - len(todo)} rejected={len(rejected)}")
    for r in rejected: print(f"  REJECTED {r['rva']}: {r['error']}")

    def job(o):
        return o, verify_one(o, ents[(o["module"], o["rva"].lower())], a)
    with ThreadPoolExecutor(max_workers=a.jobs) as ex:
        for o, v in ex.map(job, todo):
            o["verification"] = v
            print(f"{'PASS' if v['passed'] else 'FAIL'} {o['module']} {o['rva']} [{v.get('oracle', '-')}] "
                  f"{v.get('reason', '')}".rstrip(), flush=True)
            if not v["passed"]:
                rejected.append({"module": o["module"], "rva": o["rva"], "error": v.get("reason", "")})
    Path(a.out).write_text(json.dumps({"overrides": ok}, indent=1), encoding="utf-8")
    n_ver = sum(1 for o in todo if o["verification"]["passed"])
    print(f"verified={n_ver} unverified={len(todo) - n_ver} -> {a.out}")
    if rejected:  # to resend only failed/rejected items with their error back to the LLM
        rp = Path(a.out).with_suffix(".rejected.json")
        rp.write_text(json.dumps({"rejected": rejected}, indent=1), encoding="utf-8")
        print(f"  -> {rp}")


# ============================================================================ VERIFIER (native execution, never trusts the LLM)
# Oracles: baseline = current hotpatcher stub (stub_bytes_hex); hardware = original instruction executed on CPU.
# ALL state is compared (rsp, GPRs, flags, all 16 YMMs, data page, stack). Strict mode: nothing is exempt.
PAGE = 4096
GPR_ORDER = ["rax", "rcx", "rdx", "rbx", "rbp", "rsi", "rdi", "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15"]
ALLGPR = set(GPR_ORDER) | {"rsp"}
ARITH = 0x8D5
OUT = 0x400  # output block has the same layout as the input block, +0x400
P_DATA, P_STACK, P_CODE_O, P_CODE_C, P_CTX, N_PAGES = 1, 3, 8, 10, 12, 16
STACK_PAGES = 4
M64 = (1 << 64) - 1


class Unverifiable(Exception):
    pass


def stub_hash(asm) -> str:
    return hashlib.sha256("\n".join(asm).encode()).hexdigest()


class Mem:
    def __init__(self):
        size = N_PAGES * PAGE
        if os.name == "nt":
            k = ctypes.WinDLL("kernel32", use_last_error=True)
            k.VirtualAlloc.restype = ctypes.c_void_p
            k.VirtualAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_ulong, ctypes.c_ulong]
            k.VirtualProtect.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_ulong, ctypes.POINTER(ctypes.c_ulong)]
            self.base = k.VirtualAlloc(None, size, 0x3000, 0x40)
            def prot(addr, n):
                old = ctypes.c_ulong(); k.VirtualProtect(addr, n, 0x01, ctypes.byref(old))
        else:
            import mmap
            self._m = mmap.mmap(-1, size, prot=mmap.PROT_READ | mmap.PROT_WRITE | mmap.PROT_EXEC)
            self.base = ctypes.addressof(ctypes.c_char.from_buffer(self._m))
            libc = ctypes.CDLL(None, use_errno=True)
            libc.mprotect.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
            def prot(addr, n): libc.mprotect(addr, n, 0)
        for pg in (0, 2, 7):  # guard pages before and after the data page, and after the stack
            prot(self.base + pg * PAGE, PAGE)

    def addr(self, page, off=0): return self.base + page * PAGE + off
    def write(self, a, b): ctypes.memmove(a, bytes(b), len(b))
    def read(self, a, n): return ctypes.string_at(a, n)


def loader_text(ctx):
    L = ["push rbx", "push rbp", "push rdi", "push rsi", "push r12", "push r13", "push r14", "push r15",
         "pushfq", "sub rsp, 0x220"]
    L += [f"vmovups ymmword ptr [rsp + 0x{0x20 * i:X}], ymm{i}" for i in range(16)]
    L += [f"mov r11, 0x{ctx:X}", "mov qword ptr [r11 + 0x300], rsp"]
    L += [f"vmovups ymm{i}, ymmword ptr [r11 + 0x{0x100 + 0x20 * i:X}]" for i in range(16)]
    L += ["lea rsp, [r11]", "popfq"] + [f"pop {r}" for r in GPR_ORDER] + ["pop rsp"]
    return "\n".join(L)


def saver_text(ctx):
    out = ctx + OUT
    L = ["push r11", f"mov r11, 0x{out:X}"]
    for i, r in enumerate(GPR_ORDER):
        if r != "r11":
            L.append(f"mov qword ptr [r11 + 0x{8 + 8 * i:X}], {r}")
    L += ["pop rax", f"mov qword ptr [r11 + 0x{8 + 8 * GPR_ORDER.index('r11'):X}], rax",
          "mov qword ptr [r11 + 0x80], rsp", "pushfq", "pop rax", "mov qword ptr [r11], rax"]
    L += [f"vmovups ymmword ptr [r11 + 0x{0x100 + 0x20 * i:X}], ymm{i}" for i in range(16)]
    L += ["mov rsp, qword ptr [r11 - 0x100]"]
    L += [f"vmovups ymm{i}, ymmword ptr [rsp + 0x{0x20 * i:X}]" for i in range(16)]
    L += ["add rsp, 0x220", "popfq", "pop r15", "pop r14", "pop r13", "pop r12", "pop rsi", "pop rdi", "pop rbp",
          "pop rbx", "ret"]
    return "\n".join(L)


def asm(ks, text, addr):
    try:
        enc, _ = ks.asm(text, addr)
    except Exception as exc:
        raise Unverifiable(f"failed to assemble: {exc}")
    return bytes(enc or b"")


def hexlen(s):
    n = 2 if s[:2].lower() == "0x" else 0
    while n < len(s) and s[n] in "0123456789abcdefABCDEF": n += 1
    return n


def assemble_candidate(ks, lines, addr, host_of_va):
    """Same as hotpatcher: `rip@0xVA` = RIP-relative reference to absolute VA (mapped to host memory here)."""
    if not any("rip@" in ln for ln in lines):
        return asm(ks, "\n".join(lines), addr)
    if any(ln.strip().endswith(":") for ln in lines): raise Unverifiable("rip@ with labels")
    out = bytearray()
    for ln in lines:
        cur = addr + len(out)
        if "rip@" not in ln: out += asm(ks, ln, cur); continue
        head, rest = ln.split("rip@", 1)
        n = hexlen(rest)
        if n <= 2 or "rip@" in rest[n:]: raise Unverifiable(f"malformed rip@: {ln}")
        target, tail = host_of_va(int(rest[:n], 16)), rest[n:]
        size = len(asm(ks, f"{head}rip + 0{tail}", cur))
        disp = target - (cur + size)
        enc = asm(ks, f"{head}rip {'-' if disp < 0 else '+'} 0x{abs(disp):X}{tail}", cur)
        if len(enc) != size: raise Unverifiable("displacement changed instruction size")
        out += enc
    return bytes(out)


def check_straight_line(md, code, base, allow_end=True):
    """All instructions decode cleanly, no call/ret/indirect jump or jump outside [base, base+len]."""
    from capstone import CS_GRP_CALL, CS_GRP_RET, CS_GRP_JUMP, CS_GRP_IRET, CS_GRP_INT
    from capstone.x86_const import X86_OP_IMM
    pos = 0
    for ins in md.disasm(code, base):
        pos += ins.size
        if any(ins.group(g) for g in (CS_GRP_CALL, CS_GRP_RET, CS_GRP_IRET, CS_GRP_INT)):
            raise Unverifiable(f"call/ret/int in code ({ins.mnemonic})")
        if ins.group(CS_GRP_JUMP):
            op = ins.operands[0] if ins.operands else None
            if op is None or op.type != X86_OP_IMM: raise Unverifiable("indirect jump")
            if not (base <= op.imm <= base + len(code)): raise Unverifiable("jump outside block")
    if pos != len(code): raise Unverifiable("failed to decode entire block")


def relocate(md, raw, orig_va, slot_addr, host_of_va):
    """Copy `raw` (from orig_va) to slot_addr, fixing up RIP-relative disp32 offsets toward host memory."""
    from capstone.x86_const import X86_OP_MEM
    body = bytearray(raw)
    check_straight_line(md, bytes(raw), orig_va)
    for ins in md.disasm(bytes(raw), orig_va):
        for op in ins.operands:
            if op.type == X86_OP_MEM and op.mem.base and md.reg_name(op.mem.base) == "rip":
                t = ins.address + ins.size + op.mem.disp
                new = host_of_va(t) - (slot_addr + (ins.address - orig_va) + ins.size)
                if ins.disp_size != 4: raise Unverifiable("RIP disp is not 4 bytes")
                struct.pack_into("<i", body, ins.address - orig_va + ins.disp_offset, new)
    return bytes(body)


class Win:
    def __init__(self, kind, key, start, size):
        self.kind, self.key, self.start, self.size, self.host = kind, key, start, size, 0


def build_windows(md, code, site_va, extra_rip):
    from capstone.x86_const import X86_OP_MEM
    rip, reg = [], {}
    for ins in md.disasm(code, site_va):
        for op in ins.operands:
            if op.type != X86_OP_MEM: continue
            if op.mem.segment: raise Unverifiable("segment-overridden operand (fs/gs)")
            b = md.reg_name(op.mem.base) if op.mem.base else None
            i = md.reg_name(op.mem.index) if op.mem.index else None
            size = op.size or 32
            if b == "rip":
                t = ins.address + ins.size + op.mem.disp
                rip.append((t, size))
            elif b == "rsp" and i is None:
                continue  # stack operand: the stack is filled with random data
            else:
                for r in (b, i):
                    if r and r not in ALLGPR: raise Unverifiable(f"unsupported address register: {r}")
                if i == "rsp" or b == "rsp": raise Unverifiable("rsp as base+index")
                if b is None: raise Unverifiable("operand without base")
                if b == i: raise Unverifiable("base == index")
                k = (b, i, op.mem.scale if i else 0)
                lo, hi = reg.get(k, (op.mem.disp, op.mem.disp + size))
                reg[k] = (min(lo, op.mem.disp), max(hi, op.mem.disp + size))
    for t in extra_rip:
        if not any(a <= t < a + s for a, s in rip): rip.append((t, 32))
    rip.sort(); merged = []
    for a, s in rip:
        if merged and a <= merged[-1][0] + merged[-1][1]:
            na = merged[-1][0]; merged[-1] = (na, max(merged[-1][0] + merged[-1][1], a + s) - na)
        else:
            merged.append((a, s))
    wins = [Win("rip", None, a, s) for a, s in merged]
    wins += [Win("reg", k, lo, hi - lo) for k, (lo, hi) in sorted(reg.items(), key=str)]
    return wins


def place(wins, data_base, variant, rng):
    total = sum(w.size for w in wins)
    if total > PAGE: raise Unverifiable("memory windows too large")
    off = {"start": 0, "end": PAGE - total}.get(variant, rng.randrange(0, PAGE - total + 1))
    for w in wins:
        w.host = data_base + off; off += w.size


def make_host_of_va(wins):
    def f(t):
        for w in wins:
            if w.kind == "rip" and w.start <= t < w.start + w.size: return w.host + (t - w.start)
        raise Unverifiable(f"RIP reference to 0x{t:X} outside the original operand (over-read)")
    return f


EDGE64 = [0, 1, 2, 3, 0x7F, 0x80, 0xFF, 0xFFFF, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFF, 0x100000000, 63, 64,
          0x7FFFFFFFFFFFFFFF, 0x8000000000000000, 0xFFFFFFFFFFFFFFFF, 0x4000000000000000]
F32 = [0x00000000, 0x80000000, 0x3F800000, 0xBF800000, 0x7F800000, 0xFF800000, 0x7FC00000, 0xFFC00000, 0x00000001,
       0x007FFFFF, 0x7F7FFFFF, 0xFF7FFFFF, 0x40000000, 0x3F000000, 0x7FA00000, 0x80000001]
E32 = [0, 1, 2, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFF, 0xFFFF, 0xFF, 0x80, 0x8000, 0x7FFF, 0x55555555, 0xAAAAAAAA]


def rand64(rng):
    r = rng.random()
    if r < .30: return rng.choice(EDGE64)
    if r < .40: return 1 << rng.randrange(64)
    if r < .50: return rng.getrandbits(8)
    if r < .60: return rng.getrandbits(32)
    return rng.getrandbits(64)


def rand_ymm(rng):
    m = rng.random()
    if m < .30: return rng.randbytes(32)
    if m < .38: return bytes(32)
    if m < .43: return b"\xff" * 32
    if m < .70: return b"".join(struct.pack("<I", rng.choice(F32) if rng.random() < .6 else rng.getrandbits(32)) for _ in range(8))
    if m < .90: return b"".join(struct.pack("<I", rng.choice(E32) if rng.random() < .6 else rng.getrandbits(32)) for _ in range(8))
    return b"".join(struct.pack("<Q", rng.choice(EDGE64) if rng.random() < .6 else rng.getrandbits(64)) for _ in range(4))


def make_state(rng, wins, stack_top_rsp):
    gpr = {r: rand64(rng) for r in GPR_ORDER}
    for w in wins:
        if w.kind != "reg": continue
        b, i, sc = w.key
        iv = rng.choice([0, 1, 2, 3]) if i else 0
        gpr[b] = (w.host - w.start - iv * sc) & M64
        if i: gpr[i] = iv
    return {"flags": 0x202 | (rng.getrandbits(16) & ARITH), "gpr": gpr, "rsp": stack_top_rsp,
            "ymm": [rand_ymm(rng) for _ in range(16)]}


def pack_state(st):
    b = struct.pack("<Q", st["flags"]) + b"".join(struct.pack("<Q", st["gpr"][r]) for r in GPR_ORDER)
    b += struct.pack("<Q", st["rsp"])
    return b.ljust(0x100, b"\0") + b"".join(st["ymm"])


def parse_out(buf):
    flags = struct.unpack_from("<Q", buf, 0)[0]
    gpr = {r: struct.unpack_from("<Q", buf, 8 + 8 * i)[0] for i, r in enumerate(GPR_ORDER)}
    rsp = struct.unpack_from("<Q", buf, 0x80)[0]
    ymm = [buf[0x100 + 0x20 * i: 0x120 + 0x20 * i] for i in range(16)]
    return {"flags": flags, "gpr": gpr, "rsp": rsp, "ymm": ymm}


def compare(o, c, dead, mo, mc, stack_base):
    if o["rsp"] != c["rsp"]: return f"final rsp differs (oracle {o['rsp']:#x}, candidate {c['rsp']:#x})"
    if not dead.get("flags") and (o["flags"] ^ c["flags"]) & ARITH:
        return f"flags differ (oracle {o['flags'] & ARITH:#x}, candidate {c['flags'] & ARITH:#x})"
    for r in GPR_ORDER:
        if r in dead.get("gprs", []): continue
        if o["gpr"][r] != c["gpr"][r]: return f"{r} differs (oracle {o['gpr'][r]:#x}, candidate {c['gpr'][r]:#x})"
    for i in range(16):
        if i in dead.get("ymm", []): continue
        if o["ymm"][i] != c["ymm"][i]: return f"ymm{i} differs (oracle {o['ymm'][i].hex()}, candidate {c['ymm'][i].hex()})"
    if mo["data"] != mc["data"]: return "data page differs (memory write)"
    cut = o["rsp"] - stack_base
    if 0 <= cut <= STACK_PAGES * PAGE and mo["stack"][cut:] != mc["stack"][cut:]:
        return "stack differs above rsp"
    return None


def run_spec(spec):
    from capstone import Cs, CS_ARCH_X86, CS_MODE_64
    from keystone import Ks, KS_ARCH_X86, KS_MODE_64
    md = Cs(CS_ARCH_X86, CS_MODE_64); md.detail = True
    ks = Ks(KS_ARCH_X86, KS_MODE_64)
    orig = bytes.fromhex(spec["original_hex"]); site_va = int(spec["va"], 16)
    dead = spec.get("dead") or {}
    base_code, base_va = (bytes.fromhex(spec["old_stub_hex"]), int(spec["old_stub_va"], 16)) \
        if spec["oracle"] == "baseline" else (orig, site_va)
    if spec["oracle"] == "baseline":
        if base_code[-5] != 0xE9: raise Unverifiable("current stub does not end with jmp rel32")
        base_code = base_code[:-5]
    wins = build_windows(md, orig, site_va, [int(x, 16) for x in spec.get("rip_target_vas", [])])
    mem = Mem()
    data_base, stack_base = mem.addr(P_DATA), mem.addr(P_STACK)
    ctx = mem.addr(P_CTX)
    rsp0 = stack_base + 0x2800
    rng = random.Random(spec["seed"])
    n_total, results = spec["tests"], {"tests": 0}
    loader_len = len(asm(ks, loader_text(ctx), mem.addr(P_CODE_O)))
    printed = False
    for vi, variant in enumerate(("start", "end", "mid")):
        place(wins, data_base, variant, rng)
        hov = make_host_of_va(wins)
        progs = []
        for page in (P_CODE_O, P_CODE_C):
            slot = mem.addr(page)
            sn = slot + loader_len
            if page == P_CODE_O:
                snippet = relocate(md, base_code, base_va, sn, hov)
            else:
                snippet = assemble_candidate(ks, spec["candidate"], sn, hov)
                check_straight_line(md, snippet, sn)
            saver_addr = sn + len(snippet) + 5
            jmp = b"\xE9" + struct.pack("<i", saver_addr - (sn + len(snippet) + 5))
            code = asm(ks, loader_text(ctx), slot) + snippet + jmp
            code += asm(ks, saver_text(ctx), saver_addr)
            if len(code) > 2 * PAGE: raise Unverifiable("code too large")
            mem.write(slot, code)
            progs.append(ctypes.CFUNCTYPE(None)(slot))
        for t in range(n_total // 3 + (1 if vi == 0 else 0)):
            st = make_state(rng, wins, rsp0)
            data_img = rng.randbytes(PAGE); stack_img = rng.randbytes(STACK_PAGES * PAGE)
            outs = []
            for fn in progs:
                mem.write(data_base, data_img); mem.write(stack_base, stack_img)
                mem.write(ctx, pack_state(st))
                fn()
                if not printed:
                    print("ORACLE_OK", flush=True); printed = True
                outs.append((parse_out(mem.read(ctx + OUT, 0x300)),
                             {"data": mem.read(data_base, PAGE), "stack": mem.read(stack_base, STACK_PAGES * PAGE)}))
            why = compare(outs[0][0], outs[1][0], dead, outs[0][1], outs[1][1], stack_base)
            results["tests"] += 1
            if why:
                return {"status": "fail", "reason": f"{why} [variant {variant}, test {results['tests']}]",
                        "tests": results["tests"]}
    return {"status": "pass", "tests": results["tests"]}


def worker():
    spec = json.loads(sys.stdin.read())
    try:
        res = run_spec(spec)
    except Unverifiable as exc:
        res = {"status": "unverifiable", "reason": str(exc)}
    print("RESULT " + json.dumps(res), flush=True)


def verify_one(item, ent, args):
    asm_new = item["stub_asm"]
    base = {"stub_sha256": stub_hash(asm_new), "host": platform.platform(), "cpu": platform.processor(),
            "mode": "trust_liveness (UNSAFE)" if args.trust_liveness else "strict"}
    oracle = args.oracle
    if oracle == "auto": oracle = "baseline" if ent["_kind"] == "non_optimal" and ent.get("stub_bytes_hex") else "hardware"
    if oracle == "baseline" and not (ent.get("stub_bytes_hex") and ent.get("stub_va")):
        return {**base, "passed": False, "oracle": oracle,
                "reason": "unverifiable: the report has no stub_bytes_hex/stub_va (regenerate with the new hotpatcher)"}
    spec = {"oracle": oracle, "va": ent["va"], "original_hex": (ent.get("original_bytes") or "").replace(" ", ""),
            "old_stub_hex": (ent.get("stub_bytes_hex") or "").replace(" ", ""), "old_stub_va": ent.get("stub_va"),
            "candidate": asm_new, "dead": (ent.get("dead_after_scan") or {}) if args.trust_liveness else {},
            "rip_target_vas": ent.get("rip_target_vas", []),
            "tests": args.tests, "seed": args.seed ^ int(ent["rva"], 16)}
    if not spec["original_hex"]:
        return {**base, "passed": False, "oracle": oracle, "reason": "unverifiable: missing original_bytes"}
    try:
        p = subprocess.run([sys.executable, str(Path(__file__).resolve()), "_worker"], input=json.dumps(spec),
                           capture_output=True, text=True, timeout=args.timeout)
    except subprocess.TimeoutExpired:
        return {**base, "passed": False, "oracle": oracle, "reason": "fail: timeout (infinite loop/hang)"}
    lines = p.stdout.splitlines()
    res = next((json.loads(l[7:]) for l in lines if l.startswith("RESULT ")), None)
    if res is None:
        if "ORACLE_OK" not in lines:
            return {**base, "passed": False, "oracle": oracle,
                    "reason": f"unverifiable: the oracle ({oracle}) could not be executed on this CPU/environment "
                              f"(rc={p.returncode}); run `check` on a machine whose CPU supports the original instruction"}
        return {**base, "passed": False, "oracle": oracle,
                "reason": f"fail: the candidate crashed (rc={p.returncode}): illegal instruction, read outside the "
                          f"original operand, misaligned access, or invalid write"}
    return {**base, "passed": res["status"] == "pass", "oracle": oracle, "tests": res.get("tests", 0),
            "reason": res.get("reason", "")}


# ============================================================================ main
def main():
    if len(sys.argv) > 1 and sys.argv[1] == "_worker":
        return worker()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("pack"); p.add_argument("reports", nargs="+"); p.add_argument("--out", default="packs")
    p.add_argument("--mode", choices=["addr", "class"], default="addr")
    p.add_argument("--max-items", type=int, default=10000); p.add_argument("--max-chars", type=int, default=500000)
    p.add_argument("--min-weight", type=int, default=0); p.add_argument("--min-hits", type=int, default=0)
    p.add_argument("--skip-tags", default=""); p.add_argument("--limit", type=int, default=0)
    p.add_argument("--module", default="", help="only this module (exe/dll filename, e.g. foo.dll)")
    p.set_defaults(fn=cmd_pack)
    c = sp.add_parser("check", help="validate the LLM response and verify it by execution -> verified.json")
    c.add_argument("response"); c.add_argument("--reports", nargs="+", required=True)
    c.add_argument("--out", default="verified.json"); c.add_argument("--tests", type=int, default=3000)
    c.add_argument("--jobs", type=int, default=4); c.add_argument("--seed", type=int, default=1)
    c.add_argument("--oracle", choices=["auto", "baseline", "hardware"], default="auto")
    c.add_argument("--timeout", type=int, default=120)
    c.add_argument("--trust-liveness", action="store_true",
                   help="UNSAFE: exempt what dead_after_scan marks as dead from comparison")
    c.set_defaults(fn=cmd_check)
    a = ap.parse_args(); a.fn(a)


if __name__ == "__main__":
    main()
