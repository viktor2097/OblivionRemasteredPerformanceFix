// High-level binary discovery helpers over mem.cpp: unique pattern search, call-graph queries,
// .pdata function range lookup, and string-xref anchor discovery for update-resilient signatures.
#pragma once

#include "common.h"
#include "util.h"

#include <cstring>
#include <string_view>
#include <vector>

namespace opf::pat {
using util::ReadRel32;
using util::ReadUnaligned;

inline uint8_t* FindUnique(const Section& s, const Pattern& p)
{
    const auto hits = FindAll(s, p);
    return hits.size() == 1 ? hits[0] : nullptr;
}

inline uint8_t* FindUnique(const Section& s, std::string_view patText)
{
    return FindUnique(s, ParsePattern(patText));
}

inline uint8_t* FindUniqueCallable(const Section& s, const Pattern& p, const char* tag, size_t readFrom = SIZE_MAX)
{
    const auto hits = FindAllCallable(s, p, tag, readFrom);
    return hits.size() == 1 ? hits[0] : nullptr;
}

inline uint8_t* FindUniqueCallable(const Section& s, std::string_view patText, const char* tag, size_t readFrom = SIZE_MAX)
{
    return FindUniqueCallable(s, ParsePattern(patText), tag, readFrom);
}

// Decode direct x64 CALL (E8 rel32) or JMP (E9 rel32). Returns nullptr if opcode does not match.
inline uint8_t* FollowCall(const uint8_t* insn) noexcept
{
    if (!insn || insn[0] != 0xE8) return nullptr;
    return ReadRel32(insn + 1);
}

inline uint8_t* FollowRelJmp(const uint8_t* insn) noexcept
{
    if (!insn || insn[0] != 0xE9) return nullptr;
    return ReadRel32(insn + 1);
}

// Find every E8 rel32 call inside [begin, end) whose target equals `target`.
inline std::vector<uint8_t*> FindCallsInRange(const uint8_t* begin, const uint8_t* end, const uint8_t* target)
{
    std::vector<uint8_t*> out;
    if (!begin || !end || !target || end - begin < 5) return out;
    for (const uint8_t* p = begin; p + 5 <= end; ++p) {
        if (p[0] == 0xE8 && ReadRel32(p + 1) == target) {
            out.push_back(const_cast<uint8_t*>(p));
        }
    }
    return out;
}

inline std::vector<uint8_t*> FindAllCallsTo(const Section& s, const uint8_t* target)
{
    return FindCallsInRange(s.begin, s.end, target);
}

inline uint8_t* FindUniqueCallTo(const Section& s, const uint8_t* target)
{
    const auto hits = FindAllCallsTo(s, target);
    return hits.size() == 1 ? hits[0] : nullptr;
}

// Exact .pdata RUNTIME_FUNCTION bounds [outBegin, outEnd) containing `codeAddr` (O(log N) binary search).
inline bool FunctionRange(const GameModule& game, const uint8_t* codeAddr,
                          const uint8_t** outBegin, const uint8_t** outEnd) noexcept
{
    if (!game.base || !codeAddr || codeAddr < game.base || codeAddr >= game.base + game.sizeOfImage) return false;
    const auto* dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(game.base);
    if (dos->e_magic != IMAGE_DOS_SIGNATURE) return false;
    const auto* nt = reinterpret_cast<const IMAGE_NT_HEADERS64*>(game.base + dos->e_lfanew);
    if (nt->Signature != IMAGE_NT_SIGNATURE) return false;
    const IMAGE_DATA_DIRECTORY& dir = nt->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_EXCEPTION];
    if (!dir.VirtualAddress || dir.Size < sizeof(RUNTIME_FUNCTION)) return false;

    const auto* table = reinterpret_cast<const RUNTIME_FUNCTION*>(game.base + dir.VirtualAddress);
    const size_t count = dir.Size / sizeof(RUNTIME_FUNCTION);
    const uint32_t rva = static_cast<uint32_t>(codeAddr - game.base);

    size_t lo = 0, hi = count;
    while (lo < hi) {
        const size_t mid = lo + (hi - lo) / 2;
        if (rva < table[mid].BeginAddress) hi = mid;
        else if (rva >= table[mid].EndAddress) lo = mid + 1;
        else {
            if (outBegin) *outBegin = game.base + table[mid].BeginAddress;
            if (outEnd) *outEnd = game.base + table[mid].EndAddress;
            return true;
        }
    }
    return false;
}

// Locate an exact null-terminated ASCII or UTF-16LE string literal inside `.rdata`.
inline const uint8_t* FindAsciiString(const Section& rdata, std::string_view s) noexcept
{
    if (!rdata.begin || !rdata.end || s.empty()) return nullptr;
    const size_t need = s.size() + 1;
    if (static_cast<size_t>(rdata.end - rdata.begin) < need) return nullptr;
    const uint8_t* p = rdata.begin;
    const uint8_t* const last = rdata.end - need;
    while (p <= last) {
        const void* hit = std::memchr(p, static_cast<unsigned char>(s[0]), static_cast<size_t>(last - p + 1));
        if (!hit) return nullptr;
        const auto* c = static_cast<const uint8_t*>(hit);
        if (std::memcmp(c, s.data(), s.size()) == 0 && c[s.size()] == 0) {
            if (c == rdata.begin || c[-1] == 0) return c;
        }
        p = c + 1;
    }
    return nullptr;
}

inline const uint8_t* FindWideString(const Section& rdata, std::wstring_view s) noexcept
{
    if (!rdata.begin || !rdata.end || s.empty()) return nullptr;
    const size_t byteLen = s.size() * sizeof(wchar_t);
    const size_t need = byteLen + sizeof(wchar_t);
    if (static_cast<size_t>(rdata.end - rdata.begin) < need) return nullptr;
    const uint8_t b0 = static_cast<uint8_t>(s[0] & 0xFF);
    const uint8_t* p = rdata.begin;
    const uint8_t* const last = rdata.end - need;
    while (p <= last) {
        const void* hit = std::memchr(p, b0, static_cast<size_t>(last - p + 1));
        if (!hit) return nullptr;
        const auto* c = static_cast<const uint8_t*>(hit);
        if ((reinterpret_cast<uintptr_t>(c) & 1u) == 0 &&
            std::memcmp(c, s.data(), byteLen) == 0 &&
            ReadUnaligned<uint16_t>(c + byteLen) == 0) {
            if (c - rdata.begin < 2 || ReadUnaligned<uint16_t>(c - 2) == 0) return c;
        }
        p = c + 1;
    }
    return nullptr;
}

// Find all RIP-relative `LEA reg, [rip + disp32]` (48/4C 8D (mod=00, rm=101) disp32) instructions in `.text`
// referencing `targetAddr` (e.g. a string literal or CVar/log anchor). Ideal update-resilient function anchor!
inline std::vector<uint8_t*> FindRipLeaXrefs(const Section& text, const uint8_t* targetAddr)
{
    std::vector<uint8_t*> out;
    if (!text.begin || !text.end || !targetAddr || text.end - text.begin < 7) return out;
    const uint8_t* p = text.begin;
    const uint8_t* const last = text.end - 7;
    for (; p <= last; ++p) {
        if ((p[0] == 0x48 || p[0] == 0x4C) && p[1] == 0x8D && (p[2] & 0xC7) == 0x05) {
            if (ReadRel32(p + 3) == targetAddr) {
                out.push_back(const_cast<uint8_t*>(p));
            }
        }
    }
    return out;
}

inline std::vector<uint8_t*> ScanStringXrefs(const GameModule& game, std::string_view asciiStr)
{
    const uint8_t* s = FindAsciiString(game.rdata, asciiStr);
    return s ? FindRipLeaXrefs(game.text, s) : std::vector<uint8_t*>{};
}

inline std::vector<uint8_t*> ScanWideStringXrefs(const GameModule& game, std::wstring_view wideStr)
{
    const uint8_t* s = FindWideString(game.rdata, wideStr);
    return s ? FindRipLeaXrefs(game.text, s) : std::vector<uint8_t*>{};
}

}  // namespace opf::pat
