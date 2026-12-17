#include "platform.hpp"

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <shellapi.h>
#include <winternl.h>
#else
#include <unistd.h>
#endif

#include <algorithm>
#include <map>

namespace ruby {

std::vector<std::string> utf8_args(int argc, char** argv) {
    std::vector<std::string> out;
#ifdef _WIN32
    int n = 0;
    wchar_t** w = CommandLineToArgvW(GetCommandLineW(), &n);
    if (w) {
        for (int i = 0; i < n; ++i) {
            const int len = WideCharToMultiByte(CP_UTF8, 0, w[i], -1, nullptr, 0, nullptr, nullptr);
            std::string s(len > 0 ? len - 1 : 0, '\0');
            if (len > 1) WideCharToMultiByte(CP_UTF8, 0, w[i], -1, s.data(), len, nullptr, nullptr);
            out.push_back(std::move(s));
        }
        LocalFree(w);
        return out;
    }
#endif
    for (int i = 0; i < argc; ++i) out.emplace_back(argv[i]);
    return out;
}

void utf8_console() {
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);
#endif
}

HostMem host_mem() {
    HostMem m;
#ifdef _WIN32
    MEMORYSTATUSEX s{};
    s.dwLength = sizeof s;
    if (GlobalMemoryStatusEx(&s)) {
        m.free_mb = (long long)(s.ullAvailPhys >> 20);
        m.total_mb = (long long)(s.ullTotalPhys >> 20);
    }
#else
    const long page = sysconf(_SC_PAGESIZE), avail = sysconf(_SC_AVPHYS_PAGES), total = sysconf(_SC_PHYS_PAGES);
    if (page > 0 && avail > 0 && total > 0) {
        m.free_mb = (long long)avail * page >> 20;
        m.total_mb = (long long)total * page >> 20;
    }
#endif
    return m;
}

std::vector<ProcMem> top_processes(int n) {
    std::vector<ProcMem> out;
#ifdef _WIN32
    // one system-wide query (what Task Manager reads): no handle per process, so protected ones
    // such as the WSL VM (vmmemWSL) are counted too
    using Query = LONG(WINAPI*)(SYSTEM_INFORMATION_CLASS, PVOID, ULONG, PULONG);
    const auto query = (Query)(void*)GetProcAddress(GetModuleHandleW(L"ntdll.dll"), "NtQuerySystemInformation");
    if (!query) return out;
    std::vector<unsigned char> buf(1 << 20);
    ULONG need = 0;
    LONG st;
    while ((st = query(SystemProcessInformation, buf.data(), (ULONG)buf.size(), &need)) == (LONG)0xC0000004L)
        buf.resize(std::max<size_t>(need + (64 << 10), buf.size() * 2));   // STATUS_INFO_LENGTH_MISMATCH
    if (st < 0) return out;
    std::map<std::string, ProcMem> by_name;
    for (size_t off = 0;;) {
        const auto* e = (const SYSTEM_PROCESS_INFORMATION*)(buf.data() + off);
        if (e->ImageName.Buffer && e->ImageName.Length) {
            const int wl = e->ImageName.Length / 2;
            const int len = WideCharToMultiByte(CP_UTF8, 0, e->ImageName.Buffer, wl, nullptr, 0, nullptr, nullptr);
            std::string name(len > 0 ? len : 0, '\0');
            if (len > 0) WideCharToMultiByte(CP_UTF8, 0, e->ImageName.Buffer, wl, name.data(), len, nullptr, nullptr);
            if (name.size() > 4 && _stricmp(name.c_str() + name.size() - 4, ".exe") == 0) name.resize(name.size() - 4);
            ProcMem& p = by_name[name];
            p.name = name;
            p.count += 1;
            p.ws_mb += (long long)(e->WorkingSetSize >> 20);
            p.private_mb += (long long)(e->PrivatePageCount >> 20);
        }
        if (!e->NextEntryOffset) break;
        off += e->NextEntryOffset;
    }
    for (auto& [_, p] : by_name) out.push_back(p);
    std::sort(out.begin(), out.end(), [](const ProcMem& a, const ProcMem& b) { return a.ws_mb > b.ws_mb; });
    if ((int)out.size() > n) out.resize(std::max(n, 0));
#else
    (void)n;
#endif
    return out;
}

}  // namespace ruby
