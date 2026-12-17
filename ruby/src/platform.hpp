// small platform helpers
#pragma once

#include <string>
#include <vector>

namespace ruby {

// the command line as UTF-8 strings (Windows hands narrow argv over in the ANSI code page)
std::vector<std::string> utf8_args(int argc, char** argv);
// stdout / stderr take UTF-8 (Windows console code page set to UTF-8)
void utf8_console();
// physical memory of the whole machine in MiB, free (available) and total; {0, 0} if unknown
struct HostMem {
    long long free_mb = 0, total_mb = 0;
};
HostMem host_mem();
// the programs using the most memory, by name (one entry per program, its processes summed),
// largest resident first: ws_mb in RAM now, private_mb committed (much larger than ws_mb means
// memory paged out, often a leak); empty where unsupported
struct ProcMem {
    std::string name;
    int count = 0;
    long long ws_mb = 0, private_mb = 0;
};
std::vector<ProcMem> top_processes(int n);

}  // namespace ruby
