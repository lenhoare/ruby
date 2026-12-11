// Reader for Strata's STRATA_ROUTE_DUMP text: one line per (verify window, layer): "layer n_tokens n_distinct n_miss |
// expert:rows:flag ...", flag 1 resident, 0 miss, 2 tail-skipped. A layer number not above the previous starts a window.
#pragma once

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "expert_policy.hpp"

namespace ruby {

struct LayerWin {
    int layer = 0;
    std::vector<ruby::Routed> routed;
    std::vector<uint8_t> strata_res;   // the dump's flag per routed expert: 1 resident, 0 miss, 2 tail-skipped
};
using Window = std::vector<LayerWin>;

inline std::vector<Window> read_route_dump(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("cannot open " + path);
    std::vector<Window> wins;
    std::string ln;
    int prev = 1 << 30;
    while (std::getline(f, ln)) {
        const size_t bar = ln.find('|');
        if (bar == std::string::npos) continue;
        std::istringstream h(ln.substr(0, bar)), r(ln.substr(bar + 1));
        LayerWin lw;
        int nt, nd, nm;
        h >> lw.layer >> nt >> nd >> nm;
        std::string it;
        while (r >> it) {
            int e, rows, res;
            if (std::sscanf(it.c_str(), "%d:%d:%d", &e, &rows, &res) != 3) throw std::runtime_error("bad item " + it);
            lw.routed.push_back({e, rows});
            lw.strata_res.push_back((uint8_t) res);
        }
        if (lw.layer <= prev) wins.emplace_back();
        prev = lw.layer;
        wins.back().push_back(std::move(lw));
    }
    return wins;
}

}  // namespace ruby
