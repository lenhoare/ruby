#include "placement.hpp"

#include <cstdio>
#include <cstring>
#include <stdexcept>

#include "gguf.hpp"

namespace ruby {

ExpertLayout expert_layout(const Gguf& g, int n_layers, int n_expert) {
    ExpertLayout lay;
    lay.n_layers = n_layers;
    lay.n_expert = n_expert;
    for (int il = 0; il < n_layers; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        uint64_t b = 0;
        for (const char* n : {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"}) {
            const GTensor& t = g.get(p + n);
            if (t.ne.size() != 3 || t.ne[2] != n_expert) throw std::runtime_error("placement: unexpected shape of " + t.name);
            b += t.nbytes / n_expert;
        }
        lay.bytes_per_expert.push_back(b);
    }
    return lay;
}

Ranking read_strata_profile(const std::string& path, int n_layers, int n_expert) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("profile: cannot open " + path);
    auto rd = [&](void* p, size_t n) {
        if (std::fread(p, 1, n, f) != n) { std::fclose(f); throw std::runtime_error("profile: truncated " + path); }
    };
    char magic[4];
    uint32_t h[5];
    rd(magic, 4);
    rd(h, sizeof h);
    if (std::memcmp(magic, "STRP", 4) != 0 || h[0] != 1) { std::fclose(f); throw std::runtime_error("profile: not a version 1 STRP file: " + path); }
    if ((int) h[1] != n_layers || (int) h[2] != n_expert) {
        std::fclose(f);
        throw std::runtime_error("profile: " + path + " is for " + std::to_string(h[1]) + "x" + std::to_string(h[2]) + " experts");
    }
    Ranking r(h[4]);
    for (auto& [l, e] : r) {
        uint16_t v[2];
        rd(v, sizeof v);
        if (v[0] >= n_layers || v[1] >= n_expert) { std::fclose(f); throw std::runtime_error("profile: pair out of range in " + path); }
        l = v[0];
        e = v[1];
    }
    std::fclose(f);
    return r;
}

Ranking uniform_ranking(int n_layers, int n_expert) {
    Ranking r;
    for (int l = 0; l < n_layers; ++l)
        for (int e = 0; e < n_expert; ++e) r.emplace_back(l, e);
    return r;
}

Placement place_experts(const ExpertLayout& lay, const Ranking& ranking, uint64_t budget_bytes) {
    Placement p;
    p.n_layers = lay.n_layers;
    p.n_expert = lay.n_expert;
    p.slot.assign((size_t) lay.n_layers * lay.n_expert, -1);
    constexpr uint64_t kAlign = 256;
    for (const auto& [l, e] : ranking) {
        if (l < 0 || l >= lay.n_layers || e < 0 || e >= lay.n_expert) continue;
        int32_t& s = p.slot[(size_t) l * lay.n_expert + e];
        if (s >= 0) continue;   // listed twice
        const uint64_t b = (lay.bytes_per_expert[l] + kAlign - 1) / kAlign * kAlign;
        if (p.arena_bytes + b > budget_bytes) continue;
        s = (int32_t) p.slot_offset.size();
        p.slot_offset.push_back(p.arena_bytes);
        p.arena_bytes += b;
    }
    return p;
}

}  // namespace ruby
