// ruby.cpp expert placement: which routed experts live in VRAM (a slot) and which run on the CPU.
// The plan is a ranking of (layer, expert) pairs, hottest first, filled into a byte budget. It is data, not code
// paths: the engine reads slot_of() at run time, so a later online swapper only has to rewrite the table.
#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace ruby {

class Gguf;

struct ExpertLayout {
    int n_layers = 0, n_expert = 0;
    std::vector<uint64_t> bytes_per_expert;   // per layer: gate + up + down of one expert
};
ExpertLayout expert_layout(const Gguf& g, int n_layers, int n_expert);

using Ranking = std::vector<std::pair<int32_t, int32_t>>;   // (layer, expert), hottest first

// Strata's profile file (tools/make_profile.py format): "STRP", u32 version 1, n_layers, n_expert, slots, n_ranked,
// n_ranked x (u16 layer, u16 expert), then an n_layers x n_expert i32 table. Throws on a malformed file.
Ranking read_strata_profile(const std::string& path, int n_layers, int n_expert);
// every pair in layer-major order: the fallback when there is no profile
Ranking uniform_ranking(int n_layers, int n_expert);

struct Placement {
    int n_layers = 0, n_expert = 0;
    std::vector<int32_t> slot;          // n_layers x n_expert: slot index, or -1 (the CPU computes it)
    std::vector<uint64_t> slot_offset;  // byte offset of each slot in the expert arena
    uint64_t arena_bytes = 0;
    int32_t slot_of(int layer, int expert) const { return slot[(size_t) layer * n_expert + expert]; }
    int n_slots() const { return (int) slot_offset.size(); }
};
// takes ranked pairs in order while they fit in budget_bytes (a pair that does not fit is skipped, smaller ones may follow)
Placement place_experts(const ExpertLayout& lay, const Ranking& ranking, uint64_t budget_bytes);

}  // namespace ruby
