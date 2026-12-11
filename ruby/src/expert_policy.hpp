// ruby.cpp expert policy: Strata's placement and swap rules, ported like-for-like as the baseline (Strata is MIT;
// engine/src/core/expert_source.cpp expert_pool_dispatch_multi and src/program/generate.cpp's adaptive tier).
//
// Per layer of every verify window (dispatch):
//   usage[l][e] += 1 per routed entry;
//   the distinct missed experts: the PCIe share m = nmiss * pcie_num / 256 of them, the most-used first, are read by
//   the GPU from pinned host RAM; the rest go to the CPU pool;
//   fetch admission: a streamed expert with usage >= fetch_min takes the slot of the least-used resident expert this
//   window does not route, if it leads it by >= fetch_margin.
// Every adapt_every windows (tick): usage is snapshotted and decayed; per layer the most-used missing experts
// (usage >= 2, layers the PCIe share fetched since the last round skipped) replace the least-used resident ones while
// they lead by adapt_min_gain; at most adapt_swaps a round, biggest gain first. The evicted experts leave at once; the
// new ones become resident swap_lag windows later (Strata copies them on a background job).
#pragma once

#include <cstdint>
#include <vector>

#include "placement.hpp"

namespace ruby {

struct PolicyParams {
    int pcie_num = 141;          // of 256: Strata's pcie_frac 0.55 on this card's 24.6 GB/s link
    float fetch_min = 1.0f, fetch_margin = 0.5f;
    int adapt_every = 2, adapt_swaps = 192;
    float adapt_decay = 0.92f, adapt_min_gain = 1.5f, adapt_cand_min = 2.0f;
    int swap_lag = 1;            // windows between choosing a swap and its expert being resident

    // ruby's per-layer budget (instead of the fixed PCIe share): the misses are split so the later of the CPU's and
    // the PCIe stream's finish, counted from the router, is least; finishing inside window_us (the GPU's own work for
    // the layer: shared + resident experts) costs nothing, so among splits that fit, prefer_pcie picks the most PCIe
    // (more fetch admissions), else the least. Costs per layer: CPU = cpu_fixed + cpu_row * rows (an expert serving
    // two of the window's tokens is two rows); PCIe = n * (pcie_expert + stage) (copies serialize on the link).
    bool budget = false;
    float window_us = 100.0f, stage_us = 5.0f;
    bool prefer_pcie = true;
    struct LayerCost { float cpu_fixed = 35.0f, cpu_row = 90.0f, pcie_expert = 45.0f; };
    std::vector<LayerCost> cost;   // per layer; empty = the defaults
};

// one routed expert of a layer-window: the distinct experts in routing order, with how many entries route each
struct Routed { int32_t expert; int32_t rows; };

enum class Where : int8_t { Vram = 0, Pcie = 1, Cpu = 2 };

class ExpertPolicy {
public:
    // residency starts as the first n_slots pairs of the ranking (Strata's pre-fill)
    ExpertPolicy(int n_layers, int n_expert, const Ranking& ranking, int n_slots, const PolicyParams& p);

    bool resident(int l, int e) const { return res_[(size_t) l * ne_ + e] >= 0; }
    int32_t slot(int l, int e) const { return res_[(size_t) l * ne_ + e]; }
    // decides where each routed expert of layer l runs this window (out[i] for in[i]) and applies fetch admission
    void dispatch(int l, const std::vector<Routed>& in, std::vector<Where>& out);
    // between windows: the adaptive tier's clock (call once after each window's 40 layers)
    void tick();

    // tier swaps chosen by tick(): the expert to copy into its slot before it lands (swap_lag windows later). The
    // engine drains this and schedules the copies; the policy itself only models residency.
    struct Copy { int32_t layer, expert, slot; };
    std::vector<Copy> new_copies;
    // counters
    int64_t fetch_admitted = 0, tier_swaps = 0, tier_landed = 0;
    double est_exposed_us = 0;   // budget mode: the cost model's exposed time, summed over dispatches
    // the cost model's finish times (from the router) of a split: misses q in order, the first m to PCIe
    float est_cpu_us(int l, int rows) const;
    float est_pcie_us(int l, int m) const;

private:
    void choose_swaps();
    void land(size_t i);
    int nl_, ne_;
    PolicyParams p_;
    std::vector<int32_t> res_;        // slot or -1
    std::vector<float> usage_;
    std::vector<uint8_t> fetch_avail_, in_flight_, mark_;
    struct Pending { int32_t layer, in, slot; int64_t due; };
    std::vector<Pending> pending_;
    int64_t win_ = 0, last_ = 0;
};

}  // namespace ruby
