#include "expert_policy.hpp"

#include <algorithm>
#include <utility>

namespace ruby {

ExpertPolicy::ExpertPolicy(int n_layers, int n_expert, const Ranking& ranking, int n_slots, const PolicyParams& p)
    : nl_(n_layers), ne_(n_expert), p_(p) {
    res_.assign((size_t) nl_ * ne_, -1);
    usage_.assign((size_t) nl_ * ne_, 0.0f);
    fetch_avail_.assign(nl_, 0);
    in_flight_.assign((size_t) nl_ * ne_, 0);
    mark_.assign(ne_, 0);
    int32_t s = 0;
    for (const auto& [l, e] : ranking) {
        if (s >= n_slots) break;
        if (l < 0 || l >= nl_ || e < 0 || e >= ne_ || res_[(size_t) l * ne_ + e] >= 0) continue;
        res_[(size_t) l * ne_ + e] = s++;
    }
}

void ExpertPolicy::dispatch(int l, const std::vector<Routed>& in, std::vector<Where>& out) {
    const size_t lb = (size_t) l * ne_;
    float* use = usage_.data() + lb;
    for (const Routed& r : in) use[r.expert] += (float) r.rows;
    const int nd = (int) in.size();
    int nmiss = 0;
    for (const Routed& r : in) nmiss += res_[lb + r.expert] < 0;
    int m = (nmiss * p_.pcie_num) >> 8;
    // the PCIe share: the most-used misses (stable: routing order breaks ties)
    std::vector<int> mq;
    for (int q = 0; q < nd; ++q)
        if (res_[lb + in[q].expert] < 0) mq.push_back(q);
    std::stable_sort(mq.begin(), mq.end(), [&](int a, int b) { return use[in[a].expert] > use[in[b].expert]; });
    if (p_.budget && nmiss > 0) {
        // rows left on the CPU when the first k misses go to PCIe
        std::vector<int> cpu_rows(nmiss + 1, 0);
        for (int k = nmiss - 1; k >= 0; --k) cpu_rows[k] = cpu_rows[k + 1] + in[mq[k]].rows;
        int best = 0;
        float best_x = 1e30f;
        for (int k = 0; k <= nmiss; ++k) {
            const float fin = std::max(est_cpu_us(l, cpu_rows[k]), est_pcie_us(l, k));
            const float x = std::max(0.0f, fin - p_.window_us);
            if (x < best_x || (x == best_x && p_.prefer_pcie)) { best_x = x; best = k; }
        }
        m = best;
        est_exposed_us += best_x;
    }
    std::vector<uint8_t> pick(nd, 0);
    for (int j = 0; j < m && j < (int) mq.size(); ++j) pick[mq[j]] = 1;
    out.assign(nd, Where::Cpu);
    std::vector<int> fetched;   // q of the streamed experts, in routing order
    for (int q = 0; q < nd; ++q) {
        if (res_[lb + in[q].expert] >= 0) out[q] = Where::Vram;
        else if (pick[q]) { out[q] = Where::Pcie; fetched.push_back(q); }
    }
    if (fetched.empty()) return;
    fetch_avail_[l] = 1;
    // fetch admission: each fetched expert (most-used first) against the next least-used resident one not routed now
    for (const Routed& r : in) mark_[r.expert] = 1;
    std::vector<int> cq;
    for (int q : fetched)
        if (use[in[q].expert] >= p_.fetch_min && !in_flight_[lb + in[q].expert]) cq.push_back(q);
    std::stable_sort(cq.begin(), cq.end(), [&](int a, int b) { return use[in[a].expert] > use[in[b].expert]; });
    const int nc = (int) cq.size();
    std::vector<int32_t> vic;
    for (int32_t e = 0; e < ne_ && nc > 0; ++e) {
        if (res_[lb + e] < 0 || mark_[e]) continue;
        if ((int) vic.size() < nc) vic.push_back(e);
        else if (use[e] < use[vic.back()]) vic.back() = e;
        else continue;
        for (int j = (int) vic.size() - 1; j > 0 && use[vic[j]] < use[vic[j - 1]]; --j) std::swap(vic[j], vic[j - 1]);
    }
    for (int j = 0; j < nc && j < (int) vic.size(); ++j) {
        const int32_t e = in[cq[j]].expert, v = vic[j];
        if (use[e] < use[v] + p_.fetch_margin) break;
        const int32_t s = res_[lb + v];
        res_[lb + v] = -1;
        res_[lb + e] = s;
        ++fetch_admitted;
    }
    for (const Routed& r : in) mark_[r.expert] = 0;
}

float ExpertPolicy::est_cpu_us(int l, int rows) const {
    if (rows <= 0) return 0.0f;
    const PolicyParams::LayerCost c = l < (int) p_.cost.size() ? p_.cost[l] : PolicyParams::LayerCost{};
    return c.cpu_fixed + c.cpu_row * (float) rows;
}
float ExpertPolicy::est_pcie_us(int l, int m) const {
    const PolicyParams::LayerCost c = l < (int) p_.cost.size() ? p_.cost[l] : PolicyParams::LayerCost{};
    return (float) m * (c.pcie_expert + p_.stage_us);
}

void ExpertPolicy::land(size_t i) {
    const Pending& pd = pending_[i];
    int32_t& r = res_[(size_t) pd.layer * ne_ + pd.in];
    if (r < 0) { r = pd.slot; ++tier_landed; }
    in_flight_[(size_t) pd.layer * ne_ + pd.in] = 0;
}

void ExpertPolicy::tick() {
    ++win_;
    for (size_t i = 0; i < pending_.size();)
        if (pending_[i].due <= win_) { land(i); pending_[i] = pending_.back(); pending_.pop_back(); }
        else ++i;
    if (!pending_.empty()) return;   // the previous round's copies are still in flight
    if (win_ - last_ < p_.adapt_every) return;
    last_ = win_;
    choose_swaps();
    if (p_.swap_lag == 0) {
        for (size_t i = 0; i < pending_.size(); ++i) land(i);
        pending_.clear();
    }
}

void ExpertPolicy::choose_swaps() {
    const std::vector<float> snap = usage_;
    for (float& v : usage_) v *= p_.adapt_decay;
    struct Swap { float gain; int32_t layer, in, out; };
    std::vector<Swap> swaps;
    std::vector<std::pair<float, int32_t>> cand, vict;
    for (int l = 0; l < nl_; ++l) {
        const bool fetched = fetch_avail_[l] != 0;   // every blob is pinned here, so a fetched layer has no candidates
        fetch_avail_[l] = 0;
        cand.clear();
        vict.clear();
        const float* u = snap.data() + (size_t) l * ne_;
        const int32_t* r = res_.data() + (size_t) l * ne_;
        for (int32_t e = 0; e < ne_; ++e) {
            if (r[e] < 0) { if (u[e] >= p_.adapt_cand_min && !fetched) cand.emplace_back(u[e], e); }
            else vict.emplace_back(u[e], e);
        }
        if (cand.empty() || vict.empty()) continue;
        // the same std::sort / std::partial_sort as Strata (same library, so the same order among ties)
        std::sort(cand.begin(), cand.end(), [](auto& a, auto& b) { return a.first > b.first; });
        const size_t nc = std::min(cand.size(), vict.size());
        std::partial_sort(vict.begin(), vict.begin() + (ptrdiff_t) nc, vict.end(), [](auto& a, auto& b) { return a.first < b.first; });
        for (size_t i = 0; i < nc; ++i) {
            if (cand[i].first < vict[i].first + p_.adapt_min_gain) break;
            swaps.push_back({cand[i].first - vict[i].first, (int32_t) l, cand[i].second, vict[i].second});
        }
    }
    std::sort(swaps.begin(), swaps.end(), [](const Swap& a, const Swap& b) { return a.gain > b.gain; });
    if ((int) swaps.size() > p_.adapt_swaps) swaps.resize((size_t) p_.adapt_swaps);
    for (const Swap& s : swaps) {   // the evicted expert leaves now; the new one lands swap_lag windows later
        const size_t out = (size_t) s.layer * ne_ + s.out, in = (size_t) s.layer * ne_ + s.in;
        const int32_t slot = res_[out];
        res_[out] = -1;
        in_flight_[in] = 1;
        pending_.push_back({s.layer, s.in, slot, win_ + p_.swap_lag});
        new_copies.push_back({s.layer, s.in, slot});
        ++tier_swaps;
    }
}

}  // namespace ruby
