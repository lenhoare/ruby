// ruby-mtpcheck: ruby's MTP head against a ruby-oracle --mtp dump (llama.cpp's draft-mtp catch-up schedule).
// Feeds the dump's token stream to the trunk; after each trunk step p, runs the MTP head on (token p+1, h_p) at p+1
// (and on (token 0, h = 0) at 0), as the oracle did. Compares the trunk's h_nextn and every MTP intermediate the dump
// holds at the dumped positions, and the MTP top-1 at every position (mismatches listed with llama.cpp's top-2 gap).
//
// Usage: ruby-mtpcheck model.gguf dump_dir [--numerics llama|native] [--profile file] [--expert-gib G] [--tie 0.01]
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "../src/forward.hpp"
#include "../src/model.hpp"
#include "../src/oracle_dump.hpp"

namespace {

struct Cmp { double rel = 0, cos = 0; };
Cmp compare(const float* a, const float* b, int64_t n) {
    double md = 0, mr = 0, ab = 0, aa = 0, bb = 0;
    for (int64_t i = 0; i < n; ++i) {
        md = std::max(md, (double) std::fabs(a[i] - b[i]));
        mr = std::max(mr, (double) std::fabs(b[i]));
        ab += (double) a[i] * b[i];
        aa += (double) a[i] * a[i];
        bb += (double) b[i] * b[i];
    }
    return {mr > 0 ? md / mr : md, ab / std::sqrt(std::max(aa * bb, 1e-300))};
}

std::vector<std::vector<std::string>> read_tsv(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("cannot read " + path);
    std::vector<std::vector<std::string>> rows;
    std::string line;
    std::getline(f, line);
    while (std::getline(f, line)) {
        std::vector<std::string> r;
        std::stringstream ss(line);
        std::string c;
        while (std::getline(ss, c, '\t')) r.push_back(c);
        rows.push_back(r);
    }
    return rows;
}

int argmax(const std::vector<float>& v) { return (int) (std::max_element(v.begin(), v.end()) - v.begin()); }

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: ruby-mtpcheck model.gguf dump_dir [--numerics llama|native] [--profile f] [--expert-gib G] [--tie t]\n");
        return 2;
    }
    const std::string model = argv[1], dir = argv[2];
    ruby::Numerics num = ruby::Numerics::Llama;
    std::string profile;
    double expert_gib = -1, tie = 1e-2;
    for (int i = 3; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string { return i + 1 < argc ? argv[++i] : ""; };
        if (a == "--numerics") num = next() == "native" ? ruby::Numerics::Native : ruby::Numerics::Llama;
        else if (a == "--profile") profile = next();
        else if (a == "--expert-gib") expert_gib = std::atof(next().c_str());
        else if (a == "--tie") tie = std::atof(next().c_str());
        else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }
    try {
        const auto toks = read_tsv(dir + "/tokens.tsv");
        const auto mrows = read_tsv(dir + "/mtp.tsv");
        ruby::OracleDump dt(dir + "/dump.bin"), dm(dir + "/dump_mtp.bin");
        std::map<int, std::vector<std::string>> mref;   // pos -> mtp.tsv row
        for (auto& r : mrows) mref[std::atoi(r[0].c_str())] = r;
        std::vector<int> seq;
        for (auto& r : toks) seq.push_back(std::atoi(r[1].c_str()));
        const int n = (int) seq.size();

        ruby::ModelOptions mo;
        mo.path = model;
        mo.expert_profile = profile;
        mo.expert_gib = expert_gib;
        ruby::Model m(mo);
        const ruby::HParams& hp = m.hp();
        ruby::Forward F(m, num, n + 8, 6);

        std::map<std::string, std::vector<float>> got;   // the probes of the current MTP call
        std::map<std::string, int> occ;
        F.probe = [&](const std::string& name, int o, const float* d, int64_t cnt) {
            std::vector<float> v(cnt);
            cudaMemcpy(v.data(), d, cnt * 4, cudaMemcpyDeviceToHost);
            got[name + "#" + std::to_string(o)] = std::move(v);
        };
        int agree = 0, total = 0, ties = 0, bad = 0;
        double worst_rel = 0;
        bool forced = false;
        float* hdev = nullptr;
        cudaMalloc(&hdev, (size_t) hp.hc_dim() * 4);
        auto run = [&](int q, const float* h) {
            // teacher forcing: llama.cpp's own trunk h_{q-1} where the dump has it, so only the MTP head is compared
            forced = false;
            if (q > 0)
                if (const ruby::DumpRec* r = dt.find(q - 1, "h_nextn")) {
                    cudaMemcpy(hdev, r->f(), (size_t) r->n() * 4, cudaMemcpyHostToDevice);
                    h = hdev;
                    forced = true;
                }
            got.clear();
            const bool dump = dm.count(q, "mtp_logits") > 0;
            if (!dump) F.probe = nullptr;
            else F.probe = [&](const std::string& name, int o, const float* d, int64_t cnt) {
                std::vector<float> v(cnt);
                cudaMemcpy(v.data(), d, cnt * 4, cudaMemcpyDeviceToHost);
                got[name + "#" + std::to_string(o)] = std::move(v);
            };
            F.mtp(seq[q], q, h);
            const auto lg = F.mtp_logits_host();
            const int a = argmax(lg);
            auto it = mref.find(q);
            if (it != mref.end()) {
                const int ref = std::atoi(it->second[3].c_str());
                const double gap = std::atof(it->second[4].c_str()) - std::atof(it->second[6].c_str());
                ++total;
                if (a == ref) ++agree;
                else if (gap <= tie) { ++ties; std::printf("  pos %3d: tie  ruby %d llama %d (gap %.4f)\n", q, a, ref, gap); }
                else { ++bad; std::printf("  pos %3d: MISMATCH ruby %d llama %d (gap %.4f)\n", q, a, ref, gap); }
            }
            if (!dump) return;
            std::printf("  pos %3d MTP intermediates (h from %s):\n", q, forced ? "llama.cpp" : "ruby");
            auto chk = [&](const std::string& rname, const std::string& gname, int64_t cmp_n) {
                const int c = dm.count(q, rname);
                if (!c) { std::printf("    %-16s (not in dump)\n", rname.c_str()); return; }
                const ruby::DumpRec& r = dm.get(q, rname, c - 1);
                auto g = got.find(gname);
                if (g == got.end()) { std::printf("    %-16s (no probe)\n", rname.c_str()); return; }
                const int64_t k = std::min<int64_t>(cmp_n > 0 ? cmp_n : r.n(), (int64_t) g->second.size());
                const Cmp cm = compare(g->second.data(), r.f(), k);
                worst_rel = std::max(worst_rel, cm.rel);
                std::printf("    %-16s n=%-6lld rel %.3e  cos %.9f\n", rname.c_str(), (long long) k, cm.rel, cm.cos);
            };
            const std::string sfx = "-" + std::to_string(hp.n_layer);
            chk("mtp_hnorm" + sfx, "mtp_hnorm#0", 0);
            chk("mtp_enorm" + sfx, "mtp_enorm#0", hp.n_embd);
            chk("mtp_eh_proj" + sfx, "mtp_eh_proj#0", 0);
            chk("attn_output" + sfx, "attn_output" + sfx + "#-1", 0);
            chk("ffn_out" + sfx, "ffn_out" + sfx + "#0", 0);
            chk("h_nextn" + sfx, "h_nextn#0", 0);
            chk("result_norm", "result_norm#0", 0);
            const ruby::DumpRec& rl = dm.get(q, "mtp_logits");
            const Cmp cl = compare(lg.data(), rl.f(), rl.n());
            std::printf("    %-16s n=%-6lld rel %.3e  cos %.9f\n", "mtp_logits", (long long) rl.n(), cl.rel, cl.cos);
        };
        for (int p = 0; p < n; ++p) {
            F.probe = nullptr;
            F.step(seq[p]);
            if (const ruby::DumpRec* r = dt.find(p, "h_nextn")) {
                std::vector<float> h(r->n());
                cudaMemcpy(h.data(), F.h_last(), h.size() * 4, cudaMemcpyDeviceToHost);
                const Cmp c = compare(h.data(), r->f(), r->n());
                std::printf("pos %3d trunk h_nextn rel %.3e cos %.9f\n", p, c.rel, c.cos);
            }
            if (p == 0) run(0, nullptr);
            if (p + 1 < n) run(p + 1, F.h_last());
        }
        std::printf("MTP top-1: %d / %d agree, %d near-ties (gap <= %g), %d mismatches; worst intermediate rel %.3e\n", agree,
                    total, ties, tie, bad, worst_rel);
        return bad ? 1 : 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
