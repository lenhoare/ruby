// ruby-info: print a GGUF's metadata and a tensor summary. Usage: ruby-info model.gguf [--tensors] [--grep TEXT]
#include <cstdio>
#include <cstring>
#include <map>
#include <string>

#include "../src/gguf.hpp"
#include "../src/placement.hpp"

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: ruby-info model.gguf [--tensors] [--grep TEXT]\n"); return 2; }
    bool all_tensors = false;
    std::string grep, profile;
    double plan_gib = -1;
    for (int i = 2; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--tensors")) all_tensors = true;
        else if (!std::strcmp(argv[i], "--grep") && i + 1 < argc) grep = argv[++i];
        else if (!std::strcmp(argv[i], "--plan") && i + 1 < argc) plan_gib = std::atof(argv[++i]);
        else if (!std::strcmp(argv[i], "--profile") && i + 1 < argc) profile = argv[++i];
    }
    try {
        ruby::Gguf g(argv[1]);
        if (plan_gib >= 0) {   // expert placement for a VRAM budget (trunk layers; the MTP layer is listed apart)
            const int nl = (int) g.i64("qwen4exp.block_count") - (int) g.i64("qwen4exp.nextn_predict_layers", 0);
            const int ne = (int) g.i64("qwen4exp.expert_count");
            const auto lay = ruby::expert_layout(g, nl, ne);
            const auto rank = profile.empty() ? ruby::uniform_ranking(nl, ne) : ruby::read_strata_profile(profile, nl, ne);
            const auto p = ruby::place_experts(lay, rank, (uint64_t) (plan_gib * 1073741824.0));
            uint64_t all = 0;
            for (int l = 0; l < nl; ++l) all += lay.bytes_per_expert[l] * ne;
            std::printf("budget %.2f GiB: %d of %d experts in VRAM (%.2f of %.2f GiB), ranking from %s\n", plan_gib, p.n_slots(),
                        nl * ne, p.arena_bytes / 1073741824.0, all / 1073741824.0, profile.empty() ? "layer order" : profile.c_str());
            for (int l = 0; l < nl; ++l) {
                int n = 0;
                for (int e = 0; e < ne; ++e) n += p.slot_of(l, e) >= 0;
                std::printf("  layer %2d: %3d / %d resident, %.3f MiB an expert\n", l, n, ne, lay.bytes_per_expert[l] / 1048576.0);
            }
            return 0;
        }
        std::printf("files: %d\n", g.n_files());
        for (const auto& [k, v] : g.kv()) {
            if (k.rfind("tokenizer.ggml.", 0) == 0 && k != "tokenizer.ggml.model" && k != "tokenizer.ggml.pre" &&
                k.find("token_id") == std::string::npos && k.find("add_") == std::string::npos) {
                std::printf("%s = %s\n", k.c_str(), g.value_str(k, 3).c_str());
                continue;
            }
            if (k == "tokenizer.chat_template") { std::printf("%s = <%zu chars>\n", k.c_str(), g.str(k).size()); continue; }
            std::printf("%s = %s\n", k.c_str(), g.value_str(k, 48).c_str());
        }
        std::map<std::string, std::pair<int, double>> by_type;
        double total = 0;
        for (const auto& t : g.tensors()) {
            auto& e = by_type[ruby::gtype_name(t.type)];
            e.first++;
            e.second += (double) t.nbytes;
            total += (double) t.nbytes;
        }
        std::printf("\ntensors: %zu, %.2f GiB\n", g.tensors().size(), total / (1 << 30));
        for (const auto& [n, e] : by_type) std::printf("  %-8s %5d  %8.3f GiB\n", n.c_str(), e.first, e.second / (1 << 30));
        std::printf("\n");
        for (const auto& t : g.tensors()) {
            const bool sample = t.name.rfind("blk.", 0) != 0 || t.name.find("blk.0.") == 0 || t.name.find("blk.3.") == 0 ||
                                t.name.find("blk.40.") == 0;
            if (!all_tensors && !sample) continue;
            if (!grep.empty() && t.name.find(grep) == std::string::npos) continue;
            std::printf("  %-44s %-8s [", t.name.c_str(), ruby::gtype_name(t.type));
            for (size_t i = 0; i < t.ne.size(); ++i) std::printf("%s%lld", i ? ", " : "", (long long) t.ne[i]);
            std::printf("]  %.2f MiB\n", t.nbytes / 1048576.0);
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ruby-info: %s\n", e.what());
        return 1;
    }
    return 0;
}
