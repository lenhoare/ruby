// ruby-load: load the model the way the engine will (milestone 1 check). Usage: ruby-load model.gguf [profile] [expert GiB]
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "../src/model.hpp"

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: ruby-load model.gguf [expert-profile.bin] [expert GiB]\n"); return 2; }
    try {
        ruby::ModelOptions o;
        o.path = argv[1];
        if (argc > 2) o.expert_profile = argv[2];
        if (argc > 3) o.expert_gib = std::atof(argv[3]);
        size_t f0, tot;
        cudaMemGetInfo(&f0, &tot);
        ruby::Model m(o);
        size_t f1;
        cudaMemGetInfo(&f1, &tot);
        // read back: every 37th resident expert and every non-expert weight of a few layers, against the file
        int checked = 0, bad = 0;
        std::vector<uint8_t> buf;
        auto cmp = [&](const void* dev, const uint8_t* host, uint64_t n) {
            buf.resize(n);
            cudaMemcpy(buf.data(), dev, n, cudaMemcpyDeviceToHost);
            ++checked;
            if (std::memcmp(buf.data(), host, n) != 0) ++bad;
        };
        const auto& hp = m.hp();
        for (int il = 0, k = 0; il < hp.n_layer_all; ++il)
            for (int e = 0; e < hp.n_expert; ++e) {
                const auto d = m.expert_dev(il, e);
                if (!d.gate || (k++ % 37)) continue;
                const auto& L = m.layers()[il];
                const ruby::W* ws[3] = {&L.gate_exps, &L.up_exps, &L.down_exps};
                const void* ds[3] = {d.gate, d.up, d.down};
                for (int j = 0; j < 3; ++j) {
                    const uint64_t b = ws[j]->t->nbytes / hp.n_expert;
                    cmp(ds[j], ws[j]->host + (uint64_t) e * b, b);
                }
            }
        for (int il : {0, 1, 3, 39, 40}) {
            const auto& L = m.layers()[il];
            for (const ruby::W* w : {&L.hc_attn_norm, &L.hc_attn_down_inject, &L.hc_ffn_up, &L.qkv_gate, &L.ssm_out, &L.wq, &L.wo,
                                     &L.ple_key, &L.gate_inp, &L.down_shexp, &L.eh_proj})
                if (*w && w->dev) cmp(w->dev, w->host, w->t->nbytes);
        }
        cmp(m.output().dev, m.output().host, m.output().t->nbytes);
        std::printf("read-back check: %d pieces, %d differ\n", checked, bad);
        std::printf("VRAM: %.2f GiB free before, %.2f GiB after (of %.2f)\n", f0 / 1073741824.0, f1 / 1073741824.0, tot / 1073741824.0);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ruby-load: %s\n", e.what());
        return 1;
    }
    return 0;
}
