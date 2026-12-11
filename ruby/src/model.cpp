#include "model.hpp"

#include <cuda_runtime.h>

#include "upload.hpp"

#include <chrono>
#include <cstdio>
#include <sstream>
#include <stdexcept>

namespace ruby {
namespace {

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("cuda: ") + what + ": " + cudaGetErrorString(e));
}

}  // namespace

HParams read_hparams(const Gguf& g) {
    const std::string a = g.str("general.architecture");
    if (a != "qwen4exp") throw std::runtime_error("model: architecture is " + a + ", ruby.cpp runs qwen4exp only");
    auto k = [&](const char* s) { return a + "." + s; };
    HParams h;
    h.n_embd = (int) g.i64(k("embedding_length"));
    h.n_layer_all = (int) g.i64(k("block_count"));
    h.n_layer = h.n_layer_all - (int) g.i64(k("nextn_predict_layers"), 0);
    h.n_vocab = (int) g.get("token_embd.weight").ne[1];
    h.n_head = (int) g.i64(k("attention.head_count"));
    h.n_head_kv = (int) g.i64(k("attention.head_count_kv"));
    h.head_dim = (int) g.i64(k("attention.key_length"));
    if (g.i64(k("attention.value_length")) != h.head_dim) throw std::runtime_error("model: key and value head sizes differ");
    h.rope_dims = (int) g.i64(k("rope.dimension_count"));
    const auto sec = g.arr_i64(k("rope.dimension_sections"));
    for (size_t i = 0; i < 4 && i < sec.size(); ++i) h.rope_sections[i] = (int) sec[i];
    h.rope_base = (float) g.f64(k("rope.freq_base"));
    h.eps = (float) g.f64(k("attention.layer_norm_rms_epsilon"));
    h.n_expert = (int) g.i64(k("expert_count"));
    h.n_expert_used = (int) g.i64(k("expert_used_count"));
    h.n_ff_exp = (int) g.i64(k("expert_feed_forward_length"));
    h.n_ff_shexp = (int) g.i64(k("expert_shared_feed_forward_length"));
    h.hc = (int) g.i64(k("hyper_connection.count"));
    h.hc_lr = (int) g.i64(k("hyper_connection.low_rank"));
    h.ssm_conv = (int) g.i64(k("ssm.conv_kernel"));
    h.ssm_inner = (int) g.i64(k("ssm.inner_size"));
    h.ssm_state = (int) g.i64(k("ssm.state_size"));
    h.ssm_v_heads = (int) g.i64(k("ssm.time_step_rank"));
    h.ssm_k_heads = (int) g.i64(k("ssm.group_count"));
    for (int64_t v : g.arr_i64(k("attention.recurrent_layers"))) h.recurrent.push_back((uint8_t) v);
    for (int64_t v : g.arr_i64(k("attention.compress_ratios"))) h.compress_ratio.push_back((int) v);
    if ((int) h.recurrent.size() != h.n_layer_all || (int) h.compress_ratio.size() != h.n_layer_all)
        throw std::runtime_error("model: per-layer arrays do not cover every layer");
    h.idx_heads = (int) g.i64(k("attention.indexer.head_count"));
    h.idx_dim = (int) g.i64(k("attention.indexer.key_length"));
    h.idx_top_k = (int) g.i64(k("attention.indexer.top_k"));
    const auto ple_layers = g.arr_i64(k("ple.layers"));
    if (ple_layers.size() != 1) throw std::runtime_error("model: expected exactly one PLE layer");
    h.ple_layer = (int) ple_layers[0];
    h.ple_ngram = (int) g.i64(k("ple.ngram_size"));
    h.ple_heads_per_ngram = (int) g.i64(k("ple.heads_per_ngram"));
    h.ple_heads = (h.ple_ngram - 1) * h.ple_heads_per_ngram;
    h.ple_dim = (int) g.i64(k("embedding_length_per_layer_input"));
    h.ple_conv = (int) g.i64(k("ple.conv_kernel"));
    h.ple_eos = (int32_t) g.i64(k("ple.eos_token_id"));
    for (int64_t v : g.arr_i64(k("ple.layer_multipliers"))) h.ple_mult.push_back((uint64_t) v);
    for (int64_t v : g.arr_i64(k("ple.head_offsets"))) h.ple_offset.push_back((uint64_t) v);
    for (int64_t v : g.arr_i64(k("ple.head_vocab_sizes"))) h.ple_vocab.push_back((uint64_t) v);
    if ((int) h.ple_mult.size() < h.ple_ngram || (int) h.ple_offset.size() < h.ple_heads || (int) h.ple_vocab.size() < h.ple_heads)
        throw std::runtime_error("model: PLE arrays too short");
    h.eos = (int32_t) g.i64("tokenizer.ggml.eos_token_id");
    if (h.ssm_inner != h.value_dim()) throw std::runtime_error("model: ssm.inner_size != state x v heads");
    return h;
}

std::string describe(const HParams& h) {
    int n_rec = 0;
    for (int i = 0; i < h.n_layer; ++i) n_rec += h.recurrent[i];
    std::ostringstream o;
    o << "qwen4exp: vocab " << h.n_vocab << ", embd " << h.n_embd << ", " << h.n_layer << " layers (" << n_rec << " GDN, "
      << h.n_layer - n_rec << " attention) + " << h.n_layer_all - h.n_layer << " MTP; attention " << h.n_head << "/"
      << h.n_head_kv << " heads x " << h.head_dim << ", rope " << h.rope_dims << " dims base " << h.rope_base << "; MoE "
      << h.n_expert_used << " of " << h.n_expert << " x " << h.n_ff_exp << " + shared " << h.n_ff_shexp << "; HC " << h.hc
      << " x lr " << h.hc_lr << "; GDN k " << h.ssm_k_heads << " / v " << h.ssm_v_heads << " heads x " << h.ssm_state
      << ", conv " << h.ssm_conv << "; QSA top " << h.idx_top_k << "; PLE layer " << h.ple_layer << ", " << h.ple_heads
      << " heads x " << h.ple_dim;
    return o.str();
}

W Model::bind(const std::string& name, bool required, bool upload) {
    W w;
    w.t = g_->find(name);
    if (!w.t) {
        if (required) throw std::runtime_error("model: missing tensor " + name);
        return w;
    }
    w.host = g_->data(*w.t);
    if (upload) {
        void* d = nullptr;
        ck(cudaMalloc(&d, w.t->nbytes), ("allocating " + name).c_str());
        allocs_.push_back(d);
        up_->tensor(*w.t, d);
        w.dev = d;
        dev_bytes_ += w.t->nbytes;
    }
    return w;
}

Model::Model(const ModelOptions& o) {
    using clk = std::chrono::steady_clock;
    const auto t0 = clk::now();
    g_ = std::make_unique<Gguf>(o.path);
    g_->map();
    Uploader up(*g_);
    up_ = &up;
    hp_ = read_hparams(*g_);
    if (o.verbose) std::fprintf(stderr, "%s\n", describe(hp_).c_str());

    tok_embd_ = bind("token_embd.weight", true, false);           // host: one row a token
    ple_table_ = bind("per_layer_token_embd.weight", true, false);  // host: 16 rows a token
    output_ = bind("output.weight", true, true);
    head_norm_ = bind("output_hc_norm.weight", true, true);
    head_down_ = bind("output_hc_down.weight", true, true);
    head_up_ = bind("output_hc_up.weight", true, true);

    layers_.resize(hp_.n_layer_all);
    for (int il = 0; il < hp_.n_layer_all; ++il) {
        Layer& L = layers_[il];
        const std::string p = "blk." + std::to_string(il) + ".";
        auto dev = [&](const char* n) { return bind(p + n, true, true); };
        auto opt = [&](const char* n) { return bind(p + n, false, true); };
        L.hc_attn_norm = dev("hc_attn_norm.weight");
        L.hc_attn_down_inject = dev("hc_attn_down_inject.weight");
        L.hc_attn_up = dev("hc_attn_up.weight");
        L.hc_ffn_norm = dev("hc_ffn_norm.weight");
        L.hc_ffn_down_inject = dev("hc_ffn_down_inject.weight");
        L.hc_ffn_up = dev("hc_ffn_up.weight");
        if (hp_.recurrent[il]) {
            L.qkv_gate = dev("attn_qkv_gate.weight");
            L.conv1d = dev("ssm_conv1d.weight");
            L.dt_bias = dev("ssm_dt.bias");
            L.a = dev("ssm_a");
            L.beta_alpha = dev("ssm_beta_alpha.weight");
            L.ssm_norm = dev("ssm_norm.weight");
            L.ssm_out = dev("ssm_out.weight");
        } else {
            L.wq = dev("attn_q.weight");
            L.wk = dev("attn_k.weight");
            L.wv = dev("attn_v.weight");
            L.wo = dev("attn_output.weight");
            L.q_norm = dev("attn_q_norm.weight");
            L.k_norm = dev("attn_k_norm.weight");
            L.idx_q = opt("indexer.q_proj.weight");
            L.idx_k = opt("indexer.k_proj.weight");
            L.idx_q_norm = opt("indexer.q_norm.weight");
            L.idx_k_norm = opt("indexer.k_norm.weight");
        }
        if (il == hp_.ple_layer) {
            L.ple_key = dev("ple_key.weight");
            L.ple_value = dev("ple_value.weight");
            L.ple_norm_key = dev("ple_norm_key.weight");
            L.ple_norm_query = dev("ple_norm_query.weight");
            L.ple_norm_conv = dev("ple_norm_conv.weight");
            L.ple_conv1d = dev("ple_conv1d.weight");
        }
        L.gate_inp = dev("ffn_gate_inp.weight");
        L.gate_exps = bind(p + "ffn_gate_exps.weight", true, false);   // host; hot experts go to the arena
        L.up_exps = bind(p + "ffn_up_exps.weight", true, false);
        L.down_exps = bind(p + "ffn_down_exps.weight", true, false);
        L.gate_inp_shexp = dev("ffn_gate_inp_shexp.weight");
        L.gate_shexp = dev("ffn_gate_shexp.weight");
        L.up_shexp = dev("ffn_up_shexp.weight");
        L.down_shexp = dev("ffn_down_shexp.weight");
        if (il >= hp_.n_layer) {
            L.eh_proj = dev("nextn.eh_proj.weight");
            L.enorm = dev("nextn.enorm.weight");
            L.hnorm = dev("nextn.hnorm.weight");
            L.nx_head_norm = dev("nextn.hc_head_norm.weight");
            L.nx_head_down = dev("nextn.hc_head_down.weight");
            L.nx_head_up = dev("nextn.hc_head_up.weight");
        }
    }
    const auto t1 = clk::now();

    // the expert arena: the MTP layer's experts, then the trunk's ranking from the profile
    elay_ = expert_layout(*g_, hp_.n_layer_all, hp_.n_expert);
    Ranking rank = o.expert_profile.empty() ? uniform_ranking(hp_.n_layer, hp_.n_expert)
                                            : read_strata_profile(o.expert_profile, hp_.n_layer, hp_.n_expert);
    {   // the MTP layer's experts first: every one resident (as Strata does, 432 MiB), drafting never leaves the GPU
        Ranking all;
        for (int il = hp_.n_layer; il < hp_.n_layer_all; ++il)
            for (int e = 0; e < hp_.n_expert; ++e) all.emplace_back(il, e);
        all.insert(all.end(), rank.begin(), rank.end());
        rank = std::move(all);
    }
    uint64_t budget;
    if (o.expert_gib >= 0) {
        budget = (uint64_t) (o.expert_gib * 1073741824.0);
    } else {
        size_t fr = 0, tot = 0;
        ck(cudaMemGetInfo(&fr, &tot), "cudaMemGetInfo");
        double kv = 0;   // fp16 K and V rows of every attention layer (the MTP layer's too)
        for (int il = 0; il < hp_.n_layer_all; ++il)
            if (!hp_.recurrent[il]) {
                kv += 2.0 * o.ctx * hp_.n_head_kv * hp_.head_dim * 2;
                if (hp_.compress_ratio[il] > 0)   // QSA: raw + pooled indexer keys
                    kv += (double) o.ctx * hp_.idx_dim * 4 * (1.0 + 1.0 / hp_.compress_ratio[il]);
            }
        const double reserve = o.reserve_gib * 1073741824.0 + kv;
        budget = fr > reserve ? (uint64_t) (fr - reserve) : 0;
    }
    place_ = place_experts(elay_, rank, budget);
    rank_ = rank;
    if (place_.arena_bytes) {
        ck(cudaMalloc(&arena_, place_.arena_bytes), "allocating the expert arena");
        dev_bytes_ += place_.arena_bytes;
        for (int il = 0; il < hp_.n_layer_all; ++il) {   // each expert tensor read once, sequentially
            const Layer& L = layers_[il];
            uint64_t at = 0;   // offset of this tensor's part inside a slot
            for (const W* w : {&L.gate_exps, &L.up_exps, &L.down_exps}) {
                const uint64_t b = w->t->nbytes / hp_.n_expert;
                std::vector<Uploader::Piece> pieces;
                int first = -1, last = -1;
                for (int e = 0; e < hp_.n_expert; ++e) {
                    const int32_t s = place_.slot_of(il, e);
                    if (s < 0) continue;
                    if (first < 0) first = e;
                    last = e;
                    pieces.push_back({(uint64_t) e * b, b, (uint8_t*) arena_ + place_.slot_offset[s] + at});
                }
                if (first >= 0) {
                    for (auto& p : pieces) p.off -= (uint64_t) first * b;
                    up.read(*w->t, (uint64_t) first * b, (uint64_t) (last - first + 1) * b, pieces);
                }
                at += b;
            }
        }
    }
    up.finish();
    up_ = nullptr;
    const auto t2 = clk::now();
    if (o.verbose) {
        auto s = [](auto a, auto b) { return std::chrono::duration<double>(b - a).count(); };
        int trunk_res = 0, mtp_res = 0;
        for (int il = 0; il < hp_.n_layer_all; ++il)
            for (int e = 0; e < hp_.n_expert; ++e) (il < hp_.n_layer ? trunk_res : mtp_res) += place_.slot_of(il, e) >= 0;
        std::fprintf(stderr, "weights: %.2f GiB in VRAM (%.1f s); expert arena %.2f GiB: %d / %d trunk experts, %d / %d MTP (%.1f s)\n",
                     (dev_bytes_ - place_.arena_bytes) / 1073741824.0, s(t0, t1), place_.arena_bytes / 1073741824.0,
                     trunk_res, hp_.n_layer * hp_.n_expert, mtp_res, (hp_.n_layer_all - hp_.n_layer) * hp_.n_expert, s(t1, t2));
    }
}

Model::~Model() {
    for (void* p : allocs_) cudaFree(p);
    if (arena_) cudaFree(arena_);
}

Model::ExpertDev Model::expert_dev(int layer, int expert) const {
    const int32_t s = place_.slot_of(layer, expert);
    if (s < 0) return {nullptr, nullptr, nullptr};
    const Layer& L = layers_[layer];
    const uint8_t* p = (const uint8_t*) arena_ + place_.slot_offset[s];
    const uint64_t bg = L.gate_exps.t->nbytes / hp_.n_expert, bu = L.up_exps.t->nbytes / hp_.n_expert;
    return {p, p + bg, p + bg + bu};
}

}  // namespace ruby
