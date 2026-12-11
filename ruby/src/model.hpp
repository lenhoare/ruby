// ruby.cpp model: Qwen4-35B-A3B (GGUF arch qwen4exp) hyperparameters and weights.
// Weights live in three places: VRAM (everything per layer except the routed experts), the VRAM expert arena
// (hot experts, see placement.hpp), and the memory-mapped GGUF (token embeddings, the PLE table, every expert's
// source bytes for the CPU and for swapping).
#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "gguf.hpp"
#include "placement.hpp"

namespace ruby {

class Uploader;

struct HParams {
    int n_vocab = 0, n_embd = 0, n_layer = 0 /* trunk */, n_layer_all = 0 /* + MTP */;
    int n_head = 0, n_head_kv = 0, head_dim = 0;   // full attention: q heads, kv heads, head size (k = v)
    int rope_dims = 0;                              // rotated dims of a head (partial rotary)
    std::array<int, 4> rope_sections{};             // IMRoPE sections (text: all positions equal)
    float rope_base = 0, eps = 0;
    int n_expert = 0, n_expert_used = 0, n_ff_exp = 0, n_ff_shexp = 0;
    int hc = 0, hc_lr = 0;                          // hyper-connection streams, low rank
    int ssm_conv = 0, ssm_inner = 0, ssm_state = 0, ssm_v_heads = 0, ssm_k_heads = 0;   // GDN
    std::vector<uint8_t> recurrent;                 // per layer (all): 1 = GDN, 0 = full attention
    std::vector<int> compress_ratio;                // per layer: QSA k-pool block size, 0 = dense
    int idx_heads = 0, idx_dim = 0, idx_top_k = 0;  // QSA indexer
    // PLE n-gram hash embedding
    int ple_layer = -1, ple_ngram = 0, ple_heads_per_ngram = 0, ple_heads = 0, ple_dim = 0, ple_conv = 0;
    int32_t ple_eos = 0;
    std::vector<uint64_t> ple_mult, ple_offset, ple_vocab;
    int32_t eos = 0;

    int key_dim() const { return ssm_state * ssm_k_heads; }     // 2048
    int value_dim() const { return ssm_state * ssm_v_heads; }   // 4096
    int conv_dim() const { return 2 * key_dim() + value_dim(); }  // 8192
    int hc_dim() const { return hc * n_embd; }                  // 8192
};
HParams read_hparams(const Gguf& g);
std::string describe(const HParams& h);

// one weight: its GGUF description, and where its bytes are (dev: VRAM; host: inside the mapped file)
struct W {
    const GTensor* t = nullptr;
    void* dev = nullptr;
    const uint8_t* host = nullptr;
    explicit operator bool() const { return t != nullptr; }
    GType type() const { return t->type; }
    int64_t ne(int i) const { return i < (int) t->ne.size() ? t->ne[i] : 1; }
};

struct Layer {
    // hyper-connections (two mixers a layer)
    W hc_attn_norm, hc_attn_down_inject, hc_attn_up, hc_ffn_norm, hc_ffn_down_inject, hc_ffn_up;
    // GDN
    W qkv_gate, conv1d, dt_bias, a, beta_alpha, ssm_norm, ssm_out;
    // full attention (+ QSA indexer)
    W wq, wk, wv, wo, q_norm, k_norm, idx_q, idx_k, idx_q_norm, idx_k_norm;
    // PLE (one layer)
    W ple_key, ple_value, ple_norm_key, ple_norm_query, ple_norm_conv, ple_conv1d;
    // MoE: router, routed experts (host bytes; hot ones also in the arena), shared expert
    W gate_inp, gate_exps, up_exps, down_exps, gate_inp_shexp, gate_shexp, up_shexp, down_shexp;
    // MTP (the last layer only)
    W eh_proj, enorm, hnorm, nx_head_norm, nx_head_down, nx_head_up;
};

struct ModelOptions {
    std::string path;              // any split of the GGUF
    std::string expert_profile;    // Strata-format ranking; empty = layer order
    double expert_gib = -1;        // VRAM for the expert arena; < 0 = what is free less reserve_gib
    double reserve_gib = 1.5;      // kept free for state, scratch and the desktop when expert_gib < 0
    int ctx = 0;                   // the engine's context: its KV cache is kept free on top of reserve_gib
    bool verbose = true;
};

class Model {
public:
    explicit Model(const ModelOptions& o);
    ~Model();
    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;

    const HParams& hp() const { return hp_; }
    const Gguf& gguf() const { return *g_; }
    const std::vector<Layer>& layers() const { return layers_; }
    const W& tok_embd() const { return tok_embd_; }
    const W& ple_table() const { return ple_table_; }
    const W& output() const { return output_; }
    const W& head_norm() const { return head_norm_; }
    const W& head_down() const { return head_down_; }
    const W& head_up() const { return head_up_; }
    const Placement& placement() const { return place_; }
    const Ranking& ranking() const { return rank_; }
    // device pointer to (gate, up, down) of a resident expert, or nullptrs
    struct ExpertDev { const void* gate; const void* up; const void* down; };
    ExpertDev expert_dev(int layer, int expert) const;
    uint64_t dev_bytes() const { return dev_bytes_; }

private:
    W bind(const std::string& name, bool required, bool upload);
    Uploader* up_ = nullptr;   // during construction
    std::unique_ptr<Gguf> g_;
    HParams hp_;
    std::vector<Layer> layers_;
    W tok_embd_, ple_table_, output_, head_norm_, head_down_, head_up_;
    Placement place_;
    Ranking rank_;   // the order the arena was filled in (MTP layer first)
    ExpertLayout elay_;
    void* arena_ = nullptr;
    std::vector<void*> allocs_;
    uint64_t dev_bytes_ = 0;
};

}  // namespace ruby
