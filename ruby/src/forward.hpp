// ruby.cpp reference forward pass: one token at a time, every block from the checked reference kernels (milestone 2:
// correct first; the fast persistent/graph path is milestone 3/5). Experts: resident ones from the arena, missing
// ones copied from the mapped GGUF into staging (the PCIe path stand-in until the CPU expert path lands).
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "model.hpp"

namespace ruby {

enum class Numerics {
    Llama,    // llama.cpp's activation images (Q8_1 on its GPU, Q8_K for its CPU experts, fp16 V.p): greedy-match tests
    Native,   // Q8_1 for every quantized weight, float attention: what ruby's own kernels compute
    Float,    // float activations everywhere (no activation quantization): sensitivity studies
};

struct StepStats { int experts = 0, resident = 0, staged = 0, cpu = 0; double cpu_ms = 0; };

class Forward {
public:
    // cpu_threads > 0: experts not resident in VRAM run on the CPU path (llama.cpp's CPU arithmetic) with that many
    // threads; 0, and always for Numerics::Float: they are staged to the GPU
    Forward(const Model& m, Numerics num, int max_ctx, int cpu_threads = 6);
    ~Forward();
    Forward(const Forward&) = delete;
    Forward& operator=(const Forward&) = delete;

    // feed one token at the next position; returns the logits (device, n_vocab floats)
    const float* step(int32_t token);
    int pos() const { return pos_; }
    // host copy of the last logits' top two
    struct Top2 { int id1, id2; float l1, l2; };
    Top2 top2() const;
    std::vector<float> logits_host() const;
    const StepStats& last_stats() const { return st_; }
    // speculative verify: W tokens (1..8) at positions pos()..pos()+W-1 in one pass; returns the logits [W][n_vocab]
    // (device). The recurrent state (GDN state and conv, PLE conv) is not changed: commit(n) accepts the first n
    // tokens, and the next verify's kernels apply their logged updates first (deferred commit, no copies). Per-token
    // arithmetic is step()'s: verify + commit reproduces step() bit for bit. After a verify, step() is refused.
    const float* verify(const int32_t* tokens, int W);
    void commit(int n);
    const float* h_window(int t) const;   // the trunk residual of window token t (device)
    std::vector<float> window_logits_host(int t) const;
    // the MTP head (llama.cpp's qwen4exp graph_mtp): token at position pos with the trunk residual h of position
    // pos - 1 (device, hc*n_embd floats; null = zeros, position 0). Writes its own KV cache at pos; returns its logits
    // (device), which predict the token at pos + 1. Its output residual (mtp_h) is the h of a chained draft step.
    const float* mtp(int32_t token, int pos, const float* h);
    const float* h_last() const;   // the trunk residual after the last step (llama.cpp's h_nextn), device
    const float* mtp_h() const;    // the MTP head's last output residual, device
    std::vector<float> mtp_logits_host() const;
    // the experts chosen at the last step, per layer (k each)
    const std::vector<std::vector<int>>& last_choice() const { return choice_; }
    // debugging: called with (llama.cpp tensor name, occurrence, device floats, count) for intermediates
    std::function<void(const std::string&, int, const float*, int64_t)> probe;
    // router-guess study: layer il's router logits [n_expert] on x (host, n_embd floats), and layer il's FFN
    // hyper-connection mixer applied to the state X (host, hc*n_embd floats) -> host n_embd floats. Use between steps.
    std::vector<float> router_logits(int il, const float* x_host);
    std::vector<float> ffn_mix(int il, const float* X_host);
    // sensitivity tests: every embedding element is scaled by (1 + noise_eps * u), u uniform in [-1, 1] from
    // (noise_seed, position); 0 = off
    float noise_eps = 0.0f;
    bool cpu_all = false;   // tests: every routed expert on the CPU path
    // lockstep tests: when set, verify() runs on the CPU path exactly the experts force_cpu[layer][t] lists for window
    // token t (the rest on the GPU), replaying another dispatcher's choice; null = residency decides
    const std::vector<std::vector<std::vector<int>>>* force_cpu = nullptr;
    uint32_t noise_seed = 0;

private:
    struct Impl;
    std::unique_ptr<Impl> I;
    const Model& m_;
    Numerics num_;
    int pos_ = 0;
    int win_ = 0, pending_ = -1;   // the last verify window; pending_ >= 0 until it is committed
    StepStats st_;
    std::vector<std::vector<int>> choice_;
};

}  // namespace ruby
