// ruby.cpp decode engine (milestone 3): speculative decoding with the MTP head and a W-token verify window, every
// decision on the device. A round = verify the window [c, d1 .. d_{W-1}] (one pass over the trunk), accept on the
// device, commit (deferred: the next window's kernels apply it), MTP catch-up over the accepted positions, chained
// drafts -> the next window. The only host involvement is the CPU coordinator thread answering handoff boxes in
// mapped memory: the PLE rows of the window (from the 11 GB host table) and the non-resident experts of each layer.
// The round is enqueued on one stream with no host values that change between rounds, so it can be captured into a
// CUDA graph and looped on the device.
//
// Phase 1 (now): the reference kernels, Numerics::Llama, static expert placement: bit-exact with Forward::verify +
// Forward::mtp driven by the host (tools/ruby_spec.cpp's schedule).
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "model.hpp"

namespace ruby {

struct EngineOptions {
    int W = 3;             // verify window (2..4)
    int max_ctx = 4096;
    int cpu_threads = 6;   // the expert pool (the coordinator thread is extra)
    std::string route_dump;   // decode windows' routing in Strata's STRATA_ROUTE_DUMP format (ruby-replay reads it)
    // reduced-vocab draft heads: the MTP head scores only these tokens (verify keeps the full head, so the output is
    // unchanged; only acceptance can move). Default: the built-in ranking (src/data/draft_vocab_mixed32k.inc, token
    // frequencies over a mixed code + prose corpus), its first draft_vocab ids. draft_vocab_file: another ranking,
    // token ids most frequent first (whitespace separated). draft_vocab = 0: the full vocabulary.
    int draft_vocab = 32768;
    std::string draft_vocab_file;
    // sampling (temp > 0): verify samples each position instead of its argmax (the drafts stay greedy, so accepting
    // while the sample equals the draft is exact speculative sampling); the draw at a position depends on (seed,
    // position) only, so the stream is the same for any window
    std::vector<int32_t> stop_tokens;   // generation ends after the first of these (at most 8; empty: never)
    float temp = 0.0f, top_p = 1.0f, min_p = 0.0f;
    int top_k = 20;
    uint64_t seed = 1;
    // white-box (off by default): every routed expert computed by the GPU's kernels (a miss streamed over PCIe
    // instead of run on the CPU), so the output does not depend on which experts happen to be resident: a state
    // restored from a snapshot continues exactly as it did the first time. Slower; W <= 3.
    bool deterministic = false;
    // white-box (off by default): per generated token its logprob, entropy, top-2 margin and top logprobs, each
    // window's accepted / rejected drafts, and the routing histogram, by span (thinking / answer)
    bool signals = false;
    // white-box probe readout (off by default): the chosen trunk layers' inputs (after the hyper-connection mix,
    // n_embd floats a row) kept per verify (probe_row, with on_row); probe_tokens > 0: also each generated token's
    // rows as fp16 in a mapped ring of that many tokens (probe_live)
    std::vector<int> probe_layers;
    int probe_tokens = 0;
};

// one generated token's signals (EngineOptions::signals)
struct TokenSignal {
    int32_t token = 0;
    float logprob = 0, entropy = 0, margin = 0;   // raw distribution (temperature 1), nats
    int drafts_accepted = 0, drafts_rejected = 0;   // on the first token of each verify window (else 0)
    int span = 1;                                   // 0 thinking, 1 answer
    std::vector<std::pair<int32_t, float>> top;     // top logprobs, most probable first
};

// sampling settings that can change between generations (set_sampling): temp 0 = greedy (argmax)
struct Sampling {
    float temp = 0.0f, top_p = 1.0f, min_p = 0.0f;
    int top_k = 20;
    uint64_t seed = 1;
};

// the engine's whole sequence state at a turn boundary (GDN/conv/PLE state with its pending deferred commit, the
// KV rows, the token history), in host memory: restored, the session continues as if never left
struct Snapshot {
    int pos = -1;   // committed positions (the pending token, history[pos], is not yet run)
    // false: without the KV rows. Enough to undo an extend / generation that started at pos (they only write KV
    // rows >= pos), not to restore into another session
    bool kv = true;
    std::vector<int32_t> history;   // tokens 0..pos
    std::vector<uint8_t> data;
    size_t bytes() const { return data.size(); }
};

class Engine {
public:
    Engine(const Model& m, const EngineOptions& o);
    ~Engine();
    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;

    // the prompt, W tokens a pass (eager), then the MTP catch-up and the first window's drafts. The token after the
    // prompt is generated().front(). = reset_session() + extend(prompt)
    void prefill(const std::vector<int32_t>& prompt);

    // ---- sessions (M4): the sequence state stays on the device between generations
    void reset_session();   // empty context
    // run toks at positions pos() .. pos() + n - 1, then generate the next token (generated().front()) and the first
    // window's drafts. toks[0] replaces the pending token history()[pos()] (not yet run): to keep a reply, pass it
    // (after a generation: generated().back()). Returns false when request_stop() interrupted it between passes: the state is then part
    // way through toks (restore a snapshot).
    bool extend(const std::vector<int32_t>& toks);
    // generate on the device until n_total tokens this turn (generated().size()), an end-of-generation token,
    // request_stop() or the context end; returns at once (tokens stream into generated())
    void generate_async(int n_total);
    bool running() const;
    void wait();
    void request_stop();   // ends generate_async after the current round / extend after the current pass
    void set_sampling(const Sampling& s);
    int max_ctx() const;
    std::vector<int32_t> history() const;   // tokens 0..pos() (the last one pending)
    // deferred: the state is copied on the device now and lands in s.data in the background (by the next snapshot
    // call, a wide extend, or flush_saves(); s must live until then)
    void save(Snapshot& s, bool deferred = false);
    void flush_saves();
    void load(const Snapshot& s);
    // the KV (and QSA key) rows [0, rows) alone, as one blob (prefix caches share them between snapshots saved
    // without KV: generation only writes rows >= the position it starts at). load_kv: the first rows of a blob saved
    // with blob_rows rows.
    void save_kv(std::vector<uint8_t>& blob, int rows);
    void load_kv(const std::vector<uint8_t>& blob, int blob_rows, int rows);
    size_t kv_row_bytes() const;   // blob bytes per row
    // one round, eager (enqueue + wait)
    void round();
    // one round enqueued on the engine's stream (no sync): for graph capture
    void enqueue_round();
    void sync();
    // graphs: one round as a graph (a host launch per round), and the WHILE graph: rounds on the device until
    // n_total tokens are generated (one host launch; tokens stream into the mapped ring as they are accepted)
    void round_graph();
    void generate(int n_total);
    cudaStream_t stream() const;

    int pos() const;                          // committed positions (host copy; syncs)
    int last_accepted() const;                // a of the last round (syncs)
    std::vector<int32_t> generated() const;
    bool stopped() const;   // an end-of-generation token was committed
    std::string cpu_report() const;   // the coordinator's handoff statistics so far
    void set_spin(bool on);           // the expert pool's workers busy-wait between jobs (no wake-up latency)
    std::string policy_report() const;
    // per decode window: the routed entries whose expert was resident at dispatch (Strata's and ruby-replay's measure)
    std::vector<double> residency_series() const;
    int expert_slots() const;
    // lockstep tests (eager rounds): the window the next round verifies; the last verify's logits row t; the experts
    // each window token of the last verify ran on the CPU, per layer
    std::vector<int32_t> window() const;
    std::vector<float> window_logits(int t) const;
    const std::vector<std::vector<std::vector<int>>>& last_cpu() const;
    // white-box signals (EngineOptions::signals): signals_begin after extend and before generating (the span state:
    // the reply starts inside its reasoning or not; the routing histogram zeroed); then per generated token
    // (generated()'s order, after wait()), and the histogram of routed experts [2 spans][n_layer][n_expert] over
    // the tokens the trunk ran this generation
    bool signals_on() const;
    void signals_begin(int32_t think_end, bool in_thinking);
    std::vector<TokenSignal> signals(int n_top) const;
    std::vector<uint32_t> routing_hist() const;
    // white-box probes (EngineOptions::probe_layers): the last verify's row of probe layer k (its index in
    // probe_layers), as floats; with on_row (called beside on_logits: eager passes and rounds, and like on_logits it
    // needs eager prefill) for each committed position. probe_live: the generated tokens' rows, [n][layers][n_embd]
    // fp16 (row i: the layer inputs while the trunk ran generated token i), n = probe_count()
    std::vector<float> probe_row(int k, int row) const;
    int probe_count() const;
    std::vector<uint16_t> probe_live(int n) const;
    std::function<void(int, int)> on_row;   // (position, row of the last verify)   // the tokens generated so far, in order (from the mapped ring)
    // tests: called with (position, device logits row) for each committed position, prefill and rounds (eager only)
    std::function<void(int, const float*)> on_logits;

private:
    void report();   // on_logits for the last round's committed positions
    struct Impl;
    std::unique_ptr<Impl> I;
};

}  // namespace ruby
