// ruby-server (M4b): an OpenAI and Anthropic compatible HTTP server on the ruby engine.
//
//   GET  /health, /v1/health          {"status": "ok", "host_mem": {"free_mb", "total_mb"}} (the machine's RAM)
//   GET  /host/memory?top=N           the machine's RAM and the N programs using most (default 8):
//                                     {"free_mb", "total_mb", "top": [{"name", "count", "ws_mb", "private_mb"}]}
//   GET  /v1/models, /models          the model (any name is accepted in requests)
//   GET  /props, /v1/props            llama.cpp-style properties (context size, ...) for llama.cpp's web UI
//   POST /v1/chat/completions         OpenAI chat (stream / not; usage; reasoning_content; tools)
//   POST /v1/messages                 Anthropic messages (stream / not; thinking blocks; tool_use; usage)
//   POST /v1/messages/count_tokens    Anthropic token count
//
// White-box (off unless its flag is given; see whitebox-spec.md):
//   --snapshots N [--snapshot-gib G]   pinned snapshots by ID, the oldest evicted past N or G GiB:
//   POST   /snapshot                   {"at": "turn_end" | "prompt", "kv": false} -> {"id", "tokens", ...}
//   POST   /snapshot/{id}/load         the session back to that state (and its sampling as the next request's default)
//   DELETE /snapshot/{id}              drop it
//   GET    /snapshot                   the pinned snapshots
//   --signals                          per-token signals: "logprobs": true [, "top_logprobs": n <= 20] gives the
//                                      standard logprobs field (content, plus reasoning_content); "ruby_signals": true
//                                      gives a ruby_signals field (logprob / entropy / margin per token, span
//                                      totals with the drafts accepted / rejected, the routing histogram per span).
//                                      Streaming: both in the final chunk (OpenAI) / message_delta (Anthropic).
//   --deterministic                    every expert on the GPU's kernels: output independent of expert residency
//   --probe-layers 12,20,28 [--probe-tokens 4096]
//                                      "ruby_probe": true gives a ruby_probe field: the chosen layers' inputs while
//                                      the trunk ran each generated token, fp16, base64 per layer
//
// One engine, one slot: requests queue and run one at a time on the engine thread. A request's prompt reuses the
// longest token prefix the engine holds: the live session, or a snapshot from the prefix cache (host RAM: the
// recurrent state at the system-prompt / prompt / turn boundaries, with the KV rows shared between them and copied off
// the device only when a later request is about to overwrite them). A reply the server generated comes back as history
// with its own tokens (the record of what was released to the client: a stop string's cut, a client that went away),
// and the session is rebuilt to that point while idle, so the next turn runs only its new tokens.
//
// Usage: ruby-server model.gguf [--host 127.0.0.1] [--port 8080] [--ctx-size 32768] [--reserve-gib 1.5]
//                    [--profile file] [--alias name] [--api-key key] [--cache-gib 4] [--max-tokens 8192]
//                    [--temp 1.0] [--top-k 20] [--top-p 0.95] [--min-p 0] [--reasoning-effort high|low|xhigh|off]
//                    [--window 3] [--verbose] [--snapshots N] [--snapshot-gib 4]
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <httplib.h>
#include <nlohmann/json.hpp>

#include <cuda_runtime.h>

#include "../src/chat.hpp"
#include "../src/engine.hpp"
#include "../src/model.hpp"
#include "../src/platform.hpp"
#include "../src/tokenizer.hpp"

namespace {

using json = nlohmann::ordered_json;
using clk = std::chrono::steady_clock;
double since(clk::time_point t) { return std::chrono::duration<double>(clk::now() - t).count(); }
int64_t unix_now() { return std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch()).count(); }

bool g_verbose = false;

std::string rand_hex(int n) {
    static std::mt19937_64 rng{std::random_device{}()};
    static std::mutex mu;
    std::lock_guard<std::mutex> lk(mu);
    static const char* hx = "0123456789abcdef";
    std::string s;
    for (int i = 0; i < n; ++i) s += hx[rng() & 15];
    return s;
}
uint64_t rand_seed() {
    static std::mt19937_64 rng{std::random_device{}()};
    static std::mutex mu;
    std::lock_guard<std::mutex> lk(mu);
    return rng();
}

// ---- JSON as the template's tojson writes it (Python's json.dumps: ", " and ": ", non-ASCII as is)
void py_json(const json& j, std::string& o) {
    switch (j.type()) {
    case json::value_t::object: {
        o += '{';
        bool first = true;
        for (auto it = j.begin(); it != j.end(); ++it) {
            if (!first) o += ", ";
            first = false;
            py_json(json(it.key()), o);
            o += ": ";
            py_json(it.value(), o);
        }
        o += '}';
        break;
    }
    case json::value_t::array: {
        o += '[';
        for (size_t i = 0; i < j.size(); ++i) {
            if (i) o += ", ";
            py_json(j[i], o);
        }
        o += ']';
        break;
    }
    case json::value_t::string: {
        const auto& s = j.get_ref<const std::string&>();
        o += '"';
        for (unsigned char c : s) {
            switch (c) {
            case '"': o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\n': o += "\\n"; break;
            case '\r': o += "\\r"; break;
            case '\t': o += "\\t"; break;
            case '\b': o += "\\b"; break;
            case '\f': o += "\\f"; break;
            default:
                if (c < 0x20) {
                    char b[8];
                    std::snprintf(b, sizeof b, "\\u%04x", c);
                    o += b;
                } else o += (char) c;
            }
        }
        o += '"';
        break;
    }
    case json::value_t::boolean: o += j.get<bool>() ? "true" : "false"; break;
    case json::value_t::null: o += "null"; break;
    default: o += j.dump(); break;   // numbers
    }
}
std::string py_json(const json& j) {
    std::string o;
    py_json(j, o);
    return o;
}
// a tool argument as the template renders it
std::string render_arg(const json& v) { return v.is_string() ? v.get<std::string>() : py_json(v); }

struct BadRequest : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// ---- the server's settings
struct Config {
    std::string alias = "qwen4-35b-a3b";
    std::string api_key;
    int ctx = 32768;
    int max_tokens = 8192;
    double cache_gib = 4.0;
    int max_entries = 24;
    ruby::Sampling smp{1.0f, 0.95f, 0.0f, 20, 1};
    std::string effort = "high";
    int snap_max = 0;          // --snapshots: pinned snapshots (0: the white-box snapshot API is off)
    double snap_gib = 4.0;     // --snapshot-gib: their host memory cap
    bool deterministic = false;   // --deterministic: output independent of expert residency (slower)
    bool signals = false;         // --signals: per-token signals (logprobs, ruby_signals)
    std::vector<int> probe_layers;   // --probe-layers: live probe readout (ruby_probe)
    int probe_tokens = 4096;         // --probe-tokens: its ring (generated tokens a reply)
};

// an HTTP error from the engine thread (white-box control requests)
struct HttpError : std::runtime_error {
    int status;
    HttpError(int s, const std::string& m) : std::runtime_error(m), status(s) {}
};

// ---- a request on its way through the engine
struct Event {
    enum Kind { Reasoning, Content } kind;
    std::string text;
};
enum : unsigned { kSetTemp = 1, kSetTopP = 2, kSetTopK = 4, kSetMinP = 8, kSetSeed = 16 };
struct Job {
    // in
    ruby::ChatPrompt prompt;
    ruby::Sampling smp;
    int max_tokens = 0;
    std::vector<std::string> stops;
    json tool_schemas = json::object();   // function name -> parameters schema (argument types)
    std::string api;                     // "openai" | "anthropic" (logging)
    unsigned smp_set = 0;                // the sampling fields the request set (kSet*)
    std::function<void(Job&)> op;        // a control request (snapshots): runs on the engine thread instead
    json op_out;
    bool want_logprobs = false, want_signals = false, want_probe = false;   // white-box signals requested
    json ruby_probe;
    int top_logprobs = 0;
    json logprobs, ruby_signals;                        // their output
    // out
    std::mutex mu;
    std::condition_variable cv;
    std::deque<Event> q;
    bool done = false;
    std::atomic<bool> cancel{false};
    std::string finish;   // stop | length | tool_calls | stop_sequence | cancelled | error
    std::string stop_seq, error, tool_error;
    int http_status = 200;
    std::vector<ruby::ToolCall> calls;   // args raw
    json call_args = json::array();      // per call: the arguments object, typed
    std::string reasoning, content;
    bool has_reasoning = false;
    int prompt_tokens = 0, cached_tokens = 0, completion_tokens = 0;
    double t_wait = 0, t_prompt = 0, t_gen = 0;
    clk::time_point t_submit = clk::now();

    void push(Event::Kind k, std::string s) {
        std::lock_guard<std::mutex> lk(mu);
        if (!q.empty() && q.back().kind == k) q.back().text += s;
        else q.push_back({k, std::move(s)});
        cv.notify_all();
    }
    void finish_now() {
        std::lock_guard<std::mutex> lk(mu);
        done = true;
        cv.notify_all();
    }
    // waits up to ms for events or the end; takes the events
    bool take(std::deque<Event>& out, int ms) {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait_for(lk, std::chrono::milliseconds(ms), [&] { return done || !q.empty(); });
        out.swap(q);
        q.clear();
        return done && out.empty();
    }
};

// ---- the engine thread
class Worker {
public:
    Worker(ruby::Engine& E, const ruby::Tokenizer& tk, const Config& cfg)
        : E(E), tk(tk), fmt(tk), cfg(cfg) {
        thread_ = std::thread([this] { loop(); });
    }
    ~Worker() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            quit_ = true;
            cv_.notify_all();
        }
        E.request_stop();
        thread_.join();
    }
    void submit(const std::shared_ptr<Job>& j) {
        std::lock_guard<std::mutex> lk(mu_);
        queue_.push_back(j);
        if (idle_busy_) E.request_stop();   // a rebuild in the background yields to requests
        cv_.notify_all();
    }
    void cancel(Job& j) {
        j.cancel = true;
        std::lock_guard<std::mutex> lk(mu_);
        if (current_ == &j) E.request_stop();
    }
    int queued() {
        std::lock_guard<std::mutex> lk(mu_);
        return (int) queue_.size() + (current_ ? 1 : 0);
    }
    const ruby::ChatFormat& format() const { return fmt; }

    // a control request on the engine thread, in the request queue (white-box snapshots); throws HttpError
    json control(std::function<json()> f) {
        auto j = std::make_shared<Job>();
        j->api = "control";
        int status = 200;
        std::string err;
        j->op = [&](Job& jj) {
            try {
                jj.op_out = f();
            } catch (const HttpError& e) {
                status = e.status;
                err = e.what();
            }
        };
        submit(j);
        std::deque<Event> ev;
        while (!j->take(ev, 100)) {}
        if (j->finish == "error") throw HttpError(j->http_status, j->error);
        if (status != 200) throw HttpError(status, err);
        return j->op_out;
    }
    json snap_save(const std::string& at, bool kv_host) { return control([=] { return do_save(at, kv_host); }); }
    json snap_load(const std::string& id) { return control([=] { return do_load(id); }); }
    json snap_drop(const std::string& id) { return control([=] { return do_drop(id); }); }
    json snap_list() { return control([=] { return do_list(); }); }

private:
    struct KvBlob {
        std::vector<uint8_t> data;
        int rows = 0;
    };
    // a snapshot of the recurrent state at pos (history[0..pos) run, history[pos] pending); its KV rows are in kv,
    // or (kv null) still on the device: valid while dev_ holds its tokens
    struct Entry {
        int pos = 0;
        std::vector<int32_t> hist;
        ruby::Snapshot fixed;
        std::shared_ptr<KvBlob> kv;
        uint64_t used = 0;
        const char* what = "";
        int pins = 0;   // pinned snapshots on it: kept out of the prefix cache's eviction
    };
    // a pinned snapshot (white-box): an entry and the sampling of the request it came from
    struct Pin {
        std::shared_ptr<Entry> e;
        ruby::Sampling smp;
        std::string at;
        uint64_t seq = 0;
    };
    // a reply this server released: its message form and the tokens it was (the history form of it)
    struct Record {
        std::string effort, reasoning, content, calls;
        std::vector<int32_t> body;   // after the assistant header, through <|im_end|>
    };

    static bool prefix_of(const std::vector<int32_t>& a, int n, const std::vector<int32_t>& b) {
        return n <= (int) a.size() && n <= (int) b.size() && std::equal(a.begin(), a.begin() + n, b.begin());
    }
    static std::string calls_key(const std::vector<std::pair<std::string, std::vector<std::pair<std::string, std::string>>>>& c) {
        std::string k;
        for (const auto& [name, args] : c) {
            k += name + "\x1f";
            for (const auto& [a, v] : args) k += a + "\x1e" + v + "\x1f";
            k += "\x1d";
        }
        return k;
    }
    static std::string msg_calls_key(const ruby::ChatMsg& m) {
        std::vector<std::pair<std::string, std::vector<std::pair<std::string, std::string>>>> c;
        for (const auto& t : m.tool_calls) c.push_back({t.name, t.args});
        return calls_key(c);
    }

    void loop() {
        for (;;) {
            std::shared_ptr<Job> j;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait_for(lk, std::chrono::milliseconds(200), [&] { return quit_ || !queue_.empty(); });
                if (quit_) return;
                if (!queue_.empty()) {
                    j = queue_.front();
                    queue_.pop_front();
                    current_ = j.get();
                } else if (idle_.pending) {
                    idle_busy_ = true;
                }
            }
            if (j) {
                E.set_spin(true);
                try {
                    run(*j);
                } catch (const BadRequest& e) {
                    j->finish = "error";
                    j->error = e.what();
                    j->http_status = 400;
                } catch (const std::exception& e) {
                    j->finish = "error";
                    j->error = e.what();
                    j->http_status = 500;
                    live_ok_ = false;
                    std::fprintf(stderr, "ruby-server: request failed: %s\n", e.what());
                }
                E.set_spin(false);
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    current_ = nullptr;
                }
                j->finish_now();
                continue;
            }
            bool idle = false;
            {
                std::lock_guard<std::mutex> lk(mu_);
                idle = idle_busy_;
            }
            if (idle) {
                try {
                    idle_work();
                } catch (const std::exception& e) {
                    std::fprintf(stderr, "ruby-server: background rebuild failed: %s\n", e.what());
                    live_ok_ = false;
                }
                std::lock_guard<std::mutex> lk(mu_);
                idle_busy_ = false;
            }
        }
    }

    // the device's KV rows [0, n) are about to be written with toks[start..): entries whose rows would change are
    // copied to host RAM first (one blob for all of them)
    void protect(int start, const std::vector<int32_t>& toks) {
        int need = 0;
        for (auto& e : entries_)
            if (!e->kv && e->pos > start && !prefix_of(e->hist, e->pos, toks)) need = std::max(need, e->pos);
        if (!need) return;
        auto blob = std::make_shared<KvBlob>();
        const auto t0 = clk::now();
        E.save_kv(blob->data, need);
        blob->rows = need;
        for (auto& e : entries_)
            if (!e->kv && e->pos <= need && prefix_of(e->hist, e->pos, dev_)) e->kv = blob;
        if (g_verbose)
            std::fprintf(stderr, "  [cache] KV rows 0..%d to host (%.0f MiB, %.0f ms)\n", need,
                         blob->data.size() / 1048576.0, since(t0) * 1000);
        // entries still on the device past start whose tokens the device does not hold: unusable
        E.flush_saves();
        entries_.erase(std::remove_if(entries_.begin(), entries_.end(),
                                      [&](const std::shared_ptr<Entry>& e) { return !e->kv && !prefix_of(e->hist, e->pos, dev_); }),
                       entries_.end());
    }
    // run toks[from..to) through the engine (the session is at from); false: stopped
    bool run_span(const std::vector<int32_t>& toks, int from, int to, Job* j) {
        if (to <= from) return true;
        protect(from, toks);
        if (j && j->cancel) return false;
        dev_.resize(std::min((int) dev_.size(), from));
        const bool ok = E.extend(std::vector<int32_t>(toks.begin() + from, toks.begin() + to));
        if (!ok) {
            live_ok_ = false;
            return false;
        }
        dev_.assign(toks.begin(), toks.begin() + to);
        return true;
    }
    std::shared_ptr<Entry> add_entry(const char* what) {
        const int p = E.pos();
        if (p <= 0) return nullptr;
        auto h = E.history();
        for (auto& e : entries_)
            if (e->pos == p && prefix_of(e->hist, p, h)) { e->used = ++tick_; return e; }   // already there
        auto e = std::make_shared<Entry>();
        e->fixed.kv = false;
        E.save(e->fixed, true);   // lands in the background (by the next snapshot call or flush_saves)
        e->pos = p;
        e->hist = std::move(h);
        e->used = ++tick_;
        e->what = what;
        entries_.push_back(e);
        evict();
        return e;
    }
    // the host bytes of the pinned (or the unpinned) entries: their snapshots and the KV blobs they use
    size_t entry_bytes(bool pinned) const {
        size_t b = 0;
        std::vector<const KvBlob*> seen;
        for (auto& e : entries_) {
            if ((e->pins > 0) != pinned) continue;
            b += e->fixed.bytes();
            if (e->kv && std::find(seen.begin(), seen.end(), e->kv.get()) == seen.end()) {
                seen.push_back(e->kv.get());
                b += e->kv->data.size();
            }
        }
        return b;
    }
    void evict() {   // the prefix cache (least recently used first); pinned entries are not its to evict
        const size_t cap = (size_t) (cfg.cache_gib * 1073741824.0);
        auto unpinned = [&] { return (int) std::count_if(entries_.begin(), entries_.end(), [](auto& e) { return e->pins == 0; }); };
        while (unpinned() > 0 && (unpinned() > cfg.max_entries || entry_bytes(false) > cap)) {
            auto it = entries_.end();
            for (auto i = entries_.begin(); i != entries_.end(); ++i)
                if ((*i)->pins == 0 && (it == entries_.end() || (*i)->used < (*it)->used)) it = i;
            E.flush_saves();   // (a pending snapshot's entry must not be erased under it)
            entries_.erase(it);
        }
    }
    std::shared_ptr<Entry> find_entry(int pos, const std::vector<int32_t>& toks) {
        for (auto& e : entries_)
            if (e->pos == pos && prefix_of(e->hist, pos, toks)) return e;
        return nullptr;
    }
    // the session at e (its KV from the device when it still holds them)
    void restore(Entry& e) {
        if (!e.kv) {
            E.load(e.fixed);
        } else {
            protect(0, e.hist);   // (rows 0..pos become e's tokens)
            E.load(e.fixed);
            if (!prefix_of(e.hist, e.pos, dev_)) {
                E.load_kv(e.kv->data, e.kv->rows, e.pos);
                dev_.assign(e.hist.begin(), e.hist.begin() + e.pos);
            }
        }
        e.used = ++tick_;
        live_ok_ = true;
    }

    bool reuse(const ruby::ChatMsg& m, const std::string& effort, std::vector<int32_t>& body) const {
        const std::string r = m.has_reasoning ? ruby::trim_ws(m.reasoning) : "";
        const std::string c = ruby::trim_ws(m.content), k = msg_calls_key(m);
        for (auto it = records_.rbegin(); it != records_.rend(); ++it)
            if (it->effort == effort && it->reasoning == r && it->content == c && it->calls == k) {
                body = it->body;
                return true;
            }
        return false;
    }

    void run(Job& j) {
        if (j.op) { j.op(j); return; }
        j.t_wait = since(j.t_submit);
        const auto t0 = clk::now();
        if (load_smp_pending_) {   // after a snapshot load: its sampling for the fields this request leaves unset
            const ruby::Sampling& d = load_smp_;
            if (!(j.smp_set & kSetTemp)) j.smp.temp = d.temp;
            if (!(j.smp_set & kSetTopP)) j.smp.top_p = d.top_p;
            if (!(j.smp_set & kSetTopK)) j.smp.top_k = d.top_k;
            if (!(j.smp_set & kSetMinP)) j.smp.min_p = d.min_p;
            if (!(j.smp_set & kSetSeed)) j.smp.seed = d.seed;
            load_smp_pending_ = false;
        }
        if (idle_.pending) idle_ = {};   // a background rebuild that was stopped: the request decides now
        const auto rt = fmt.tokens(j.prompt, [this](const ruby::ChatMsg& m, const std::string& eff, std::vector<int32_t>& b) {
            return reuse(m, eff, b);
        });
        const std::vector<int32_t>& toks = rt.ids;
        const int P = (int) toks.size();
        j.prompt_tokens = P;
        const int room = E.max_ctx() - P - 2 * 4 - 16;
        if (room < 1)
            throw BadRequest("the prompt is " + std::to_string(P) + " tokens; the context is " +
                             std::to_string(E.max_ctx()) + " (--ctx-size)");
        // the longest usable prefix: the live session, or a snapshot (its pos < P: at least one token to run)
        int best = 0;
        std::shared_ptr<Entry> pick;
        bool use_live = false;
        if (live_ok_) {
            const int lp = E.pos();
            const auto h = E.history();
            if (lp < P && prefix_of(h, lp, toks)) { best = lp; use_live = true; }
        }
        for (auto& e : entries_)
            if (e->pos < P && e->pos > best && prefix_of(e->hist, e->pos, toks) && (e->kv || prefix_of(e->hist, e->pos, dev_))) {
                best = e->pos;
                pick = e;
                use_live = false;
            }
        static const bool stime = std::getenv("RUBY_SRV_TIMING") && std::atoi(std::getenv("RUBY_SRV_TIMING")) != 0;
        auto tm = clk::now();
        std::string tl;
        auto lap = [&](const char* what) {
            if (!stime) return;
            char b[64];
            std::snprintf(b, sizeof b, " %s %.1f", what, since(tm) * 1000);
            tl += b;
            tm = clk::now();
        };
        lap("tokenize+match");
        if (pick) restore(*pick);
        else if (!use_live) {
            E.reset_session();
            live_ok_ = true;
            best = 0;
        }
        j.cached_tokens = best;
        // the request's sampling before its prompt runs: the prompt's last pass draws the reply's first token
        E.set_sampling(j.smp);
        const char* from = use_live ? "live session" : pick ? pick->what : "empty";
        current_toks_ = toks;
        // the system prompt boundary (a shared system prompt / tool list starts other conversations), the prompt but
        // its last token (a resent or regenerated request), the prompt
        int at = best;
        if (rt.sys_end - at >= 64 && rt.sys_end < P - 1 && !find_entry(rt.sys_end, toks)) {
            lap("restore");
            if (!run_span(toks, at, rt.sys_end, &j)) return cancelled(j, t0);
            lap("sys-span");
            add_entry("system prompt");
            lap("sys-snap");
            at = rt.sys_end;
        }
        lap("restore/sys");
        if (P - 1 > at) {
            if (!run_span(toks, at, P - 1, &j)) return cancelled(j, t0);
            lap("span");
            add_entry("prompt");
            lap("snap");
            at = P - 1;
        }
        if (cfg.snap_max > 0 && at == P - 1 && E.pos() == P - 1 && !find_entry(P - 1, toks))
            add_entry("prompt");   // (white-box: the state before the reply, for a snapshot at "prompt")
        if (!run_span(toks, at, P, &j)) return cancelled(j, t0);
        lap("last");
        if (stime) std::fprintf(stderr, "  [timing] ms%s\n", tl.c_str());
        if (j.cancel) return cancelled(j, t0);
        j.t_prompt = since(t0);
        // generate
        const auto t1 = clk::now();
        last_smp_ = j.smp;
        last_toks_ = toks;
        have_last_ = true;
        const int n_total = std::max(1, std::min(j.max_tokens, room));
        const bool tools = !j.prompt.tools.empty();
        ruby::ReplyParser rp(tk, ruby::ChatFormat::starts_in_reasoning(j.prompt.effort), j.stops, tools);
        auto pump = [&](bool final) {
            auto g = E.generated();
            if ((int) g.size() > n_total) g.resize(n_total);
            for (auto& d : rp.feed(g, final && !j.cancel)) j.push(d.reasoning ? Event::Reasoning : Event::Content, std::move(d.text));
        };
        if (E.signals_on()) {   // (white-box) the span state: the reply starts in its reasoning or not
            const auto te = fmt.enc("</think>");
            E.signals_begin(te.size() == 1 ? te[0] : -1, ruby::ChatFormat::starts_in_reasoning(j.prompt.effort));
        }
        E.generate_async(n_total);
        bool stop_sent = false;
        while (E.running()) {
            pump(false);
            if (!stop_sent && (rp.stop_hit() || rp.eog() || j.cancel)) {
                E.request_stop();
                stop_sent = true;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        E.wait();
        pump(true);
        if (j.cancel) rp.cut_at_released();
        j.t_gen = since(t1);
        j.completion_tokens = rp.consumed();
        if (E.signals_on() && (j.want_logprobs || j.want_signals)) build_signals(j);
        if (j.want_probe) build_probe(j);
        j.reasoning = rp.reasoning();
        j.content = rp.content();
        j.has_reasoning = ruby::ChatFormat::starts_in_reasoning(j.prompt.effort);
        j.calls = rp.tool_calls(j.tool_error);
        // the arguments typed by the tool's schema (a string parameter stays a string; others parse as JSON)
        std::vector<std::pair<std::string, std::vector<std::pair<std::string, std::string>>>> ckey;
        for (auto& c : j.calls) {
            c.id = (j.api == "anthropic" ? "toolu_" : "call_") + rand_hex(24);
            json args = json::object();
            std::vector<std::pair<std::string, std::string>> rendered;
            const json* props = nullptr;
            if (j.tool_schemas.contains(c.name)) {
                const json& sc = j.tool_schemas[c.name];
                if (sc.is_object() && sc.contains("properties") && sc["properties"].is_object()) props = &sc["properties"];
            }
            for (auto& [k, raw] : c.args) {
                std::string type;
                if (props && props->contains(k) && (*props)[k].is_object() && (*props)[k].contains("type") &&
                    (*props)[k]["type"].is_string())
                    type = (*props)[k]["type"].get<std::string>();
                json v = raw;
                if (type != "string") {
                    try {
                        v = json::parse(raw);
                    } catch (...) {
                        v = raw;
                    }
                }
                args[k] = v;
                rendered.push_back({k, render_arg(v)});
            }
            j.call_args.push_back(args);
            ckey.push_back({c.name, rendered});
        }
        if (j.cancel) j.finish = "cancelled";
        else if (rp.stop_hit()) {
            j.finish = "stop_sequence";
            j.stop_seq = rp.stop_string();
        } else if (!j.calls.empty()) j.finish = "tool_calls";
        else if (rp.eog()) j.finish = "stop";
        else j.finish = "length";
        // the session now holds the prompt and the reply's tokens (and those past a cut: generated, not released)
        live_ok_ = true;
        {
            const auto h = E.history();
            dev_.assign(h.begin(), h.begin() + E.pos());
        }
        // the record: the reply as history = the tokens released (+ the cut token's released text) + the template's
        // closing (</think> if the reply stopped inside its reasoning)
        int kept = 0;
        std::string tail;
        rp.kept(kept, tail);
        const auto gen = E.generated();
        Record rec;
        rec.effort = j.prompt.effort;
        rec.reasoning = j.has_reasoning ? ruby::trim_ws(j.reasoning) : "";
        rec.content = ruby::trim_ws(j.content);
        rec.calls = calls_key(ckey);
        rec.body.assign(gen.begin(), gen.begin() + std::min(kept, (int) gen.size()));
        const auto tt = fmt.data(tail);
        rec.body.insert(rec.body.end(), tt.begin(), tt.end());
        if (rp.in_reasoning() && j.has_reasoning) {
            const auto c = fmt.enc("</think>");
            rec.body.insert(rec.body.end(), c.begin(), c.end());
        }
        const auto ie = fmt.enc("<|im_end|>");
        rec.body.insert(rec.body.end(), ie.begin(), ie.end());
        records_.push_back(rec);
        if (records_.size() > 64) records_.pop_front();
        // the session as the next turn will see it: prompt + released reply (the pending token may be the next one)
        std::vector<int32_t> want(toks);
        want.insert(want.end(), gen.begin(), gen.begin() + std::min(kept, (int) gen.size()));
        const int lp = E.pos();
        const bool clean = lp <= (int) want.size() && prefix_of(E.history(), lp, want) && lp >= (int) want.size() - 1;
        idle_ = {};
        idle_.pending = true;
        idle_.want = want;
        idle_.rebuild = !clean && kept > 0;
        idle_.from = P - 1;
        if (g_verbose || true)
            std::fprintf(stderr,
                         "[%s] prompt %d tok (%d cached, from %s) %.2f s %.0f tok/s | wait %.2f s | reply %d tok %.2f s "
                         "%.1f tok/s | %s%s\n",
                         j.api.c_str(), P, best, from, j.t_prompt, (P - best) / std::max(j.t_prompt, 1e-9), j.t_wait,
                         j.completion_tokens, j.t_gen, j.completion_tokens / std::max(j.t_gen, 1e-9), j.finish.c_str(),
                         idle_.rebuild ? " (session rebuilt to the released reply while idle)" : "");
    }
    void cancelled(Job& j, clk::time_point t0) {
        j.finish = "cancelled";
        j.t_prompt = since(t0);
        std::fprintf(stderr, "[%s] cancelled while reading the prompt (%d tok, %.2f s)\n", j.api.c_str(), j.prompt_tokens,
                     j.t_prompt);
    }
    // while idle: the turn's end as a snapshot; after a cut (stop string, a client gone, max_tokens inside a window),
    // first the session rebuilt from the prompt snapshot through the released reply
    void idle_work() {
        Idle w = idle_;
        idle_ = {};
        if (!w.pending) return;
        if (w.rebuild) {
            auto e = find_entry(w.from, w.want);
            if (!e || !(e->kv || prefix_of(e->hist, e->pos, dev_))) return;
            const auto t0 = clk::now();
            restore(*e);
            if (!run_span(w.want, w.from, (int) w.want.size(), nullptr)) {
                std::fprintf(stderr, "  [cache] rebuild interrupted by a request\n");
                return;
            }
            if (g_verbose)
                std::fprintf(stderr, "  [cache] session rebuilt through the released reply (%d tok, %.2f s)\n",
                             (int) w.want.size() - w.from, since(t0));
        }
        add_entry("turn end");
    }

    // ---- white-box signals (--signals): the reply's tokens with their signals, as the API fields
    void build_signals(Job& j) {
        const auto sig = E.signals(j.top_logprobs);
        const int n = std::min(j.completion_tokens, (int) sig.size());
        auto bytes = [](const std::string& t) {
            json a = json::array();
            for (unsigned char ch : t) a.push_back((int) ch);
            return a;
        };
        auto is_eog = [&](int32_t t) { return tk.is_eog(t); };
        if (j.want_logprobs) {
            json content = json::array(), reasoning = json::array();
            for (int i = 0; i < n; ++i) {
                const auto& s = sig[i];
                if (is_eog(s.token)) continue;
                const std::string t = tk.piece(s.token);
                json top = json::array();
                for (auto& [id, lp] : s.top) {
                    const std::string tt = tk.piece(id);
                    top.push_back({{"token", tt}, {"logprob", lp}, {"bytes", bytes(tt)}});
                }
                json e = {{"token", t}, {"logprob", s.logprob}, {"bytes", bytes(t)}, {"top_logprobs", top}};
                (s.span == 0 ? reasoning : content).push_back(e);
            }
            j.logprobs = {{"content", content}};
            if (!reasoning.empty()) j.logprobs["reasoning_content"] = reasoning;
        }
        if (j.want_signals) {
            json ids = json::array(), lp = json::array(), ent = json::array(), mg = json::array(), sp = json::array();
            struct Tot { int n = 0, acc = 0, rej = 0; double ent = 0, lp = 0; } tot[2];
            for (int i = 0; i < n; ++i) {
                const auto& s = sig[i];
                ids.push_back(s.token);
                lp.push_back(s.logprob);
                ent.push_back(s.entropy);
                mg.push_back(s.margin);
                sp.push_back(s.span == 0 ? "thinking" : "answer");
                Tot& t = tot[s.span == 0 ? 0 : 1];
                ++t.n;
                t.ent += s.entropy;
                t.lp += s.logprob;
                t.acc += s.drafts_accepted;
                t.rej += s.drafts_rejected;
            }
            auto tj = [](const Tot& t) {
                return json{{"tokens", t.n},
                            {"mean_entropy", t.n ? t.ent / t.n : 0.0},
                            {"mean_logprob", t.n ? t.lp / t.n : 0.0},
                            {"drafts_accepted", t.acc},
                            {"drafts_rejected", t.rej}};
            };
            const auto h = E.routing_hist();
            const int L = (int) (h.size() / 2 / 256), X = 256;
            auto hj = [&](int span) {
                json a = json::array();
                for (int l = 0; l < L; ++l) {
                    json r = json::array();
                    for (int e = 0; e < X; ++e) r.push_back(h[((size_t) span * L + l) * X + e]);
                    a.push_back(r);
                }
                return a;
            };
            j.ruby_signals = {{"tokens", n},
                              {"token_ids", ids},
                              {"logprob", lp},
                              {"entropy", ent},
                              {"margin", mg},
                              {"span", sp},
                              {"spans", {{"thinking", tj(tot[0])}, {"answer", tj(tot[1])}}},
                              {"routing", {{"layers", L}, {"experts", X}, {"thinking", hj(0)}, {"answer", hj(1)}}}};
        }
    }

    // ---- white-box probe readout (--probe-layers): the generated tokens' layer inputs, fp16, base64 per layer
    static std::string b64(const uint8_t* p, size_t n) {
        static const char* t = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        std::string o;
        o.reserve((n + 2) / 3 * 4);
        for (size_t i = 0; i < n; i += 3) {
            const uint32_t v = (uint32_t) p[i] << 16 | (i + 1 < n ? (uint32_t) p[i + 1] << 8 : 0) | (i + 2 < n ? p[i + 2] : 0);
            o += t[v >> 18 & 63];
            o += t[v >> 12 & 63];
            o += i + 1 < n ? t[v >> 6 & 63] : '=';
            o += i + 2 < n ? t[v & 63] : '=';
        }
        return o;
    }
    void build_probe(Job& j) {
        const int n = std::min(E.probe_count(), j.completion_tokens);
        const auto raw = E.probe_live(n);
        const int Lp = (int) cfg.probe_layers.size();
        const size_t ne = n > 0 ? raw.size() / ((size_t) n * Lp) : 0;
        json data = json::object();
        for (int k = 0; k < Lp; ++k) {
            std::vector<uint16_t> lay((size_t) n * ne);
            for (int i = 0; i < n; ++i)
                std::copy(raw.begin() + ((size_t) i * Lp + k) * ne, raw.begin() + ((size_t) i * Lp + k + 1) * ne, lay.begin() + (size_t) i * ne);
            data[std::to_string(cfg.probe_layers[k])] = b64((const uint8_t*) lay.data(), lay.size() * 2);
        }
        j.ruby_probe = {{"layers", cfg.probe_layers},
                        {"dim", (int) ne},
                        {"tokens", n},
                        {"dtype", "f16"},
                        {"what", "row i: the layer's input (after the hyper-connection mix) while the trunk ran generated token i"},
                        {"data", data}};
    }

    // ---- white-box snapshots (--snapshots): pinned prefix-cache entries by ID
    size_t pin_bytes_used() const { return entry_bytes(true); }
    json pin_json(const std::string& id, const Pin& p) const {
        return {{"id", id}, {"at", p.at}, {"tokens", p.e->pos}, {"bytes", p.e->fixed.bytes() + (p.e->kv ? p.e->kv->data.size() : 0)},
                {"kv_on_host", (bool) p.e->kv},
                {"sampling", {{"temperature", p.smp.temp}, {"top_p", p.smp.top_p}, {"top_k", p.smp.top_k},
                              {"min_p", p.smp.min_p}, {"seed", p.smp.seed}}}};
    }
    void unpin(std::map<std::string, Pin>::iterator it) {
        it->second.e->pins--;
        pins_.erase(it);
    }
    json do_save(const std::string& at, bool kv_host) {
        if (!have_last_) throw HttpError(409, "no request has run yet: nothing to snapshot");
        std::shared_ptr<Entry> e;
        if (at == "turn_end") {
            if (idle_.pending) idle_work();   // the session rebuilt to the released reply, its entry added
            if (!live_ok_) throw HttpError(409, "the session is not at a turn end (the last request was cancelled)");
            const int p = E.pos();
            e = find_entry(p, E.history());
            if (!e) e = add_entry("turn end");
        } else if (at == "prompt") {
            const int P = (int) last_toks_.size();
            e = find_entry(P - 1, last_toks_);
            if (e && !(e->kv || prefix_of(e->hist, e->pos, dev_))) e = nullptr;
        } else
            throw HttpError(400, "at: \"turn_end\" or \"prompt\"");
        if (!e) throw HttpError(409, "the state at \"" + at + "\" is no longer held");
        const auto t0 = clk::now();
        E.flush_saves();   // its snapshot landed in host memory
        if (kv_host && !e->kv) {   // its KV rows copied off the device now (else: when a request would overwrite them)
            auto blob = std::make_shared<KvBlob>();
            E.save_kv(blob->data, e->pos);
            blob->rows = e->pos;
            e->kv = blob;
        }
        const double ms = since(t0) * 1000;
        Pin pin;
        pin.e = e;
        pin.smp = last_smp_;
        pin.at = at;
        pin.seq = ++pin_seq_;
        const std::string id = "snap_" + rand_hex(12);
        e->pins++;
        e->used = ++tick_;
        pins_[id] = pin;
        // the cap: the oldest pinned snapshots go first (never the new one)
        json evicted = json::array();
        const size_t cap = (size_t) (cfg.snap_gib * 1073741824.0);
        while (pins_.size() > 1 && ((int) pins_.size() > cfg.snap_max || pin_bytes_used() > cap)) {
            auto old = pins_.end();
            for (auto i = pins_.begin(); i != pins_.end(); ++i)
                if (i->first != id && (old == pins_.end() || i->second.seq < old->second.seq)) old = i;
            if (old == pins_.end()) break;
            evicted.push_back(old->first);
            unpin(old);
        }
        evict();
        json r = pin_json(id, pins_[id]);
        r["ms"] = ms;
        r["evicted"] = evicted;
        if (g_verbose || true)
            std::fprintf(stderr, "[snapshot] save %s at %s: %d tokens, %.0f MiB, %.2f ms\n", id.c_str(), at.c_str(), e->pos,
                         r["bytes"].get<double>() / 1048576.0, ms);
        return r;
    }
    json do_load(const std::string& id) {
        auto it = pins_.find(id);
        if (it == pins_.end()) throw HttpError(404, "no snapshot " + id + " (unknown, dropped or evicted)");
        Pin& p = it->second;
        if (!(p.e->kv || prefix_of(p.e->hist, p.e->pos, dev_))) throw HttpError(409, "snapshot " + id + " lost its KV rows");
        idle_ = {};   // a pending turn-end rebuild belongs to the state being left
        const auto t0 = clk::now();
        restore(*p.e);
        E.sync();
        const double ms = since(t0) * 1000;
        load_smp_ = p.smp;
        load_smp_pending_ = true;
        json r = pin_json(id, p);
        r["ms"] = ms;
        std::fprintf(stderr, "[snapshot] load %s: %d tokens, %.2f ms\n", id.c_str(), p.e->pos, ms);
        return r;
    }
    json do_drop(const std::string& id) {
        auto it = pins_.find(id);
        if (it == pins_.end()) throw HttpError(404, "no snapshot " + id);
        unpin(it);
        evict();
        return {{"id", id}, {"dropped", true}};
    }
    json do_list() {
        json a = json::array();
        std::vector<std::pair<uint64_t, std::string>> order;
        for (auto& [id, p] : pins_) order.push_back({p.seq, id});
        std::sort(order.begin(), order.end());
        for (auto& [sq, id] : order) a.push_back(pin_json(id, pins_[id]));
        return {{"snapshots", a}, {"bytes", pin_bytes_used()}, {"max", cfg.snap_max},
                {"cap_bytes", (size_t) (cfg.snap_gib * 1073741824.0)}};
    }

    struct Idle {
        bool pending = false, rebuild = false;
        std::vector<int32_t> want;
        int from = 0;
    };

    ruby::Engine& E;
    const ruby::Tokenizer& tk;
    ruby::ChatFormat fmt;
    const Config& cfg;
    std::thread thread_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<std::shared_ptr<Job>> queue_;
    Job* current_ = nullptr;
    bool quit_ = false, idle_busy_ = false;
    // engine-thread state
    std::vector<std::shared_ptr<Entry>> entries_;
    std::deque<Record> records_;
    std::vector<int32_t> dev_, current_toks_;
    bool live_ok_ = false;
    uint64_t tick_ = 0;
    Idle idle_;
    // white-box snapshots
    std::map<std::string, Pin> pins_;
    uint64_t pin_seq_ = 0;
    ruby::Sampling last_smp_, load_smp_;
    std::vector<int32_t> last_toks_;
    bool have_last_ = false, load_smp_pending_ = false;
};

// ---- request parsing (both APIs to one Job)

std::string content_text(const json& c, const char* where) {
    if (c.is_null()) return "";
    if (c.is_string()) return c.get<std::string>();
    if (c.is_array()) {
        std::string s;
        for (const auto& p : c) {
            if (p.is_string()) { s += p.get<std::string>(); continue; }
            const std::string ty = p.value("type", "");
            if (ty == "text" || ty == "input_text") s += p.value("text", "");
            else if (ty == "image" || ty == "image_url" || ty == "input_image" || ty == "document" || ty == "input_audio" ||
                     ty == "audio")
                throw BadRequest(std::string(where) + ": " + ty + " content is not supported (text-only model build)");
            // other part types (cache hints, ...) carry no text
        }
        return s;
    }
    throw BadRequest(std::string(where) + ": content must be a string or an array of parts");
}

void sampling_common(const json& b, Job& j, const Config& cfg) {
    j.smp = cfg.smp;
    j.smp.seed = rand_seed();
    if (b.contains("temperature") && b["temperature"].is_number()) { j.smp.temp = b["temperature"].get<float>(); j.smp_set |= kSetTemp; }
    if (b.contains("top_p") && b["top_p"].is_number()) { j.smp.top_p = b["top_p"].get<float>(); j.smp_set |= kSetTopP; }
    if (b.contains("top_k") && b["top_k"].is_number()) { j.smp.top_k = b["top_k"].get<int>(); j.smp_set |= kSetTopK; }
    if (b.contains("min_p") && b["min_p"].is_number()) { j.smp.min_p = b["min_p"].get<float>(); j.smp_set |= kSetMinP; }
    if (b.contains("seed") && b["seed"].is_number_integer()) { j.smp.seed = b["seed"].get<uint64_t>(); j.smp_set |= kSetSeed; }
    if (j.smp.top_k <= 0) j.smp.top_k = 20;   // (the device sampler's candidate list)
    if (j.smp.top_p <= 0 || j.smp.top_p > 1) j.smp.top_p = 1.0f;
    if (j.smp.temp < 0) j.smp.temp = 0;
}

// white-box signals asked for: "logprobs" / "top_logprobs" (OpenAI), "ruby_signals" (both APIs); need --signals
void signals_request(const json& b, Job& j, const Config& cfg) {
    if (b.contains("logprobs") && b["logprobs"].is_boolean()) j.want_logprobs = b["logprobs"].get<bool>();
    if (b.contains("top_logprobs") && b["top_logprobs"].is_number_integer()) {
        j.top_logprobs = b["top_logprobs"].get<int>();
        if (j.top_logprobs < 0 || j.top_logprobs > 20) throw BadRequest("top_logprobs: 0 to 20");
    }
    if (b.contains("ruby_signals") && b["ruby_signals"].is_boolean()) j.want_signals = b["ruby_signals"].get<bool>();
    if (b.contains("ruby_probe") && b["ruby_probe"].is_boolean()) j.want_probe = b["ruby_probe"].get<bool>();
    if (j.want_probe && cfg.probe_layers.empty()) throw BadRequest("ruby_probe: start ruby-server with --probe-layers");
    if ((j.want_logprobs || j.want_signals) && !cfg.signals)
        throw BadRequest("logprobs / ruby_signals: start ruby-server with --signals");
}

std::string effort_from(const std::string& s, const std::string& dflt) {
    if (s == "none" || s == "off" || s == "disabled") return "off";
    if (s == "minimal" || s == "low") return "low";
    if (s == "medium" || s == "high") return "high";
    if (s == "xhigh" || s == "max") return "xhigh";
    return dflt;
}

void add_tool(const json& fn, Job& j) {   // fn: {"name", "description", "parameters"}
    json t = {{"type", "function"}, {"function", fn}};
    j.prompt.tools.push_back(py_json(t));
    if (fn.contains("name") && fn["name"].is_string())
        j.tool_schemas[fn["name"].get<std::string>()] = fn.contains("parameters") ? fn["parameters"] : json::object();
}

ruby::ToolCall tool_call_from(const std::string& id, const std::string& name, const json& args) {
    ruby::ToolCall c;
    c.id = id;
    c.name = name;
    if (args.is_object())
        for (auto it = args.begin(); it != args.end(); ++it) c.args.push_back({it.key(), render_arg(it.value())});
    else if (!args.is_null())
        throw BadRequest("tool call " + name + ": arguments must be a JSON object");
    return c;
}

std::shared_ptr<Job> parse_openai(const json& b, const Config& cfg) {
    auto j = std::make_shared<Job>();
    j->api = "openai";
    if (!b.contains("messages") || !b["messages"].is_array()) throw BadRequest("messages: required array");
    if (b.contains("n") && b["n"].is_number() && b["n"].get<int>() != 1) throw BadRequest("n: only 1 is supported");
    for (const auto& m : b["messages"]) {
        ruby::ChatMsg cm;
        cm.role = m.value("role", "");
        if (cm.role == "function") cm.role = "tool";
        cm.content = content_text(m.contains("content") ? m["content"] : json(), "messages");
        if (cm.role == "assistant") {
            for (const char* k : {"reasoning_content", "reasoning", "thinking"})
                if (m.contains(k) && m[k].is_string()) {
                    cm.reasoning = m[k].get<std::string>();
                    cm.has_reasoning = true;
                    break;
                }
            if (m.contains("tool_calls") && m["tool_calls"].is_array())
                for (const auto& tc : m["tool_calls"]) {
                    const json fn = tc.value("function", json::object());
                    json args = json::object();
                    if (fn.contains("arguments")) {
                        if (fn["arguments"].is_string()) {
                            const std::string a = fn["arguments"].get<std::string>();
                            if (!ruby::trim_ws(a).empty()) {
                                try {
                                    args = json::parse(a);
                                } catch (...) {
                                    throw BadRequest("tool call arguments are not JSON");
                                }
                            }
                        } else args = fn["arguments"];
                    }
                    cm.tool_calls.push_back(tool_call_from(tc.value("id", ""), fn.value("name", ""), args));
                }
        }
        if (cm.role == "tool") cm.tool_call_id = m.value("tool_call_id", "");
        if (cm.role != "system" && cm.role != "developer" && cm.role != "user" && cm.role != "assistant" && cm.role != "tool")
            throw BadRequest("messages: unsupported role '" + cm.role + "'");
        j->prompt.msgs.push_back(std::move(cm));
    }
    if (b.contains("tools") && b["tools"].is_array())
        for (const auto& t : b["tools"]) {
            if (t.contains("function") && t["function"].is_object()) add_tool(t["function"], *j);
            else if (t.contains("name")) add_tool(t, *j);
        }
    if (b.contains("tool_choice") && b["tool_choice"].is_string() && b["tool_choice"] == "none") {
        j->prompt.tools.clear();
        j->tool_schemas = json::object();
    }
    std::string eff = cfg.effort;
    if (b.contains("reasoning_effort") && b["reasoning_effort"].is_string()) eff = effort_from(b["reasoning_effort"], eff);
    if (b.contains("reasoning") && b["reasoning"].is_object() && b["reasoning"].contains("effort") && b["reasoning"]["effort"].is_string())
        eff = effort_from(b["reasoning"]["effort"], eff);
    if (b.contains("chat_template_kwargs") && b["chat_template_kwargs"].is_object()) {
        const json& k = b["chat_template_kwargs"];
        if (k.contains("reasoning_effort") && k["reasoning_effort"].is_string()) eff = effort_from(k["reasoning_effort"], eff);
        if (k.contains("enable_thinking") && k["enable_thinking"].is_boolean())
            eff = k["enable_thinking"].get<bool>() ? (eff == "off" ? "high" : eff) : "off";
    }
    j->prompt.effort = eff;
    sampling_common(b, *j, cfg);
    signals_request(b, *j, cfg);
    j->max_tokens = cfg.max_tokens;
    for (const char* k : {"max_completion_tokens", "max_tokens"})
        if (b.contains(k) && b[k].is_number_integer()) { j->max_tokens = b[k].get<int>(); break; }
    if (j->max_tokens < 1) throw BadRequest("max_tokens: at least 1");
    if (b.contains("stop")) {
        if (b["stop"].is_string()) j->stops.push_back(b["stop"].get<std::string>());
        else if (b["stop"].is_array())
            for (const auto& s : b["stop"])
                if (s.is_string()) j->stops.push_back(s.get<std::string>());
    }
    return j;
}

std::shared_ptr<Job> parse_anthropic(const json& b, const Config& cfg) {
    auto j = std::make_shared<Job>();
    j->api = "anthropic";
    if (!b.contains("messages") || !b["messages"].is_array()) throw BadRequest("messages: required array");
    if (b.contains("system")) {
        const std::string s = b["system"].is_array() ? [&] {
            std::string t;
            for (const auto& p : b["system"]) {
                if (p.is_object() && p.value("type", "") == "text") {
                    if (!t.empty()) t += "\n\n";
                    t += p.value("text", "");
                }
            }
            return t;
        }() : content_text(b["system"], "system");
        if (!s.empty()) j->prompt.msgs.push_back({"system", s});
    }
    for (const auto& m : b["messages"]) {
        const std::string role = m.value("role", "");
        const json c = m.contains("content") ? m["content"] : json("");
        if (role != "user" && role != "assistant") throw BadRequest("messages: role must be user or assistant");
        if (c.is_string()) {
            j->prompt.msgs.push_back({role, c.get<std::string>()});
            continue;
        }
        if (!c.is_array()) throw BadRequest("messages: content must be a string or an array of blocks");
        if (role == "user") {
            std::string text;
            for (const auto& blk : c) {
                const std::string ty = blk.value("type", "");
                if (ty == "tool_result") {
                    ruby::ChatMsg t;
                    t.role = "tool";
                    t.tool_call_id = blk.value("tool_use_id", "");
                    t.content = blk.contains("content") ? content_text(blk["content"], "tool_result") : "";
                    if (blk.value("is_error", false)) t.content = "Error: " + t.content;
                    j->prompt.msgs.push_back(std::move(t));
                } else if (ty == "text") {
                    text += blk.value("text", "");
                } else if (ty == "image" || ty == "document") {
                    throw BadRequest(ty + " blocks are not supported (text-only model build)");
                }
            }
            if (!text.empty()) j->prompt.msgs.push_back({"user", text});
        } else {
            ruby::ChatMsg a;
            a.role = "assistant";
            for (const auto& blk : c) {
                const std::string ty = blk.value("type", "");
                if (ty == "thinking") {
                    a.reasoning += blk.value("thinking", "");
                    a.has_reasoning = true;
                } else if (ty == "text") {
                    a.content += blk.value("text", "");
                } else if (ty == "tool_use") {
                    a.tool_calls.push_back(tool_call_from(blk.value("id", ""), blk.value("name", ""),
                                                          blk.contains("input") ? blk["input"] : json::object()));
                }
            }
            j->prompt.msgs.push_back(std::move(a));
        }
    }
    if (b.contains("tools") && b["tools"].is_array())
        for (const auto& t : b["tools"]) {
            if (!t.contains("name") || (t.contains("type") && t["type"].is_string() && t["type"] != "custom")) continue;
            json fn = {{"name", t["name"]}};
            if (t.contains("description")) fn["description"] = t["description"];
            fn["parameters"] = t.contains("input_schema") ? t["input_schema"] : json::object();
            add_tool(fn, *j);
        }
    if (b.contains("tool_choice") && b["tool_choice"].is_object() && b["tool_choice"].value("type", "") == "none") {
        j->prompt.tools.clear();
        j->tool_schemas = json::object();
    }
    std::string eff = cfg.effort;
    if (b.contains("thinking") && b["thinking"].is_object()) {
        const std::string ty = b["thinking"].value("type", "");
        if (ty == "disabled") eff = "off";
        else if (ty == "enabled") {
            const int budget = b["thinking"].value("budget_tokens", 0);
            eff = budget > 0 && budget < 4096 ? "low" : "high";
        } else if (ty == "adaptive") eff = "high";
    }
    if (b.contains("output_config") && b["output_config"].is_object() && b["output_config"].contains("effort") &&
        b["output_config"]["effort"].is_string())
        eff = effort_from(b["output_config"]["effort"], eff);
    j->prompt.effort = eff;
    sampling_common(b, *j, cfg);
    signals_request(b, *j, cfg);
    j->max_tokens = b.contains("max_tokens") && b["max_tokens"].is_number_integer() ? b["max_tokens"].get<int>() : cfg.max_tokens;
    if (j->max_tokens < 1) throw BadRequest("max_tokens: at least 1");
    if (b.contains("stop_sequences") && b["stop_sequences"].is_array())
        for (const auto& s : b["stop_sequences"])
            if (s.is_string()) j->stops.push_back(s.get<std::string>());
    return j;
}

// ---- responses

std::string sse(const json& d) { return "data: " + d.dump(-1, ' ', false, json::error_handler_t::replace) + "\n\n"; }
std::string sse(const char* ev, const json& d) {
    return std::string("event: ") + ev + "\n" + sse(d);
}
std::string dump(const json& d) { return d.dump(-1, ' ', false, json::error_handler_t::replace); }

json openai_error(const std::string& msg, const char* type = "invalid_request_error") {
    return {{"error", {{"message", msg}, {"type", type}, {"code", nullptr}}}};
}
json anthropic_error(const std::string& msg, const char* type = "invalid_request_error") {
    return {{"type", "error"}, {"error", {{"type", type}, {"message", msg}}}};
}

json openai_usage(const Job& j) {
    return {{"prompt_tokens", j.prompt_tokens},
            {"completion_tokens", j.completion_tokens},
            {"total_tokens", j.prompt_tokens + j.completion_tokens},
            {"prompt_tokens_details", {{"cached_tokens", j.cached_tokens}}}};
}
json timings(const Job& j) {
    return {{"cache_n", j.cached_tokens},
            {"prompt_n", j.prompt_tokens - j.cached_tokens},
            {"prompt_ms", j.t_prompt * 1000},
            {"prompt_per_second", (j.prompt_tokens - j.cached_tokens) / std::max(j.t_prompt, 1e-9)},
            {"predicted_n", j.completion_tokens},
            {"predicted_ms", j.t_gen * 1000},
            {"predicted_per_second", j.completion_tokens / std::max(j.t_gen, 1e-9)}};
}
std::string openai_finish(const Job& j) {
    if (j.finish == "tool_calls") return "tool_calls";
    if (j.finish == "length") return "length";
    return "stop";
}
json openai_tool_calls(const Job& j) {
    json a = json::array();
    for (size_t i = 0; i < j.calls.size(); ++i)
        a.push_back({{"index", (int) i},
                     {"id", j.calls[i].id},
                     {"type", "function"},
                     {"function", {{"name", j.calls[i].name}, {"arguments", dump(j.call_args[i])}}}});
    return a;
}
std::string anthropic_stop(const Job& j) {
    if (j.finish == "tool_calls") return "tool_use";
    if (j.finish == "length") return "max_tokens";
    if (j.finish == "stop_sequence") return "stop_sequence";
    return "end_turn";
}
json anthropic_usage(const Job& j) {
    return {{"input_tokens", j.prompt_tokens - j.cached_tokens},
            {"cache_creation_input_tokens", 0},
            {"cache_read_input_tokens", j.cached_tokens},
            {"output_tokens", j.completion_tokens}};
}

class Server {
public:
    Server(Worker& w, const Config& cfg, const ruby::Tokenizer& tk) : w(w), cfg(cfg), tk(tk) {}

    void routes(httplib::Server& svr) {
        svr.set_default_headers({{"Access-Control-Allow-Origin", "*"}});
        svr.Options(R"(.*)", [](const httplib::Request& req, httplib::Response& res) {
            res.set_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS");
            const std::string h = req.get_header_value("Access-Control-Request-Headers");
            res.set_header("Access-Control-Allow-Headers",
                           h.empty() ? "Authorization, x-api-key, anthropic-version, anthropic-beta, Content-Type" : h);
            if (req.get_header_value("Access-Control-Request-Private-Network") == "true")
                res.set_header("Access-Control-Allow-Private-Network", "true");
            res.set_header("Access-Control-Max-Age", "86400");
            res.status = 204;
        });
        auto health = [](const httplib::Request&, httplib::Response& res) {
            const ruby::HostMem m = ruby::host_mem();
            res.set_content(dump({{"status", "ok"}, {"host_mem", {{"free_mb", m.free_mb}, {"total_mb", m.total_mb}}}}),
                            "application/json");
        };
        svr.Get("/health", health);
        svr.Get("/v1/health", health);
        svr.Get("/host/memory", [](const httplib::Request& q, httplib::Response& res) {
            int top = 8;
            if (q.has_param("top")) top = std::clamp(std::atoi(q.get_param_value("top").c_str()), 0, 100);
            const ruby::HostMem m = ruby::host_mem();
            json procs = json::array();
            for (const ruby::ProcMem& p : ruby::top_processes(top))
                procs.push_back({{"name", p.name}, {"count", p.count}, {"ws_mb", p.ws_mb}, {"private_mb", p.private_mb}});
            res.set_content(dump({{"free_mb", m.free_mb}, {"total_mb", m.total_mb}, {"top", procs}}), "application/json");
        });
        auto models = [this](const httplib::Request&, httplib::Response& res) {
            json m = {{"id", cfg.alias}, {"object", "model"}, {"created", unix_now()}, {"owned_by", "ruby"},
                      {"type", "model"}, {"display_name", cfg.alias}, {"created_at", "2026-01-01T00:00:00Z"},
                      {"meta", {{"n_ctx_train", cfg.ctx}, {"n_ctx", cfg.ctx}}}};
            res.set_content(dump({{"object", "list"}, {"data", json::array({m})}, {"has_more", false},
                                  {"first_id", cfg.alias}, {"last_id", cfg.alias}}),
                            "application/json");
        };
        svr.Get("/v1/models", models);
        svr.Get("/models", models);
        auto props = [this](const httplib::Request&, httplib::Response& res) {
            json p = {{"default_generation_settings",
                       {{"n_ctx", cfg.ctx},
                        {"params", {{"temperature", cfg.smp.temp}, {"top_k", cfg.smp.top_k}, {"top_p", cfg.smp.top_p},
                                    {"min_p", cfg.smp.min_p}, {"n_predict", cfg.max_tokens}}}}},
                      {"total_slots", 1},
                      {"model_alias", cfg.alias},
                      {"model_path", cfg.alias},
                      {"modalities", {{"vision", false}, {"audio", false}}},
                      {"build_info", "ruby-server (M4b)"},
                      {"is_sleeping", false}};
            res.set_content(dump(p), "application/json");
        };
        svr.Get("/props", props);
        svr.Get("/v1/props", props);
        svr.Post("/v1/chat/completions", [this](const httplib::Request& q, httplib::Response& r) { chat(q, r, false); });
        svr.Post("/chat/completions", [this](const httplib::Request& q, httplib::Response& r) { chat(q, r, false); });
        svr.Post("/v1/messages", [this](const httplib::Request& q, httplib::Response& r) { chat(q, r, true); });
        svr.Post("/v1/messages/count_tokens", [this](const httplib::Request& q, httplib::Response& r) { count(q, r); });
        if (cfg.snap_max > 0) {   // white-box snapshots: no routes without --snapshots
            auto ctl = [this](const httplib::Request& q, httplib::Response& res, const std::function<json()>& f) {
                if (!authorized(q)) return fail(res, false, 401, "invalid api key", "authentication_error");
                try {
                    res.set_content(dump(f()), "application/json");
                } catch (const HttpError& e) {
                    fail(res, false, e.status, e.what(), e.status == 404 ? "not_found_error" : "invalid_request_error");
                } catch (const json::exception& e) {
                    fail(res, false, 400, std::string("invalid JSON: ") + e.what(), "invalid_request_error");
                }
            };
            svr.Post("/snapshot", [this, ctl](const httplib::Request& q, httplib::Response& r) {
                ctl(q, r, [&] {
                    json b = q.body.empty() ? json::object() : json::parse(q.body);
                    const std::string at = b.contains("at") && b["at"].is_string() ? b["at"].get<std::string>() : "turn_end";
                    const bool kv = b.contains("kv") && b["kv"].is_boolean() && b["kv"].get<bool>();
                    return w.snap_save(at, kv);
                });
            });
            svr.Get("/snapshot", [this, ctl](const httplib::Request& q, httplib::Response& r) {
                ctl(q, r, [&] { return w.snap_list(); });
            });
            svr.Post(R"(/snapshot/([A-Za-z0-9_]+)/load)", [this, ctl](const httplib::Request& q, httplib::Response& r) {
                ctl(q, r, [&] { return w.snap_load(q.matches[1].str()); });
            });
            svr.Delete(R"(/snapshot/([A-Za-z0-9_]+))", [this, ctl](const httplib::Request& q, httplib::Response& r) {
                ctl(q, r, [&] { return w.snap_drop(q.matches[1].str()); });
            });
        }
        svr.set_error_handler([](const httplib::Request& req, httplib::Response& res) {
            if (res.status == 404 && res.body.empty())
                res.set_content(dump(openai_error("no route " + req.method + " " + req.path, "not_found_error")),
                                "application/json");
        });
        svr.set_exception_handler([](const httplib::Request&, httplib::Response& res, std::exception_ptr ep) {
            std::string m = "internal error";
            try {
                std::rethrow_exception(ep);
            } catch (const std::exception& e) {
                m = e.what();
            } catch (...) {
            }
            res.status = 500;
            res.set_content(dump(openai_error(m, "server_error")), "application/json");
        });
    }

private:
    bool authorized(const httplib::Request& q) const {
        if (cfg.api_key.empty()) return true;
        if (q.get_header_value("x-api-key") == cfg.api_key) return true;
        return q.get_header_value("Authorization") == "Bearer " + cfg.api_key;
    }
    void fail(httplib::Response& res, bool anth, int status, const std::string& msg, const char* type) {
        res.status = status;
        res.set_content(dump(anth ? anthropic_error(msg, type) : openai_error(msg, type)), "application/json");
    }

    void count(const httplib::Request& q, httplib::Response& res) {
        if (!authorized(q)) return fail(res, true, 401, "invalid api key", "authentication_error");
        try {
            json b = json::parse(q.body);
            if (!b.contains("max_tokens")) b["max_tokens"] = 1;
            auto j = parse_anthropic(b, cfg);
            const auto t = w.format().tokens(j->prompt);
            res.set_content(dump({{"input_tokens", (int) t.ids.size()}}), "application/json");
        } catch (const json::exception& e) {
            fail(res, true, 400, std::string("invalid JSON: ") + e.what(), "invalid_request_error");
        } catch (const std::exception& e) {
            fail(res, true, 400, e.what(), "invalid_request_error");
        }
    }

    void chat(const httplib::Request& q, httplib::Response& res, bool anth) {
        if (!authorized(q)) return fail(res, anth, 401, "invalid api key", "authentication_error");
        json b;
        std::shared_ptr<Job> j;
        try {
            b = json::parse(q.body);
            j = anth ? parse_anthropic(b, cfg) : parse_openai(b, cfg);
        } catch (const json::exception& e) {
            return fail(res, anth, 400, std::string("invalid JSON: ") + e.what(), "invalid_request_error");
        } catch (const std::exception& e) {
            return fail(res, anth, 400, e.what(), "invalid_request_error");
        }
        const bool stream = b.value("stream", false);
        const bool usage = b.contains("stream_options") && b["stream_options"].is_object() &&
                           b["stream_options"].value("include_usage", false);
        const std::string model = b.contains("model") && b["model"].is_string() ? b["model"].get<std::string>() : cfg.alias;
        const std::string id = anth ? "msg_" + rand_hex(24) : "chatcmpl-" + rand_hex(24);
        w.submit(j);
        if (!stream) {
            std::deque<Event> ev;
            while (!j->take(ev, 100))
                if (q.is_connection_closed()) w.cancel(*j);
            if (j->finish == "error") return fail(res, anth, j->http_status, j->error, j->http_status == 400 ? "invalid_request_error" : "api_error");
            res.set_content(dump(anth ? anthropic_message(*j, id, model) : openai_message(*j, id, model)), "application/json");
            return;
        }
        res.set_header("Cache-Control", "no-cache");
        res.set_header("X-Accel-Buffering", "no");
        auto st = std::make_shared<StreamState>();
        res.set_chunked_content_provider(
            "text/event-stream",
            [this, j, st, anth, usage, id, model, &q](size_t, httplib::DataSink& sink) {
                auto put = [&](const std::string& s) {
                    if (!sink.write(s.data(), s.size())) {
                        w.cancel(*j);
                        return false;
                    }
                    return true;
                };
                const int64_t created = unix_now();
                if (!st->started) {
                    st->started = true;
                    if (anth) {
                        json msg = {{"id", id}, {"type", "message"}, {"role", "assistant"}, {"model", model},
                                    {"content", json::array()}, {"stop_reason", nullptr}, {"stop_sequence", nullptr},
                                    {"usage", {{"input_tokens", 0}, {"output_tokens", 0}}}};
                        if (!put(sse("message_start", {{"type", "message_start"}, {"message", msg}}))) return false;
                    } else {
                        json c = chunk(id, model, created, {{"role", "assistant"}, {"content", ""}}, nullptr);
                        if (!put(sse(c))) return false;
                    }
                }
                for (;;) {
                    std::deque<Event> ev;
                    const bool end = j->take(ev, 100);
                    for (auto& e : ev) {
                        const bool r = e.kind == Event::Reasoning;
                        if (anth) {
                            const char* kind = r ? "thinking" : "text";
                            if (st->block != kind) {
                                if (!st->block.empty() && !close_block(put, *st)) return false;
                                st->block = kind;
                                json cb = r ? json{{"type", "thinking"}, {"thinking", ""}, {"signature", ""}}
                                            : json{{"type", "text"}, {"text", ""}};
                                if (!put(sse("content_block_start", {{"type", "content_block_start"}, {"index", st->index},
                                                                    {"content_block", cb}})))
                                    return false;
                            }
                            json d = r ? json{{"type", "thinking_delta"}, {"thinking", e.text}}
                                       : json{{"type", "text_delta"}, {"text", e.text}};
                            if (!put(sse("content_block_delta", {{"type", "content_block_delta"}, {"index", st->index}, {"delta", d}})))
                                return false;
                        } else {
                            json d = r ? json{{"reasoning_content", e.text}} : json{{"content", e.text}};
                            if (!put(sse(chunk(id, model, created, d, nullptr)))) return false;
                        }
                    }
                    if (end) break;
                    if (q.is_connection_closed()) {
                        w.cancel(*j);
                        return false;
                    }
                }
                // the end
                if (j->finish == "error") {
                    put(sse(anth ? "error" : "error", anth ? anthropic_error(j->error, "api_error") : openai_error(j->error, "server_error")));
                    sink.done();
                    return true;
                }
                if (anth) {
                    if (!st->block.empty() && !close_block(put, *st)) return false;
                    for (size_t i = 0; i < j->calls.size(); ++i) {
                        json cb = {{"type", "tool_use"}, {"id", j->calls[i].id}, {"name", j->calls[i].name}, {"input", json::object()}};
                        if (!put(sse("content_block_start", {{"type", "content_block_start"}, {"index", st->index}, {"content_block", cb}})))
                            return false;
                        json d = {{"type", "input_json_delta"}, {"partial_json", dump(j->call_args[i])}};
                        if (!put(sse("content_block_delta", {{"type", "content_block_delta"}, {"index", st->index}, {"delta", d}})))
                            return false;
                        if (!put(sse("content_block_stop", {{"type", "content_block_stop"}, {"index", st->index}}))) return false;
                        ++st->index;
                    }
                    json md = {{"type", "message_delta"},
                               {"delta", {{"stop_reason", anthropic_stop(*j)},
                                          {"stop_sequence", j->finish == "stop_sequence" ? json(j->stop_seq) : json(nullptr)}}},
                               {"usage", anthropic_usage(*j)}};
                    if (j->want_signals) md["ruby_signals"] = j->ruby_signals;
                    if (j->want_probe) md["ruby_probe"] = j->ruby_probe;
                    if (!put(sse("message_delta", md))) return false;
                    if (!put(sse("message_stop", {{"type", "message_stop"}}))) return false;
                } else {
                    if (!j->calls.empty()) {
                        if (!put(sse(chunk(id, model, created, {{"tool_calls", openai_tool_calls(*j)}}, nullptr)))) return false;
                    }
                    json fin = chunk(id, model, created, json::object(), openai_finish(*j));
                    fin["timings"] = timings(*j);
                    if (j->want_logprobs) fin["choices"][0]["logprobs"] = j->logprobs;
                    if (j->want_signals) fin["ruby_signals"] = j->ruby_signals;
                    if (j->want_probe) fin["ruby_probe"] = j->ruby_probe;
                    if (!put(sse(fin))) return false;
                    if (usage) {
                        json u = {{"id", id}, {"object", "chat.completion.chunk"}, {"created", created}, {"model", model},
                                  {"choices", json::array()}, {"usage", openai_usage(*j)}};
                        if (!put(sse(u))) return false;
                    }
                    if (!put("data: [DONE]\n\n")) return false;
                }
                sink.done();
                return true;
            },
            [j, this](bool ok) {
                if (!ok) w.cancel(*j);
            });
    }

    struct StreamState {
        bool started = false;
        std::string block;
        int index = 0;
    };
    template <class Put>
    static bool close_block(Put& put, StreamState& st) {
        if (st.block == "thinking")
            if (!put(sse("content_block_delta", {{"type", "content_block_delta"}, {"index", st.index},
                                                 {"delta", {{"type", "signature_delta"}, {"signature", "ruby"}}}})))
                return false;
        if (!put(sse("content_block_stop", {{"type", "content_block_stop"}, {"index", st.index}}))) return false;
        ++st.index;
        st.block.clear();
        return true;
    }
    static json chunk(const std::string& id, const std::string& model, int64_t created, const json& delta, const json& finish) {
        return {{"id", id}, {"object", "chat.completion.chunk"}, {"created", created}, {"model", model},
                {"choices", json::array({{{"index", 0}, {"delta", delta}, {"finish_reason", finish}}})}};
    }
    json openai_message(const Job& j, const std::string& id, const std::string& model) const {
        json msg = {{"role", "assistant"}, {"content", j.content}};
        if (j.has_reasoning) msg["reasoning_content"] = j.reasoning;
        if (!j.calls.empty()) msg["tool_calls"] = openai_tool_calls(j);
        json ch = {{"index", 0}, {"message", msg}, {"finish_reason", openai_finish(j)}};
        if (j.want_logprobs) ch["logprobs"] = j.logprobs;
        json r = {{"id", id}, {"object", "chat.completion"}, {"created", unix_now()}, {"model", model},
                  {"choices", json::array({ch})}, {"usage", openai_usage(j)}, {"timings", timings(j)}};
        if (j.want_signals) r["ruby_signals"] = j.ruby_signals;
        if (j.want_probe) r["ruby_probe"] = j.ruby_probe;
        return r;
    }
    json anthropic_message(const Job& j, const std::string& id, const std::string& model) const {
        json content = json::array();
        if (j.has_reasoning && !j.reasoning.empty())
            content.push_back({{"type", "thinking"}, {"thinking", j.reasoning}, {"signature", "ruby"}});
        if (!j.content.empty() || j.calls.empty()) content.push_back({{"type", "text"}, {"text", j.content}});
        for (size_t i = 0; i < j.calls.size(); ++i)
            content.push_back({{"type", "tool_use"}, {"id", j.calls[i].id}, {"name", j.calls[i].name}, {"input", j.call_args[i]}});
        json r = {{"id", id}, {"type", "message"}, {"role", "assistant"}, {"model", model}, {"content", content},
                  {"stop_reason", anthropic_stop(j)},
                  {"stop_sequence", j.finish == "stop_sequence" ? json(j.stop_seq) : json(nullptr)},
                  {"usage", anthropic_usage(j)}};
        if (j.want_signals) r["ruby_signals"] = j.ruby_signals;
        if (j.want_probe) r["ruby_probe"] = j.ruby_probe;
        return r;
    }

    Worker& w;
    const Config& cfg;
    const ruby::Tokenizer& tk;
};

}  // namespace

int main(int argc, char** argv) {
    std::string model, host = "127.0.0.1", profile = "D:/models/qw4-strata/expert-profile-40x256.bin";
    int port = 8080, W = 3;
    double reserve_gib = 1.5;
    Config cfg;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "%s needs a value\n", a.c_str()); std::exit(2); }
            return argv[++i];
        };
        if (a == "--host") host = next();
        else if (a == "--port") port = std::atoi(next().c_str());
        else if (a == "-c" || a == "--ctx-size") cfg.ctx = std::atoi(next().c_str());
        else if (a == "--reserve-gib") reserve_gib = std::atof(next().c_str());
        else if (a == "--profile") profile = next();
        else if (a == "--alias") cfg.alias = next();
        else if (a == "--api-key") cfg.api_key = next();
        else if (a == "--cache-gib") cfg.cache_gib = std::atof(next().c_str());
        else if (a == "--max-tokens" || a == "-n") cfg.max_tokens = std::atoi(next().c_str());
        else if (a == "--temp") cfg.smp.temp = (float) std::atof(next().c_str());
        else if (a == "--top-k") cfg.smp.top_k = std::atoi(next().c_str());
        else if (a == "--top-p") cfg.smp.top_p = (float) std::atof(next().c_str());
        else if (a == "--min-p") cfg.smp.min_p = (float) std::atof(next().c_str());
        else if (a == "--reasoning-effort") cfg.effort = effort_from(next(), "high");
        else if (a == "--window") W = std::atoi(next().c_str());
        else if (a == "--verbose" || a == "-v") g_verbose = true;
        else if (a == "--snapshots") cfg.snap_max = std::atoi(next().c_str());
        else if (a == "--snapshot-gib") cfg.snap_gib = std::atof(next().c_str());
        else if (a == "--deterministic") cfg.deterministic = true;
        else if (a == "--signals") cfg.signals = true;
        else if (a == "--probe-layers") {
            std::string v = next();
            for (char& ch : v) if (ch == ',') ch = ' ';
            std::istringstream is(v);
            for (int l; is >> l;) cfg.probe_layers.push_back(l);
        } else if (a == "--probe-tokens") cfg.probe_tokens = std::atoi(next().c_str());
        else if (a == "-h" || a == "--help") {
            std::fprintf(stderr,
                         "usage: ruby-server model.gguf [--host 127.0.0.1] [--port 8080] [--ctx-size 32768] "
                         "[--reserve-gib 1.5] [--profile file] [--alias name] [--api-key key] [--cache-gib 4] "
                         "[--max-tokens 8192] [--temp 1.0] [--top-k 20] [--top-p 0.95] [--min-p 0] "
                         "[--reasoning-effort high|low|xhigh|off] [--window 3] [--verbose]\n"
                         "  white-box (off by default): [--snapshots N] [--snapshot-gib 4] [--deterministic] [--signals]\n"
                         "                               [--probe-layers 12,20,28] [--probe-tokens 4096]\n");
            return 0;
        } else if (model.empty()) model = a;
        else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }
    if (model.empty()) { std::fprintf(stderr, "usage: ruby-server model.gguf [options] (--help)\n"); return 2; }
    if (cfg.ctx < 512) { std::fprintf(stderr, "--ctx-size: at least 512\n"); return 2; }
    if (const char* rt = std::getenv("RUBY_RENDER_TEST")) {   // tests: request bodies (JSON array) -> template texts
        try {
            ruby::Tokenizer tk(model);
            ruby::ChatFormat fmt(tk);
            std::FILE* f = std::fopen(rt, "rb");
            if (!f) throw std::runtime_error(std::string("cannot read ") + rt);
            std::string s;
            char buf[65536];
            for (size_t n; (n = std::fread(buf, 1, sizeof buf, f)) > 0;) s.append(buf, n);
            std::fclose(f);
            json out = json::array();
            for (const auto& c : json::parse(s)) {
                auto j = c.value("api", "openai") == "anthropic" ? parse_anthropic(c["body"], cfg) : parse_openai(c["body"], cfg);
                const auto t = fmt.tokens(j->prompt);
                const std::string text = fmt.text(j->prompt);
                out.push_back({{"text", text}, {"n_tokens", t.ids.size()}, {"sys_end", t.sys_end},
                               {"flat_tokens", tk.encode(text, true).size()}, {"effort", j->prompt.effort}});
            }
            std::printf("%s\n", out.dump().c_str());
        } catch (const std::exception& e) {
            std::fprintf(stderr, "render test: %s\n", e.what());
            return 1;
        }
        return 0;
    }
    try {
        if (FILE* f = std::fopen(profile.c_str(), "rb")) std::fclose(f);
        else {
            std::fprintf(stderr, "note: expert profile %s not found; experts placed in layer order (slower)\n", profile.c_str());
            profile.clear();
        }
        const auto t_load = clk::now();
        ruby::ModelOptions mo;
        mo.path = model;
        mo.expert_profile = profile;
        mo.reserve_gib = reserve_gib;
        mo.ctx = cfg.ctx;
        static const bool llog = std::getenv("RUBY_LOAD_LOG") != nullptr;
        auto lmark = [&](const char* w) { if (llog) std::fprintf(stderr, "[load] %s at %.2f s\n", w, std::chrono::duration<double>(clk::now() - t_load).count()); };
        ruby::Model m(mo);
        lmark("model");
        ruby::Tokenizer tk(model);
        lmark("tokenizer");
        ruby::EngineOptions eo;
        eo.W = W;
        eo.max_ctx = cfg.ctx;
        for (int32_t t = 0; t < tk.n_vocab() && eo.stop_tokens.size() < 8; ++t)
            if (tk.is_eog(t)) eo.stop_tokens.push_back(t);
        eo.temp = cfg.smp.temp;
        eo.top_k = cfg.smp.top_k;
        eo.top_p = cfg.smp.top_p;
        eo.min_p = cfg.smp.min_p;
        eo.deterministic = cfg.deterministic;
        eo.signals = cfg.signals;
        eo.probe_layers = cfg.probe_layers;
        eo.probe_tokens = cfg.probe_layers.empty() ? 0 : cfg.probe_tokens;
        ruby::Engine E(m, eo);
        lmark("engine");
        Worker worker(E, tk, cfg);
        lmark("worker");
        size_t fr = 0, tot = 0;
        cudaMemGetInfo(&fr, &tot);
        std::fprintf(stderr,
                     "ruby-server: loaded in %.1f s; %d expert slots; context %d; VRAM free %.0f MiB; prefix cache %.1f GiB "
                     "host RAM (KV %.1f KiB a token)\n",
                     since(t_load), E.expert_slots(), cfg.ctx, fr / 1048576.0, cfg.cache_gib, E.kv_row_bytes() / 1024.0);
        httplib::Server svr;
        Server srv(worker, cfg, tk);
        srv.routes(svr);
        svr.set_read_timeout(600);
        svr.set_write_timeout(600);
        svr.set_payload_max_length(64ull << 20);
        if (!svr.bind_to_port(host, port)) {
            std::fprintf(stderr, "ruby-server: cannot listen on %s:%d\n", host.c_str(), port);
            return 1;
        }
        std::fprintf(stderr, "ruby-server: listening on http://%s:%d (model \"%s\")\n", host.c_str(), port, cfg.alias.c_str());
        if (cfg.snap_max > 0)
            std::fprintf(stderr, "ruby-server: white-box snapshots on: up to %d, %.1f GiB host RAM\n", cfg.snap_max, cfg.snap_gib);
        if (cfg.signals) std::fprintf(stderr, "ruby-server: white-box signals on (logprobs, ruby_signals)\n");
        if (!cfg.probe_layers.empty())
            std::fprintf(stderr, "ruby-server: white-box probe readout on: %zu layers, %d tokens a reply\n", cfg.probe_layers.size(),
                         cfg.probe_tokens);
        if (cfg.deterministic)
            std::fprintf(stderr, "ruby-server: white-box deterministic experts on (every expert on the GPU's kernels)\n");
        svr.listen_after_bind();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ruby-server: %s\n", e.what());
        return 1;
    }
    return 0;
}
