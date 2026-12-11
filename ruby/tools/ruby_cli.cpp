// ruby-cli: interactive chat on the ruby engine (M4a). One session: the KV cache, GDN state and MTP state stay on
// the device between turns, so each turn only runs its new tokens.
//
// Usage: ruby-cli model.gguf [--ctx-size 8192] [--reserve-gib 1.5] [--profile file] [--system text]
//                 [--temp T] [--top-k K] [--top-p P] [--min-p M] [--seed S] [-n max_tokens_per_turn]
//                 [--think | --no-think] [--stop str]... [-p message | --prompt-file f] [--plain]
// -p / --prompt-file: one turn, then exit (stats on stderr). Otherwise a chat; /help lists the commands.
// Ctrl-C: stops the reply (or the prompt being read in) and keeps the session; at the input prompt it quits.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include <cuda_runtime.h>

#include "../src/chat.hpp"
#include "../src/engine.hpp"
#include "../src/model.hpp"
#include "../src/platform.hpp"
#include "../src/tokenizer.hpp"

namespace {

using clk = std::chrono::steady_clock;
double since(clk::time_point t) { return std::chrono::duration<double>(clk::now() - t).count(); }

std::atomic<int> g_ctrl_c{0};
std::atomic<bool> g_busy{false};
ruby::Engine* g_engine = nullptr;
BOOL WINAPI on_ctrl(DWORD type) {
    if (type != CTRL_C_EVENT && type != CTRL_BREAK_EVENT) return FALSE;
    if (g_busy.load() && g_engine) {   // stop the turn, keep the session
        g_engine->request_stop();
        g_ctrl_c = 1;
        return TRUE;
    }
    g_ctrl_c = 2;   // at the input prompt: quit
    return TRUE;
}

// the longest prefix of s that does not end inside a UTF-8 sequence
size_t utf8_complete(const std::string& s) {
    const size_t n = s.size();
    for (size_t back = 1; back <= 4 && back <= n; ++back) {
        const unsigned char c = (unsigned char) s[n - back];
        if ((c & 0xC0) == 0x80) continue;   // a continuation byte: look further back for the lead
        const size_t len = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 1;
        return back >= len ? n : n - back;
    }
    return n;
}

bool g_console_in = false;
// one line of input as UTF-8 (console: ReadConsoleW, so any script round-trips); false at end of input / Ctrl-C
bool read_line(std::string& out) {
    out.clear();
    if (!g_console_in) return (bool) std::getline(std::cin, out);
    HANDLE h = GetStdHandle(STD_INPUT_HANDLE);
    std::wstring w;
    wchar_t buf[512];
    for (;;) {
        DWORD n = 0;
        if (!ReadConsoleW(h, buf, 512, &n, nullptr)) return false;
        if (g_ctrl_c == 2) return false;
        if (n == 0) return false;
        w.append(buf, n);
        if (!w.empty() && w.back() == L'\n') break;
    }
    while (!w.empty() && (w.back() == L'\n' || w.back() == L'\r')) w.pop_back();
    const int len = WideCharToMultiByte(CP_UTF8, 0, w.data(), (int) w.size(), nullptr, 0, nullptr, nullptr);
    out.resize(len);
    WideCharToMultiByte(CP_UTF8, 0, w.data(), (int) w.size(), out.data(), len, nullptr, nullptr);
    return true;
}

struct Settings {
    ruby::Sampling smp;
    int max_tokens = 4096;
    bool think = true;
    std::string system;
    std::vector<std::string> stops;
};

const char* kDim = "\x1b[2m";
const char* kReset = "\x1b[0m";
bool g_ansi = true;

struct TurnStats { int prompt = 0, gen = 0; double t_pre = 0, t_gen = 0; bool stopped_user = false, ctx_end = false; };

class Chat {
public:
    Chat(ruby::Engine& E, ruby::Tokenizer& tk, Settings& st) : E(E), tk(tk), st(st), fmt(tk) {
        im_end = single_token("<|im_end|>");
    }
    // the model's template (src/chat.hpp): the first turn whole (the effort block, the system message, the user
    // message, the generation prompt); later turns after the pending token: the last reply closed (</think> if it
    // stopped in its reasoning, <|im_end|>), the user message, the generation prompt. The effort line is the first
    // turn's (/think off later only closes the think block at once)
    std::vector<int32_t> turn_tokens(const std::string& user, bool first, int32_t pend) const {
        const std::string effort = st.think ? "high" : "off";
        if (first) {
            ruby::ChatPrompt p;
            p.effort = effort;
            if (!st.system.empty()) p.msgs.push_back({"system", st.system});
            p.msgs.push_back({"user", user});
            return fmt.tokens(p).ids;
        }
        std::vector<int32_t> in{pend};
        auto add = [&](const std::vector<int32_t>& v) { in.insert(in.end(), v.begin(), v.end()); };
        if (pend != im_end) {
            if (last_in_think) add(fmt.enc("</think>"));
            add(fmt.enc("<|im_end|>"));
        }
        add(fmt.data("\n"));
        add(fmt.enc("<|im_start|>"));
        add(fmt.data("user\n" + user));
        add(fmt.enc("<|im_end|>"));
        add(fmt.data("\n"));
        add(fmt.enc("<|im_start|>"));
        add(fmt.data("assistant\n"));
        add(fmt.enc("<think>"));
        if (effort == "off") add(fmt.enc("</think>"));
        return in;
    }
    // one turn: run the user's message, stream the reply. Returns false when the context cannot take it.
    bool turn(const std::string& user, TurnStats& ts) {
        const bool first = E.pos() == 0;
        std::vector<int32_t> in;
        in = turn_tokens(user, first, first ? -1 : E.history().back());
        const int room = E.max_ctx() - E.pos() - 2 * 4 - 32;
        if ((int) in.size() + 1 > room) {
            std::fprintf(stderr, "[context full: %d of %d positions used, this turn needs %zu; /reset or a larger --ctx-size]\n",
                         E.pos(), E.max_ctx(), in.size());
            return false;
        }
        ruby::Snapshot undo;   // Ctrl-C while the prompt is read in: back to the turn's start
        undo.kv = false;
        E.save(undo);
        ts.prompt = (int) in.size();
        g_busy = true;
        auto t0 = clk::now();
        const bool done = E.extend(in);
        ts.t_pre = since(t0);
        if (!done) {
            E.load(undo);
            g_busy = false;
            ts.stopped_user = true;
            std::fprintf(stderr, "[stopped while reading the prompt; the turn is undone]\n");
            return true;
        }
        t0 = clk::now();
        E.generate_async(st.max_tokens);
        size_t shown = 0;   // tokens printed
        std::string text, pending_bytes;
        bool in_think = st.think, stop_hit = false;
        if (in_think) print_reply("", in_think, true);
        size_t printed_chars = 0;
        auto pump = [&](bool final) {
            const auto g = E.generated();
            for (; shown < g.size() && !stop_hit; ++shown) {   // nothing after a stop string
                const int32_t t = g[shown];
                if (tk.is_eog(t)) continue;
                text += tk.piece(t);
            }
            // stop strings: cut the text at the first one, stop the device
            if (!stop_hit)
                for (const auto& s : st.stops) {
                    const size_t at = text.find(s);
                    if (at != std::string::npos) {
                        text.resize(at);
                        stop_hit = true;
                        E.request_stop();
                        if (std::getenv("RUBY_CLI_DEBUG"))
                            std::fprintf(stderr, "[stop string at token %zu of %zu generated]\n", shown, g.size());
                    }
                }
            // hold back what could still become a stop string
            size_t hold = 0;
            if (!final && !stop_hit)
                for (const auto& s : st.stops)
                    if (!s.empty())
                    for (size_t k = std::min(s.size() - 1, text.size()); k > hold; --k)
                        if (text.compare(text.size() - k, k, s, 0, k) == 0) { hold = k; break; }
            size_t upto = text.size() - hold;
            if (!final) upto = std::min(upto, utf8_complete(text.substr(0, upto)));
            if (upto > printed_chars) {
                std::string out = text.substr(printed_chars, upto - printed_chars);
                print_reply(out, in_think);
                printed_chars = upto;
            }
        };
        static const bool dbg = std::getenv("RUBY_CLI_DEBUG") != nullptr;
        std::string trace;
        while (E.running()) {
            pump(false);
            if (dbg) trace += std::to_string((int) (since(t0) * 1000)) + "ms:" + std::to_string(E.generated().size()) + " ";
            std::this_thread::sleep_for(std::chrono::milliseconds(3));
        }
        if (dbg) std::fprintf(stderr, "[ring trace %s]\n", trace.c_str());
        E.wait();
        pump(true);
        ts.t_gen = since(t0);
        if (g_ansi && in_think) std::fputs(kReset, stdout);
        last_in_think = in_think;
        std::fputs("\n", stdout);
        std::fflush(stdout);
        g_busy = false;
        ts.gen = (int) E.generated().size();
        ts.stopped_user = g_ctrl_c == 1 && !stop_hit;
        ts.ctx_end = E.pos() >= E.max_ctx() - 2 * 4 - 2 - 4;
        g_ctrl_c = 0;
        return true;
    }

private:
    // the reply, with the think block dimmed (the tags themselves printed as they are)
    void print_reply(const std::string& s, bool& in_think, bool open = false) {
        if (open) { emit("<think>", true); return; }   // (the generation prompt opened the think block)
        size_t i = 0;
        while (i < s.size()) {
            const char* tag = in_think ? "</think>" : "<think>";
            size_t j = s.find(tag, i);
            if (j == std::string::npos) { emit(s.substr(i), in_think); break; }
            const size_t e = j + std::strlen(tag);
            if (in_think) { emit(s.substr(i, e - i), true); in_think = false; }
            else { emit(s.substr(i, j - i), false); in_think = true; emit(s.substr(j, e - j), true); }
            i = e;
        }
        std::fflush(stdout);
    }
    void emit(const std::string& s, bool dim) {
        if (s.empty()) return;
        if (g_ansi && dim) std::fputs(kDim, stdout);
        std::fwrite(s.data(), 1, s.size(), stdout);
        if (g_ansi && dim) std::fputs(kReset, stdout);
    }
    int32_t single_token(const std::string& s) const {
        const auto t = tk.encode(s, true);
        return t.size() == 1 ? t[0] : -1;
    }
    ruby::Engine& E;
    ruby::Tokenizer& tk;
    Settings& st;
    int32_t im_end = -1;
    ruby::ChatFormat fmt;
    bool last_in_think = false;
};

void print_stats(const TurnStats& ts, const ruby::Engine& E) {
    std::fprintf(stderr, "[prompt %d tok %.2f s (%.1f tok/s) | reply %d tok %.2f s (%.1f tok/s) | context %d/%d%s%s]\n",
                 ts.prompt, ts.t_pre, ts.prompt / std::max(ts.t_pre, 1e-9), ts.gen, ts.t_gen,
                 ts.gen / std::max(ts.t_gen, 1e-9), E.pos(), E.max_ctx(), ts.stopped_user ? ", stopped" : "",
                 ts.ctx_end ? ", CONTEXT END" : "");
}

bool save_file(const std::string& path, const ruby::Snapshot& s, const Settings& st) {
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    const char magic[8] = {'R', 'U', 'B', 'Y', 'S', 'E', 'S', '1'};
    f.write(magic, 8);
    const int32_t pos = s.pos, think = st.think, nh = (int32_t) s.history.size();
    const uint64_t nd = s.data.size();
    f.write((const char*) &pos, 4);
    f.write((const char*) &think, 4);
    f.write((const char*) &nh, 4);
    f.write((const char*) s.history.data(), (std::streamsize) nh * 4);
    f.write((const char*) &nd, 8);
    f.write((const char*) s.data.data(), (std::streamsize) nd);
    return (bool) f;
}
bool load_file(const std::string& path, ruby::Snapshot& s, Settings& st) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    char magic[8];
    f.read(magic, 8);
    if (!f || std::memcmp(magic, "RUBYSES1", 8) != 0) return false;
    int32_t pos, think, nh;
    uint64_t nd;
    f.read((char*) &pos, 4);
    f.read((char*) &think, 4);
    f.read((char*) &nh, 4);
    if (!f || nh < 1 || nh > (1 << 24)) return false;
    s.history.resize(nh);
    f.read((char*) s.history.data(), (std::streamsize) nh * 4);
    f.read((char*) &nd, 8);
    if (!f || nd > (64ull << 30)) return false;
    s.data.resize(nd);
    f.read((char*) s.data.data(), (std::streamsize) nd);
    if (!f) return false;
    s.pos = pos;
    s.kv = true;
    st.think = think != 0;
    return true;
}

void help() {
    std::fprintf(stderr,
                 "commands:\n"
                 "  /reset              forget the conversation\n"
                 "  /save FILE          save the session (state + KV cache) to a file\n"
                 "  /load FILE          load a saved session\n"
                 "  /think on|off       thinking for the next turns\n"
                 "  /system TEXT        system prompt (applies after /reset)\n"
                 "  /set temp|top-k|top-p|min-p|seed|n VALUE\n"
                 "  /stop STRING        add a stop string (/stop with nothing clears them)\n"
                 "  /show               the current settings\n"
                 "  /quit               exit\n"
                 "  a line ending in \\ continues on the next line\n");
}
void show(const Settings& st, const ruby::Engine& E) {
    std::fprintf(stderr, "temp %.2f top-k %d top-p %.2f min-p %.2f seed %llu | max %d tokens/turn | think %s | "
                         "context %d/%d | %zu stop strings\n",
                 st.smp.temp, st.smp.top_k, st.smp.top_p, st.smp.min_p, (unsigned long long) st.smp.seed, st.max_tokens,
                 st.think ? "on" : "off", E.pos(), E.max_ctx(), st.stops.size());
}

}  // namespace

int main(int argc, char** argv) {
    ruby::utf8_console();
    const auto args = ruby::utf8_args(argc, argv);
    std::string model, profile = "D:/models/qw4-strata/expert-profile-40x256.bin", once, once_file;
    int ctx = 8192, W = 3;
    double reserve_gib = 1.5;
    Settings st;
    st.smp.temp = 1.0f;   // the model's recommended sampling (GGUF general.sampling.*)
    st.smp.top_k = 20;
    st.smp.top_p = 0.95f;
    bool plain = false;
    for (size_t i = 1; i < args.size(); ++i) {
        const std::string& a = args[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= args.size()) { std::fprintf(stderr, "%s needs a value\n", a.c_str()); std::exit(2); }
            return args[++i];
        };
        if (a == "--ctx-size" || a == "-c") ctx = std::atoi(next().c_str());
        else if (a == "--reserve-gib") reserve_gib = std::atof(next().c_str());
        else if (a == "--profile") profile = next();
        else if (a == "--system") st.system = next();
        else if (a == "--temp") st.smp.temp = (float) std::atof(next().c_str());
        else if (a == "--top-k") st.smp.top_k = std::atoi(next().c_str());
        else if (a == "--top-p") st.smp.top_p = (float) std::atof(next().c_str());
        else if (a == "--min-p") st.smp.min_p = (float) std::atof(next().c_str());
        else if (a == "--seed") st.smp.seed = std::strtoull(next().c_str(), nullptr, 10);
        else if (a == "-n" || a == "--max-tokens") st.max_tokens = std::atoi(next().c_str());
        else if (a == "--think") st.think = true;
        else if (a == "--no-think") st.think = false;
        else if (a == "--stop") st.stops.push_back(next());
        else if (a == "-p") once = next();
        else if (a == "--prompt-file") once_file = next();
        else if (a == "--window") W = std::atoi(next().c_str());
        else if (a == "--plain") plain = true;   // no colour
        else if (a == "-h" || a == "--help") {
            std::fprintf(stderr, "usage: ruby-cli model.gguf [--ctx-size 8192] [--reserve-gib 1.5] [--temp 1.0] "
                                 "[--top-k 20] [--top-p 0.95] [--min-p 0] [--seed 1] [-n 4096] [--think|--no-think] "
                                 "[--system text] [--stop str] [-p message | --prompt-file f] [--profile file]\n");
            help();
            return 0;
        } else if (model.empty()) model = a;
        else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }
    if (model.empty()) { std::fprintf(stderr, "usage: ruby-cli model.gguf [options] (--help)\n"); return 2; }
    if (ctx < 256) { std::fprintf(stderr, "--ctx-size: at least 256\n"); return 2; }
    if (!once_file.empty()) {
        std::ifstream f(once_file, std::ios::binary);
        if (!f) { std::fprintf(stderr, "cannot read %s\n", once_file.c_str()); return 2; }
        once.assign((std::istreambuf_iterator<char>(f)), {});
    }
    DWORD mode = 0;
    g_console_in = GetConsoleMode(GetStdHandle(STD_INPUT_HANDLE), &mode) != 0;
    {
        HANDLE ho = GetStdHandle(STD_OUTPUT_HANDLE);
        DWORD om = 0;
        g_ansi = !plain && GetConsoleMode(ho, &om) && SetConsoleMode(ho, om | ENABLE_VIRTUAL_TERMINAL_PROCESSING);
    }
    SetConsoleCtrlHandler(on_ctrl, TRUE);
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
        mo.ctx = ctx;
        ruby::Model m(mo);
        ruby::Tokenizer tk(model);
        ruby::EngineOptions eo;
        eo.W = W;
        eo.max_ctx = ctx;
        for (int32_t t = 0; t < tk.n_vocab() && eo.stop_tokens.size() < 8; ++t)
            if (tk.is_eog(t)) eo.stop_tokens.push_back(t);
        eo.temp = st.smp.temp;
        eo.top_k = st.smp.top_k;
        eo.top_p = st.smp.top_p;
        eo.min_p = st.smp.min_p;
        eo.seed = st.smp.seed;
        ruby::Engine E(m, eo);
        g_engine = &E;
        size_t fr = 0, tot = 0;
        cudaMemGetInfo(&fr, &tot);
        std::fprintf(stderr, "ruby-cli: loaded in %.1f s; %d expert slots; context %d; VRAM free %.0f MiB (reserve %.2f GiB)\n",
                     since(t_load), E.expert_slots(), ctx, fr / 1048576.0, reserve_gib);
        E.set_sampling(st.smp);
        Chat chat(E, tk, st);
        if (!once.empty()) {
            E.set_spin(true);
            TurnStats ts;
            if (!chat.turn(once, ts)) return 1;
            print_stats(ts, E);
            return 0;
        }
        std::fprintf(stderr, "type a message (/help for commands, Ctrl-C stops a reply, /quit or Ctrl-C here exits)\n");
        for (;;) {
            if (g_ansi) std::fputs("\x1b[1m> \x1b[0m", stdout);
            else std::fputs("> ", stdout);
            std::fflush(stdout);
            std::string line, all;
            bool eof = false;
            for (;;) {
                if (!read_line(line)) { eof = true; break; }
                if (!line.empty() && line.back() == '\\') { line.pop_back(); all += line + "\n"; continue; }
                all += line;
                break;
            }
            if (eof || g_ctrl_c == 2) break;
            if (all.empty()) continue;
            if (all[0] == '/') {
                std::istringstream is(all);
                std::string cmd, a1;
                is >> cmd;
                std::getline(is >> std::ws, a1);
                if (cmd == "/quit" || cmd == "/exit") break;
                else if (cmd == "/help") help();
                else if (cmd == "/reset") { E.reset_session(); std::fprintf(stderr, "[conversation cleared]\n"); }
                else if (cmd == "/think") { st.think = a1 != "off"; std::fprintf(stderr, "[think %s]\n", st.think ? "on" : "off"); }
                else if (cmd == "/system") { st.system = a1; std::fprintf(stderr, "[system prompt set; /reset to start with it]\n"); }
                else if (cmd == "/stop") {
                    if (a1.empty()) st.stops.clear();
                    else st.stops.push_back(a1);
                    std::fprintf(stderr, "[%zu stop strings]\n", st.stops.size());
                } else if (cmd == "/show") show(st, E);
                else if (cmd == "/set") {
                    std::istringstream as(a1);
                    std::string k, v;
                    as >> k >> v;
                    if (k == "temp") st.smp.temp = (float) std::atof(v.c_str());
                    else if (k == "top-k") st.smp.top_k = std::atoi(v.c_str());
                    else if (k == "top-p") st.smp.top_p = (float) std::atof(v.c_str());
                    else if (k == "min-p") st.smp.min_p = (float) std::atof(v.c_str());
                    else if (k == "seed") st.smp.seed = std::strtoull(v.c_str(), nullptr, 10);
                    else if (k == "n") st.max_tokens = std::atoi(v.c_str());
                    else { std::fprintf(stderr, "[unknown setting %s]\n", k.c_str()); continue; }
                    E.set_sampling(st.smp);
                    show(st, E);
                } else if (cmd == "/save") {
                    ruby::Snapshot s;
                    const auto t0 = clk::now();
                    E.save(s);
                    if (a1.empty() || !save_file(a1, s, st)) std::fprintf(stderr, "[could not save to '%s']\n", a1.c_str());
                    else std::fprintf(stderr, "[saved %d positions, %.1f MiB, %.2f s]\n", s.pos, s.bytes() / 1048576.0, since(t0));
                } else if (cmd == "/load") {
                    ruby::Snapshot s;
                    if (a1.empty() || !load_file(a1, s, st)) { std::fprintf(stderr, "[could not load '%s']\n", a1.c_str()); continue; }
                    try {
                        E.load(s);
                        std::fprintf(stderr, "[loaded %d positions]\n", s.pos);
                    } catch (const std::exception& e) {
                        std::fprintf(stderr, "[%s]\n", e.what());
                    }
                } else std::fprintf(stderr, "[unknown command; /help]\n");
                continue;
            }
            E.set_spin(true);   // pool workers busy-wait only while a turn runs
            TurnStats ts;
            const bool ran = chat.turn(all, ts);
            E.set_spin(false);
            if (ran) print_stats(ts, E);
        }
        g_engine = nullptr;
        return 0;
    } catch (const std::exception& e) {
        g_engine = nullptr;
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
