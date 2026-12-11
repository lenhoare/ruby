// ruby-oracle: run the reference llama.cpp (C:\dev\infer\ref clone only) on a prompt, one token per batch
// (n_ubatch 1, so every mat-vec is llama.cpp's 1-token path that ruby's k::act_q8_1 mode reproduces), greedy, and
// dump selected graph tensors at selected positions.
//
// Usage: ruby-oracle -m model.gguf (-p "text" | -f prompt.txt) [--chat] [-n n_predict] [--pos 0-7,15,31,...]
//                    [--names regex | --names all] [--out dir] [--ctx N] [--threads N] [--fa on|off (off)]
// Output (dir, default D:/models/qw4-oracle/<prompt file stem or "prompt">):
//   meta.txt     settings, provenance of the llama.cpp DLLs, the prompt
//   tokens.tsv   pos, token, prompt?, argmax, top-1 / top-2 ids and logits (every position)
//   ops.txt      every graph node seen at position 0: name, op, type, shape, backend buffer (which path ran)
//   dump.bin     records: "RORC" u32 pos, u32 name_len, name, u32 ggml type, u32 n_dims, i64 ne[4], u64 nbytes, data
//                (data contiguous in ne order; full logits are recorded as "logits" at dumped positions)
// Expert weights stay in host memory (they do not fit the card): llama.cpp computes them on the CPU.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <regex>
#include <set>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

#include "ggml-backend.h"
#include "ggml.h"
#include "llama.h"
#include "../src/kl_ref.hpp"
#include "../src/platform.hpp"

#ifndef RUBY_REF_HOST_BIN
#error "RUBY_REF_HOST_BIN must name the reference clone's host build bin dir"
#endif

namespace {

std::string exe_dir() {
    wchar_t w[MAX_PATH];
    GetModuleFileNameW(nullptr, w, MAX_PATH);
    std::wstring s(w);
    s = s.substr(0, s.find_last_of(L"\\/"));
    char b[MAX_PATH * 3];
    WideCharToMultiByte(CP_UTF8, 0, s.c_str(), -1, b, sizeof(b), nullptr, nullptr);
    return b;
}

std::string module_path(const char* name) {
    HMODULE h = GetModuleHandleA(name);
    if (!h) return "";
    char b[MAX_PATH];
    GetModuleFileNameA(h, b, MAX_PATH);
    return b;
}

bool same_file(const std::string& a, const std::string& b) {
    std::ifstream fa(a, std::ios::binary), fb(b, std::ios::binary);
    if (!fa || !fb) return false;
    std::vector<char> va((std::istreambuf_iterator<char>(fa)), {}), vb((std::istreambuf_iterator<char>(fb)), {});
    return va == vb;
}

std::string lower(std::string s) {
    for (char& c : s) c = (char) tolower((unsigned char) c);
    return s;
}

// every llama.cpp DLL this process uses must be byte-identical to the reference clone's build
bool check_provenance(std::string& report) {
    const std::string here = exe_dir();
    struct D { const char* name; const char* ref_dir; };
    const D dlls[] = {{"llama.dll", RUBY_REF_HOST_BIN}, {"ggml.dll", RUBY_REF_HOST_BIN}, {"ggml-base.dll", RUBY_REF_HOST_BIN},
                      {"ggml-cuda.dll", RUBY_REF_CUDA_BIN}};
    bool ok = true;
    for (const D& d : dlls) {
        const std::string mine = here + "\\" + d.name, ref = std::string(d.ref_dir) + "/" + d.name;
        const bool same = same_file(mine, ref);
        ok &= same;
        report += std::string("  ") + d.name + ": " + (same ? "identical to " : "DIFFERS FROM ") + ref + "\n";
    }
    for (const char* m : {"llama.dll", "ggml.dll", "ggml-base.dll", "ggml-cuda.dll"}) {
        const std::string p = module_path(m);
        if (p.empty()) continue;
        report += std::string("  loaded ") + m + " from " + p + "\n";
        const std::string lp = lower(p);
        if (lp.find("llama-cpp") != std::string::npos || lower(p).rfind(lower(here), 0) != 0) {
            report += "  ^ NOT the copy beside ruby-oracle.exe\n";
            ok = false;
        }
    }
    return ok;
}

struct Ctx {
    int pos = 0;
    bool dump_pos = false;
    bool log_ops = false;
    std::regex names;
    bool all_names = false;
    std::unordered_map<std::string, bool> want_cache;
    // a second, lean set (--names2 at --pos2): e.g. a block's inputs at every position, the heavy tensors at a few
    std::regex names2;
    bool dump_pos2 = false;
    std::unordered_map<std::string, bool> want_cache2;
    std::FILE* dump = nullptr;
    std::FILE* ops = nullptr;
    std::set<std::string> ops_seen;
    int64_t records = 0, bytes = 0;
};

std::string shape(const ggml_tensor* t) {
    std::ostringstream o;
    o << "[" << t->ne[0] << "," << t->ne[1] << "," << t->ne[2] << "," << t->ne[3] << "]";
    return o.str();
}

bool wants(Ctx& c, const char* name) {
    auto it = c.want_cache.find(name);
    if (it != c.want_cache.end()) return it->second;
    const bool w = c.all_names || std::regex_match(name, c.names);
    c.want_cache.emplace(name, w);
    return w;
}

void write_record(Ctx& c, const std::string& name, int type, const int64_t ne[4], int n_dims, const void* data, uint64_t n) {
    const uint32_t pos = (uint32_t) c.pos, nl = (uint32_t) name.size(), ty = (uint32_t) type, nd = (uint32_t) n_dims;
    std::fwrite("RORC", 1, 4, c.dump);
    std::fwrite(&pos, 4, 1, c.dump);
    std::fwrite(&nl, 4, 1, c.dump);
    std::fwrite(name.data(), 1, nl, c.dump);
    std::fwrite(&ty, 4, 1, c.dump);
    std::fwrite(&nd, 4, 1, c.dump);
    std::fwrite(ne, 8, 4, c.dump);
    std::fwrite(&n, 8, 1, c.dump);
    std::fwrite(data, 1, n, c.dump);
    ++c.records;
    c.bytes += (int64_t) n;
}

bool wants2(Ctx& c, const char* name) {
    auto it = c.want_cache2.find(name);
    if (it != c.want_cache2.end()) return it->second;
    const bool w = std::regex_match(name, c.names2);
    c.want_cache2.emplace(name, w);
    return w;
}
bool take(Ctx& c, const char* name) {
    return name[0] && ((c.dump_pos && wants(c, name)) || (c.dump_pos2 && wants2(c, name)));
}

bool eval_cb(ggml_tensor* t, bool ask, void* user) {
    Ctx& c = *(Ctx*) user;
    if (ask) {
        if (c.log_ops && c.ops && t->name[0] && c.ops_seen.insert(t->name).second) {
            const char* buft = t->buffer ? ggml_backend_buffer_name(t->buffer) : "(sched)";
            std::fprintf(c.ops, "%-40s %-22s %-5s %-28s %s\n", t->name, ggml_op_desc(t), ggml_type_name(t->type),
                         shape(t).c_str(), buft);
        }
        return take(c, t->name);
    }
    if (!take(c, t->name)) return true;
    if (ggml_is_quantized(t->type)) return true;   // activations only
    // gather by strides (views are not contiguous): read the tensor's whole byte span, then walk ne
    std::vector<uint8_t> span(ggml_nbytes(t));
    ggml_backend_tensor_get(t, span.data(), 0, span.size());
    const size_t es = ggml_type_size(t->type);
    std::vector<uint8_t> out((size_t) ggml_nelements(t) * es);
    if (ggml_is_contiguous(t)) out.assign(span.begin(), span.begin() + out.size());
    else {
        size_t o = 0;
        for (int64_t i3 = 0; i3 < t->ne[3]; ++i3)
            for (int64_t i2 = 0; i2 < t->ne[2]; ++i2)
                for (int64_t i1 = 0; i1 < t->ne[1]; ++i1)
                    for (int64_t i0 = 0; i0 < t->ne[0]; ++i0, o += es)
                        std::memcpy(&out[o], &span[i0 * t->nb[0] + i1 * t->nb[1] + i2 * t->nb[2] + i3 * t->nb[3]], es);
    }
    write_record(c, t->name, (int) t->type, t->ne, ggml_n_dims(t), out.data(), out.size());
    return true;
}

std::set<int> parse_positions(const std::string& s) {
    std::set<int> r;
    if (s == "none") return r;
    std::stringstream ss(s);
    std::string part;
    while (std::getline(ss, part, ',')) {
        const size_t d = part.find('-');
        if (d == std::string::npos) r.insert(std::atoi(part.c_str()));
        else for (int i = std::atoi(part.substr(0, d).c_str()); i <= std::atoi(part.substr(d + 1).c_str()); ++i) r.insert(i);
    }
    return r;
}

}  // namespace

int main(int argc, char** argv) {
    auto args = ruby::utf8_args(argc, argv);
    ruby::utf8_console();
    std::string model, prompt, prompt_file, tokens_file, out_dir, pos_spec = "0-7,15,31,63,127,255,511";
    std::string name_re2, pos_spec2 = "none";
    std::string name_re =
        "(l_last|ffn_out|ffn_moe_out|ffn_moe_topk|ffn_moe_logits|ffn_moe_probs|ffn_moe_weights.*|ffn_shexp_gated|"
        "linear_attn_out|attn_output|final_output|layer_inp|hc_init|ple_.*|result_norm|model\\.input_embed)(-[0-9]+)?";
    bool chat = false, fa = false, mtp = false;
    std::string kl_ref_path;
    int n_predict = 32, n_ctx = 4096, n_threads = 6;
    for (size_t i = 1; i < args.size(); ++i) {
        const std::string& a = args[i];
        auto next = [&]() -> std::string { return i + 1 < args.size() ? args[++i] : ""; };
        if (a == "-m") model = next();
        else if (a == "-p") prompt = next();
        else if (a == "-f") prompt_file = next();
        else if (a == "--tokens-file") tokens_file = next();   // token ids (comma / space separated), used as is
        else if (a == "--chat") chat = true;
        else if (a == "--mtp") mtp = true;   // also run the MTP head as draft-mtp's catch-up does: mtp.tsv, dump_mtp.bin
        else if (a == "--fa") fa = next() == "on";
        else if (a == "--kl-ref") kl_ref_path = next();   // KL(reference || llama.cpp) in-process, summary only
        else if (a == "-n") n_predict = std::atoi(next().c_str());
        else if (a == "--pos") pos_spec = next();
        else if (a == "--names") name_re = next();
        else if (a == "--names2") name_re2 = next();
        else if (a == "--pos2") pos_spec2 = next();
        else if (a == "--out") out_dir = next();
        else if (a == "--ctx") n_ctx = std::atoi(next().c_str());
        else if (a == "--threads") n_threads = std::atoi(next().c_str());
        else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }
    if (model.empty() || (prompt.empty() && prompt_file.empty() && tokens_file.empty())) {
        std::fprintf(stderr, "usage: ruby-oracle -m model.gguf (-p text | -f file) [--chat] [-n N] [--pos spec] "
                             "[--names regex|all] [--out dir]\n");
        return 2;
    }
    std::string tag = "prompt";
    if (!prompt_file.empty()) {
        std::ifstream f(prompt_file, std::ios::binary);
        if (!f) { std::fprintf(stderr, "cannot read %s\n", prompt_file.c_str()); return 1; }
        prompt.assign((std::istreambuf_iterator<char>(f)), {});
        tag = prompt_file.substr(prompt_file.find_last_of("\\/") + 1);
        tag = tag.substr(0, tag.find('.'));
    }
    std::vector<llama_token> given;
    if (!tokens_file.empty()) {
        std::ifstream f(tokens_file);
        if (!f) { std::fprintf(stderr, "cannot read %s\n", tokens_file.c_str()); return 1; }
        std::string all((std::istreambuf_iterator<char>(f)), {});
        for (char& ch : all) if (ch == ',') ch = ' ';
        std::istringstream is(all);
        long long v;
        while (is >> v) given.push_back((llama_token) v);
        tag = tokens_file.substr(tokens_file.find_last_of("\\/") + 1);
        tag = tag.substr(0, tag.find('.'));
        prompt = "(token ids from " + tokens_file + ")";
    }
    if (out_dir.empty()) out_dir = "D:/models/qw4-oracle/" + tag;
    CreateDirectoryA("D:/models/qw4-oracle", nullptr);
    CreateDirectoryA(out_dir.c_str(), nullptr);

    llama_backend_init();
    ggml_backend_load_all_from_path(exe_dir().c_str());
    std::string prov;
    const bool prov_ok = check_provenance(prov);
    std::printf("llama.cpp provenance:\n%s", prov.c_str());
    if (!prov_ok) { std::fprintf(stderr, "refusing to run: llama.cpp is not the reference clone's build\n"); return 1; }

    ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!cpu || !ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU)) {
        std::fprintf(stderr, "need the CPU and CUDA backends beside the exe\n");
        return 1;
    }
    const llama_model_tensor_buft_override ovr[] = {
        {"\\.ffn_(up|gate|down|gate_up)_exps\\.weight", ggml_backend_dev_buffer_type(cpu)}, {nullptr, nullptr}};
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 999;
    mp.tensor_buft_overrides = ovr;
    mp.load_mtp = mtp;
    llama_model* m = llama_model_load_from_file(model.c_str(), mp);
    if (!m) { std::fprintf(stderr, "model load failed\n"); return 1; }
    const llama_vocab* vocab = llama_model_get_vocab(m);

    if (chat && given.empty()) {
        const char* tmpl = llama_model_chat_template(m, nullptr);
        llama_chat_message msg{"user", prompt.c_str()};
        std::vector<char> buf(prompt.size() * 2 + 4096);
        int n = llama_chat_apply_template(tmpl, &msg, 1, true, buf.data(), (int32_t) buf.size());
        if (n > (int) buf.size()) { buf.resize(n); n = llama_chat_apply_template(tmpl, &msg, 1, true, buf.data(), n); }
        prompt.assign(buf.data(), n);
    }
    std::vector<llama_token> toks(prompt.size() + 16);
    int nt = 0;
    if (!given.empty()) {
        toks = given;
        nt = (int) toks.size();
    } else {
        nt = llama_tokenize(vocab, prompt.c_str(), (int32_t) prompt.size(), toks.data(), (int32_t) toks.size(), true, true);
        if (nt < 0) { toks.resize(-nt); nt = llama_tokenize(vocab, prompt.c_str(), (int32_t) prompt.size(), toks.data(), -nt, true, true); }
        toks.resize(nt);
    }

    Ctx c;
    c.all_names = name_re == "all";
    if (!c.all_names) c.names = std::regex(name_re);
    if (!name_re2.empty()) c.names2 = std::regex(name_re2);
    c.dump = std::fopen((out_dir + "/dump.bin").c_str(), "wb");
    c.ops = std::fopen((out_dir + "/ops.txt").c_str(), "w");
    if (!c.dump || !c.ops) { std::fprintf(stderr, "cannot write to %s\n", out_dir.c_str()); return 1; }

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = (uint32_t) n_ctx;
    cp.n_batch = 1;
    cp.n_ubatch = 1;
    cp.n_threads = cp.n_threads_batch = n_threads;
    // flash attention off by default: its vec kernel rounds the softmax weights to fp16 and accumulates V p in fp16;
    // the plain path (K.Q and V.p as float mat-vecs, float softmax) leaves only the fp16 KV cache, which ruby models
    cp.flash_attn_type = fa ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.cb_eval = eval_cb;
    cp.cb_eval_user_data = &c;
    llama_context* ctx = llama_init_from_model(m, cp);
    if (!ctx) { std::fprintf(stderr, "context init failed\n"); return 1; }
    // the MTP head: its own context (own KV cache), fed (token q, trunk h_{q-1}) at position q, h = 0 at q = 0,
    // as common/speculative.cpp's draft-mtp process() does; its logits at q predict token q + 1
    Ctx cm;
    llama_context* ctx_mtp = nullptr;
    llama_batch_ext* bm = nullptr;
    std::FILE* mt = nullptr;
    int64_t n_embd_h = 0;
    std::vector<float> h_prev;
    if (mtp) {
        llama_set_embeddings_nextn(ctx, true, /*masked*/ false);
        cm.names = std::regex("(mtp_.*|h_nextn|attn_output|ffn_out|ffn_moe_topk|l_last|result_norm|hc_.*)(-[0-9]+)?");
        cm.dump = std::fopen((out_dir + "/dump_mtp.bin").c_str(), "wb");
        llama_context_params cq = cp;
        cq.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
        cq.n_rs_seq = 0;
        cq.cb_eval_user_data = &cm;
        ctx_mtp = llama_init_from_model(m, cq);
        if (!ctx_mtp || !cm.dump) { std::fprintf(stderr, "MTP context init failed\n"); return 1; }
        llama_set_embeddings_nextn(ctx_mtp, true, /*masked*/ true);
        bm = llama_batch_ext_init(ctx_mtp);
        n_embd_h = llama_model_n_embd_out(m);
        h_prev.assign((size_t) n_embd_h, 0.0f);
        mt = std::fopen((out_dir + "/mtp.tsv").c_str(), "w");
        std::fprintf(mt, "pos\ttoken\ttarget_next\tmtp_top1\tlogit1\ttop2\tlogit2\n");
    }
    // runs the MTP head on (sq[q], h_prev) at q, once the token at q is known
    auto run_mtp = [&](const std::vector<llama_token>& sq, int q, const std::set<int>& at) -> bool {
        cm.pos = q;
        cm.dump_pos = at.count(q) != 0;
        llama_batch_ext_clear(bm);
        const int i = llama_batch_ext_add_token(bm, 0, sq[q]);
        const llama_pos lp = q;
        llama_batch_ext_set_pos(bm, i, &lp);
        llama_batch_ext_set_embd_state(bm, i, {h_prev.data(), 1, (size_t) n_embd_h});
        llama_batch_ext_set_output_logits(bm, i, true);
        if (llama_process(ctx_mtp, LLAMA_PROCESS_TYPE_DECODE, bm)) { std::fprintf(stderr, "MTP decode failed at %d\n", q); return false; }
        const float* lg = llama_get_logits_ith(ctx_mtp, -1);
        const int nv = llama_vocab_n_tokens(vocab);
        int a = 0, b = -1;
        for (int k = 1; k < nv; ++k)
            if (lg[k] > lg[a]) { b = a; a = k; }
            else if (b < 0 || lg[k] > lg[b]) b = k;
        std::fprintf(mt, "%d\t%d\t%d\t%d\t%.6f\t%d\t%.6f\n", q, sq[q], q + 1 < (int) sq.size() ? sq[q + 1] : -1, a, lg[a], b, lg[b]);
        if (cm.dump_pos) {
            const int64_t ne[4] = {nv, 1, 1, 1};
            write_record(cm, "mtp_logits", (int) GGML_TYPE_F32, ne, 1, lg, (uint64_t) nv * 4);
        }
        return true;
    };

    const std::set<int> dump_at = parse_positions(pos_spec);
    const std::set<int> dump_at2 = name_re2.empty() ? std::set<int>{} : parse_positions(pos_spec2);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    std::FILE* tf = std::fopen((out_dir + "/tokens.tsv").c_str(), "w");
    std::fprintf(tf, "pos\ttoken\tprompt\targmax\ttop1\tlogit1\ttop2\tlogit2\tgap\n");
    std::vector<ruby::klref::Pos> kref;
    ruby::klref::Summary ksum;
    if (!kl_ref_path.empty()) {
        int64_t rv = 0;
        kref = ruby::klref::read(kl_ref_path, &rv);
        if (rv != n_vocab) { std::fprintf(stderr, "%s: vocab size differs\n", kl_ref_path.c_str()); return 1; }
    }
    llama_batch_ext* batch = llama_batch_ext_init(ctx);
    std::vector<llama_token> seq = toks;
    std::string text;
    for (int p = 0; p < (int) seq.size() && p < nt + n_predict; ++p) {
        c.pos = p;
        c.dump_pos = dump_at.count(p) != 0;
        c.dump_pos2 = dump_at2.count(p) != 0;
        c.log_ops = p == 0;
        llama_batch_ext_clear(batch);
        const int idx = llama_batch_ext_add_token(batch, 0, seq[p]);
        const llama_pos lp = p;
        llama_batch_ext_set_pos(batch, idx, &lp);
        llama_batch_ext_set_output_logits(batch, idx, true);
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)) { std::fprintf(stderr, "decode failed at %d\n", p); return 1; }
        const float* lg = llama_get_logits_ith(ctx, -1);
        int a = 0, b = -1;
        for (int i = 1; i < n_vocab; ++i)
            if (lg[i] > lg[a]) { b = a; a = i; }
            else if (b < 0 || lg[i] > lg[b]) b = i;
        std::fprintf(tf, "%d\t%d\t%d\t%d\t%d\t%.6f\t%d\t%.6f\t%.6f\n", p, seq[p], p < nt, a, a, lg[a], b, lg[b], lg[a] - lg[b]);
        if (!kref.empty() && p < (int) kref.size()) {
            if (kref[p].token != seq[p]) { std::fprintf(stderr, "KL reference: token %d at position %d, fed %d\n", kref[p].token, p, seq[p]); return 1; }
            if (!kref[p].ids.empty()) ksum.add(ruby::klref::kl(kref[p], lg, n_vocab), a == kref[p].argmax);   // empty: not scored
        }
        if (c.dump_pos) {
            const int64_t ne[4] = {n_vocab, 1, 1, 1};
            write_record(c, "logits", (int) GGML_TYPE_F32, ne, 1, lg, (uint64_t) n_vocab * 4);
        }
        std::vector<float> h_now;
        if (mtp) {
            const float* h = llama_get_embeddings_nextn(ctx);
            if (!h) { std::fprintf(stderr, "no h_nextn at %d\n", p); return 1; }
            h_now.assign(h, h + n_embd_h);
            {   // every position (32 KiB): MTP checks feed llama.cpp's own h
                const int64_t ne[4] = {n_embd_h, 1, 1, 1};
                write_record(c, "h_nextn", (int) GGML_TYPE_F32, ne, 1, h_now.data(), (uint64_t) n_embd_h * 4);
            }
            if (p == 0 && !run_mtp(seq, 0, dump_at)) return 1;   // position 0 pairs with h = 0
        }
        if (p + 1 >= nt) {   // greedy continuation
            if (p + 1 >= nt + n_predict || llama_vocab_is_eog(vocab, a)) break;
            seq.push_back(a);
            char buf[256];
            const int n = llama_token_to_piece(vocab, a, buf, sizeof(buf), 0, true);
            if (n > 0) text.append(buf, n);
        }
        if (mtp && p + 1 < (int) seq.size()) {   // the next token is known: the MTP head reads it with h_p
            h_prev = h_now;
            if (!run_mtp(seq, p + 1, dump_at)) return 1;
        }
        if (p == 0 && c.ops) { std::fclose(c.ops); c.ops = nullptr; }
        std::printf("\rpos %d / %d  (%lld records, %.1f MiB)", p + 1, nt + n_predict, (long long) c.records,
                    c.bytes / 1048576.0);
        std::fflush(stdout);
    }
    std::printf("\n");
    std::fclose(tf);
    if (!kref.empty()) {
        std::FILE* kf = std::fopen((out_dir + "/kl.txt").c_str(), "w");
        for (std::FILE* o : {kf, stdout})
            if (o) std::fprintf(o, "kl_ref\t%s\npositions\t%zu\nmean\t%.6e\np99\t%.6e\ntop1\t%.6f\n", kl_ref_path.c_str(),
                                ksum.v.size(), ksum.mean(), ksum.p99(), ksum.top1());
        if (kf) {
            ksum.write(kf, "values");
            std::fclose(kf);
        }
    }
    std::fclose(c.dump);
    if (mtp) { std::fclose(cm.dump); std::fclose(mt); llama_batch_ext_free(bm); llama_free(ctx_mtp); }

    std::FILE* mf = std::fopen((out_dir + "/meta.txt").c_str(), "w");
    std::fprintf(mf, "model\t%s\nn_ubatch\t1\nn_batch\t1\nn_ctx\t%d\nthreads\t%d\nexperts\thost (CPU)\nflash_attn\t%d\nchat\t%d\n"
                     "positions\t%s\nnames\t%s\nprompt_tokens\t%d\ngenerated\t%d\n",
                 model.c_str(), n_ctx, n_threads, (int) fa, (int) chat, pos_spec.c_str(), name_re.c_str(), nt,
                 (int) seq.size() - nt);
    std::fprintf(mf, "provenance\n%s", prov.c_str());
    std::fprintf(mf, "prompt<<\n%s\n>>\ngenerated<<\n%s\n>>\n", prompt.c_str(), text.c_str());
    std::fclose(mf);
    std::printf("%s: %d prompt + %d generated tokens, %lld records, %.1f MiB\n", out_dir.c_str(), nt,
                (int) seq.size() - nt, (long long) c.records, c.bytes / 1048576.0);
    std::printf("generated: %s\n", text.c_str());
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(m);
    return 0;
}
