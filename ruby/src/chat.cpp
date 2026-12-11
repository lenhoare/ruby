#include "chat.hpp"

#include <algorithm>
#include <stdexcept>

namespace ruby {

namespace {

bool is_ws(char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v'; }

// the special tokens the template writes itself (structure); everything else is text
const char* const kSpecials[] = {"<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>", "</tool_call>"};

const char* kToolsHead =
    "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function "
    "signatures within <tools></tools> XML tags:\n<tools>\n";
const char* kToolsTail =
    "</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n"
    "<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>";

// token ids built piece by piece: structure (special tokens split out) and data (never special); the text between two
// special tokens is encoded as one run, so the ids equal the flat string's when the data holds no control text
class Builder {
public:
    explicit Builder(const Tokenizer& tk) : tk(tk) {}
    void st(const std::string& s) {   // structure
        size_t i = 0;
        while (i < s.size()) {
            size_t best = std::string::npos;
            const char* which = nullptr;
            for (const char* sp : kSpecials) {
                const size_t j = s.find(sp, i);
                if (j < best) { best = j; which = sp; }
            }
            if (best == std::string::npos) { buf += s.substr(i); break; }
            buf += s.substr(i, best - i);
            special(which);
            i = best + std::char_traits<char>::length(which);
        }
    }
    void dt(const std::string& s) { buf += s; }   // data
    void ids(const std::vector<int32_t>& v) { flush(); out.insert(out.end(), v.begin(), v.end()); }
    int size() { flush(); return (int) out.size(); }
    std::vector<int32_t> take() { flush(); return std::move(out); }

private:
    void special(const char* sp) {
        flush();
        const auto t = tk.encode(sp, true);
        if (t.size() != 1) throw std::runtime_error(std::string("chat: ") + sp + " is not one token");
        out.push_back(t[0]);
    }
    void flush() {
        if (buf.empty()) return;
        const auto t = tk.encode(buf, false);
        out.insert(out.end(), t.begin(), t.end());
        buf.clear();
    }
    const Tokenizer& tk;
    std::string buf;
    std::vector<int32_t> out;
};

// the same template walk for the text and for the ids
template <class Out>
void render(const ChatPrompt& p, const std::vector<ChatMsg>& msgs, bool gen, Out& o, int* sys_end,
            const ChatFormat::Reuse* reuse) {
    o.st("<|im_start|>system\nReasoning effort is set to " + p.effort + ".");
    if (!p.tools.empty()) {
        o.st("\n\n");
        o.st(kToolsHead);
        for (const auto& t : p.tools) {
            o.dt(t);
            o.st("\n");
        }
        o.st(kToolsTail);
    }
    o.st("<|im_end|>\n");
    bool leading = true;
    for (const auto& m : msgs) {
        const std::string role = m.role == "developer" ? "system" : m.role;
        if (leading && role != "system") {
            leading = false;
            if (sys_end) *sys_end = o.size();
        }
        if (role == "system" || role == "user") {
            o.st("<|im_start|>" + role + "\n");
            o.dt(m.content);
            o.st("<|im_end|>\n");
        } else if (role == "assistant") {
            const std::string reasoning = m.has_reasoning ? trim_ws(m.reasoning) : "";
            o.st("<|im_start|>assistant\n<think>");
            if (p.effort == "off" && reasoning.empty()) o.st("</think>");
            std::vector<int32_t> body;
            if (reuse && *reuse && (*reuse)(m, p.effort, body)) {
                o.ids(body);   // the reply as generated, through <|im_end|>
            } else {
                if (!(p.effort == "off" && reasoning.empty())) {
                    o.dt(reasoning);
                    o.st("</think>");
                }
                o.dt(trim_ws(m.content));
                for (const auto& c : m.tool_calls) {
                    o.st("<tool_call>\n<function=");
                    o.dt(c.name);
                    o.st(">\n");
                    for (const auto& [k, v] : c.args) {
                        o.st("<parameter=");
                        o.dt(k);
                        o.st(">\n");
                        o.dt(v);
                        o.st("\n</parameter>\n");
                    }
                    o.st("</function>\n</tool_call>");
                }
                o.st("<|im_end|>");
            }
            o.st("\n");
        } else if (role == "tool") {
            o.st("<|im_start|>tool\n");
            o.dt(m.content);
            o.st("\n<|im_end|>\n");
        } else {
            throw std::runtime_error("chat: unexpected message role " + m.role +
                                     " (supported: system, developer, user, assistant, tool)");
        }
    }
    if (leading && sys_end) *sys_end = o.size();
    if (gen) {
        o.st("<|im_start|>assistant\n<think>");
        if (p.effort == "off") o.st("</think>");
    }
}

struct TextOut {
    std::string s;
    void st(const std::string& x) { s += x; }
    void dt(const std::string& x) { s += x; }
    void ids(const std::vector<int32_t>&) { throw std::logic_error("chat: text render with reuse"); }
    int size() { return (int) s.size(); }
};

// the longest proper prefix of pat that text ends with (from position `from`)
size_t partial_suffix(const std::string& text, size_t from, const std::string& pat) {
    if (pat.empty()) return 0;
    const size_t avail = text.size() - from;
    for (size_t k = std::min(pat.size() - 1, avail); k > 0; --k)
        if (text.compare(text.size() - k, k, pat, 0, k) == 0) return k;
    return 0;
}

// the longest prefix of s[0, n) that does not end inside a UTF-8 sequence
size_t utf8_cut(const std::string& s, size_t n) {
    for (size_t back = 1; back <= 4 && back <= n; ++back) {
        const unsigned char c = (unsigned char) s[n - back];
        if ((c & 0xC0) == 0x80) continue;
        const size_t len = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 1;
        return back >= len ? n : n - back;
    }
    return n;
}

}  // namespace

std::string trim_ws(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && is_ws(s[a])) ++a;
    while (b > a && is_ws(s[b - 1])) --b;
    return s.substr(a, b - a);
}

ChatFormat::ChatFormat(const Tokenizer& tk) : tk(tk) {
    for (const char* sp : kSpecials)
        if (tk.encode(sp, true).size() != 1) throw std::runtime_error(std::string("chat: ") + sp + " is not one token");
}

// the template's tool-result order: a run of tool messages after an assistant turn follows the turn's tool calls when
// every result names one of them (tool_call_id); otherwise the input order
std::vector<ChatMsg> ChatFormat::ordered(const std::vector<ChatMsg>& msgs) const {
    std::vector<ChatMsg> out;
    std::vector<std::string> call_ids;
    std::vector<std::pair<int, const ChatMsg*>> pending;
    bool unresolved = false;
    auto flush = [&] {
        if (!unresolved)
            std::stable_sort(pending.begin(), pending.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        for (auto& pm : pending) out.push_back(*pm.second);
        pending.clear();
        unresolved = false;
    };
    for (const auto& m : msgs) {
        if (m.role != "tool") {
            flush();
            if (m.role == "assistant") {
                call_ids.clear();
                for (const auto& c : m.tool_calls)
                    if (!c.id.empty()) call_ids.push_back(c.id);
            }
            out.push_back(m);
        } else {
            int at = -1;
            for (size_t i = 0; i < call_ids.size() && at < 0; ++i)
                if (!m.tool_call_id.empty() && call_ids[i] == m.tool_call_id) at = (int) i;
            if (at < 0) unresolved = true;
            pending.push_back({at, &m});
        }
    }
    flush();
    return out;
}

std::string ChatFormat::text(const ChatPrompt& p, bool gen_prompt) const {
    TextOut o;
    const auto msgs = ordered(p.msgs);
    render(p, msgs, gen_prompt, o, nullptr, nullptr);
    return o.s;
}

ChatFormat::Tokens ChatFormat::tokens(const ChatPrompt& p, const Reuse& reuse) const {
    Builder b(tk);
    Tokens t;
    const auto msgs = ordered(p.msgs);
    render(p, msgs, true, b, &t.sys_end, &reuse);
    t.ids = b.take();
    return t;
}

// ---- the reply parser

ReplyParser::ReplyParser(const Tokenizer& tk, bool reasoning_first, std::vector<std::string> stops, bool tools)
    : tk(tk), in_reasoning_(reasoning_first), tools_(tools) {
    for (auto& s : stops)
        if (!s.empty()) stops_.push_back(s);
    if (!in_reasoning_) content_start_ = 0;
}

std::vector<ReplyParser::Delta> ReplyParser::feed(const std::vector<int32_t>& gen, bool final) {
    std::vector<Delta> out;
    while (n_tok_ < gen.size() && !eog_ && !stop_hit()) {
        const int32_t t = gen[n_tok_++];
        if (tk.is_eog(t)) { eog_ = true; break; }
        text_ += tk.piece(t);
        tok_end_.push_back(text_.size());
        scan(false, out);   // token by token: a stop string ends the intake at its token
    }
    if (final) scan(true, out);
    return out;
}

void ReplyParser::scan(bool final, std::vector<Delta>& out) {
    auto emit = [&](bool r, size_t a, size_t b) {
        if (b <= a) return;
        std::string s = text_.substr(a, b - a);
        (r ? reasoning_ : content_) += s;
        if (!out.empty() && out.back().reasoning == r) out.back().text += s;
        else out.push_back({r, std::move(s)});
    };
    for (;;) {
        if (stop_hit()) return;
        if (in_reasoning_) {
            const size_t j = text_.find("</think>", released_);
            if (j != std::string::npos) {
                emit(true, released_, j);
                released_ = j + 8;
                in_reasoning_ = false;
                content_start_ = released_;
                continue;
            }
            size_t upto = text_.size() - (final ? 0 : partial_suffix(text_, released_, "</think>"));
            if (!final) upto = std::max(released_, utf8_cut(text_, upto));
            emit(true, released_, upto);
            released_ = upto;
            return;
        }
        if (tool_start_ != std::string::npos) return;   // tool calls: the rest waits for the end
        size_t s_at = std::string::npos;
        std::string s_str;
        for (const auto& s : stops_) {
            const size_t j = text_.find(s, released_);
            if (j < s_at) { s_at = j; s_str = s; }
        }
        const size_t t_at = tools_ ? text_.find("<tool_call>", released_) : std::string::npos;
        if (s_at != std::string::npos && s_at < t_at) {
            emit(false, released_, s_at);
            released_ = s_at;
            stop_at_ = s_at;
            stop_str_ = s_str;
            return;
        }
        if (t_at != std::string::npos) {
            emit(false, released_, t_at);
            released_ = t_at;
            tool_start_ = t_at;
            return;
        }
        size_t hold = 0;
        if (!final) {
            for (const auto& s : stops_) hold = std::max(hold, partial_suffix(text_, released_, s));
            if (tools_) hold = std::max(hold, partial_suffix(text_, released_, "<tool_call>"));
        }
        size_t upto = text_.size() - hold;
        if (!final) upto = std::max(released_, utf8_cut(text_, upto));
        emit(false, released_, upto);
        released_ = upto;
        return;
    }
}

void ReplyParser::cut_at_released() {
    if (stop_at_ == std::string::npos) {
        stop_at_ = released_;   // (no stop string: stop_string() stays empty)
        if (tool_start_ != std::string::npos && tool_start_ >= released_) tool_start_ = std::string::npos;
    }
}

void ReplyParser::kept(int& n, std::string& tail) const {
    size_t ve = stop_at_ != std::string::npos ? stop_at_ : tool_start_ != std::string::npos ? text_.size() : released_;
    size_t k = 0;
    while (k < tok_end_.size() && tok_end_[k] <= ve) ++k;
    n = (int) k;
    tail = text_.substr(k ? tok_end_[k - 1] : 0, ve - (k ? tok_end_[k - 1] : 0));
}

std::vector<ToolCall> ReplyParser::tool_calls(std::string& error) const {
    std::vector<ToolCall> calls;
    if (tool_start_ == std::string::npos) return calls;
    const std::string s = text_.substr(tool_start_, (stop_at_ != std::string::npos && stop_at_ > tool_start_
                                                         ? stop_at_ : text_.size()) - tool_start_);
    size_t i = 0;
    while ((i = s.find("<tool_call>", i)) != std::string::npos) {
        const size_t end = s.find("</tool_call>", i);
        const std::string body = s.substr(i + 11, (end == std::string::npos ? s.size() : end) - i - 11);
        i = end == std::string::npos ? s.size() : end + 12;
        const size_t f = body.find("<function=");
        if (f == std::string::npos) { error = "a tool call without <function=...>"; continue; }
        const size_t fe = body.find('>', f);
        if (fe == std::string::npos) { error = "an unterminated <function=...>"; continue; }
        ToolCall c;
        c.name = trim_ws(body.substr(f + 10, fe - f - 10));
        size_t q = fe + 1;
        const size_t fend = body.find("</function>", q);
        for (;;) {
            const size_t pa = body.find("<parameter=", q);
            if (pa == std::string::npos || (fend != std::string::npos && pa > fend)) break;
            const size_t pe = body.find('>', pa);
            if (pe == std::string::npos) break;
            const std::string key = trim_ws(body.substr(pa + 11, pe - pa - 11));
            size_t vs = pe + 1;
            if (vs < body.size() && body[vs] == '\n') ++vs;
            size_t ve = body.find("</parameter>", vs);
            const bool closed = ve != std::string::npos;
            if (!closed) ve = fend != std::string::npos ? fend : body.size();
            size_t vend = ve;
            if (vend > vs && body[vend - 1] == '\n') --vend;
            c.args.push_back({key, body.substr(vs, vend - vs)});
            q = closed ? ve + 12 : ve;
        }
        if (end == std::string::npos) error = "an unterminated tool call";
        calls.push_back(std::move(c));
    }
    return calls;
}

}  // namespace ruby
