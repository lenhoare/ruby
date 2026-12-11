#include "tokenizer.hpp"

#include <stdexcept>

#include "llama.h"

namespace ruby {

struct Tokenizer::Impl {
    llama_model* model = nullptr;
    const llama_vocab* vocab = nullptr;
};

namespace {
void quiet_log(enum ggml_log_level level, const char* text, void*) {
    if (level == GGML_LOG_LEVEL_ERROR) std::fputs(text, stderr);
}
}  // namespace

Tokenizer::Tokenizer(const std::string& gguf_path) : p_(std::make_unique<Impl>()) {
    llama_log_set(quiet_log, nullptr);
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.vocab_only = true;
    mp.n_gpu_layers = 0;
    p_->model = llama_model_load_from_file(gguf_path.c_str(), mp);
    if (!p_->model) throw std::runtime_error("tokenizer: cannot load the vocabulary from " + gguf_path);
    p_->vocab = llama_model_get_vocab(p_->model);
}

Tokenizer::~Tokenizer() {
    if (p_ && p_->model) llama_model_free(p_->model);
}

std::vector<int32_t> Tokenizer::encode(const std::string& text, bool parse_special) const {
    int32_t n = -llama_tokenize(p_->vocab, text.data(), (int32_t) text.size(), nullptr, 0, false, parse_special);
    std::vector<int32_t> out(n > 0 ? n : 0);
    if (n > 0) {
        const int32_t m = llama_tokenize(p_->vocab, text.data(), (int32_t) text.size(), out.data(), n, false, parse_special);
        if (m != n) throw std::runtime_error("tokenizer: tokenize size mismatch");
    }
    return out;
}

std::string Tokenizer::piece(int32_t token) const {
    char buf[256];
    int32_t n = llama_token_to_piece(p_->vocab, token, buf, sizeof buf, 0, true);
    if (n >= 0) return std::string(buf, n);
    std::string s(-n, '\0');
    n = llama_token_to_piece(p_->vocab, token, s.data(), (int32_t) s.size(), 0, true);
    s.resize(n > 0 ? n : 0);
    return s;
}

std::string Tokenizer::decode(const std::vector<int32_t>& tokens) const {
    std::string s;
    for (int32_t t : tokens) s += piece(t);
    return s;
}

bool Tokenizer::is_eog(int32_t token) const { return llama_vocab_is_eog(p_->vocab, token); }

int32_t Tokenizer::n_vocab() const { return llama_vocab_n_tokens(p_->vocab); }

std::string Tokenizer::chat_prompt(const std::vector<std::pair<std::string, std::string>>& messages) const {
    const char* tmpl = llama_model_chat_template(p_->model, nullptr);
    if (!tmpl) throw std::runtime_error("tokenizer: the model has no chat template");
    std::vector<llama_chat_message> msgs;
    for (const auto& [role, content] : messages) msgs.push_back({role.c_str(), content.c_str()});
    std::vector<char> buf(8192);
    int32_t n = llama_chat_apply_template(tmpl, msgs.data(), msgs.size(), true, buf.data(), (int32_t) buf.size());
    if (n < 0) throw std::runtime_error("tokenizer: the chat template is not supported by llama_chat_apply_template");
    if (n > (int32_t) buf.size()) {
        buf.resize(n);
        n = llama_chat_apply_template(tmpl, msgs.data(), msgs.size(), true, buf.data(), (int32_t) buf.size());
    }
    return std::string(buf.data(), n);
}

}  // namespace ruby
