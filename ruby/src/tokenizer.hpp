// ruby.cpp tokenizer: for now a thin wrapper around llama.cpp's vocabulary (vocab-only load, no weights), so our
// tokens match the oracle exactly. Off the speed path; to be replaced by our own BPE later.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace ruby {

class Tokenizer {
public:
    explicit Tokenizer(const std::string& gguf_path);
    ~Tokenizer();
    Tokenizer(const Tokenizer&) = delete;
    Tokenizer& operator=(const Tokenizer&) = delete;

    // parse_special: text like "<|im_start|>" becomes its special token
    std::vector<int32_t> encode(const std::string& text, bool parse_special = true) const;
    std::string piece(int32_t token) const;          // the text of one token (special tokens rendered)
    std::string decode(const std::vector<int32_t>& tokens) const;
    bool is_eog(int32_t token) const;                // end of generation (EOS, end of turn, ...)
    int32_t n_vocab() const;
    // the model's chat template applied to (role, content) messages, with the assistant prompt opened
    std::string chat_prompt(const std::vector<std::pair<std::string, std::string>>& messages) const;

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

}  // namespace ruby
