// The model's chat format (the Qwen4 template in the GGUF, text-only), as token ids, and the reply parser. Shared by
// ruby-cli and ruby-server.
//
// Rendering follows the template exactly (system "Reasoning effort is set to ..." block with the tools, ChatML
// messages, assistant turns as <think>reasoning</think>content + tool calls, tool results, the generation prompt
// "<|im_start|>assistant\n<think>" or "...<think></think>" with effort off). Structure is encoded with special tokens,
// message data without (the template's anti-injection rule: text never becomes a control token); the pieces are encoded
// one by one, so a conversation's tokens are always a prefix of its continuation's (the server's prefix cache).
#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <utility>
#include <vector>

#include "tokenizer.hpp"

namespace ruby {

struct ToolCall {
    std::string id, name;
    // the arguments in order, each rendered as the template does (a string as is, anything else as Python-style JSON)
    std::vector<std::pair<std::string, std::string>> args;
};

struct ChatMsg {
    std::string role;   // system | developer | user | assistant | tool
    std::string content;
    std::string reasoning;   // assistant: reasoning_content / thinking
    bool has_reasoning = false;
    std::vector<ToolCall> tool_calls;
    std::string tool_call_id;   // tool
};

// effort: xhigh | high | low | off
struct ChatPrompt {
    std::vector<ChatMsg> msgs;
    std::vector<std::string> tools;   // each tool's JSON (Python separators), {"type": "function", "function": {...}}
    std::string effort = "high";
};

std::string trim_ws(const std::string& s);   // Python's str.strip() on ASCII whitespace

class ChatFormat {
public:
    explicit ChatFormat(const Tokenizer& tk);
    // the template's text (checks and debugging)
    std::string text(const ChatPrompt& p, bool gen_prompt = true) const;
    // token ids; sys_end = the tokens of the leading system blocks (the effort block, the tools, the system messages
    // before the first other message). reuse: called for each assistant message; it may give the reply's tokens
    // after the header "<|im_start|>assistant\n<think>" ("<think></think>" with effort off and no reasoning) up to and
    // including <|im_end|> (the server's record of a reply it generated, so the history is what the model produced)
    struct Tokens { std::vector<int32_t> ids; int sys_end = 0; };
    using Reuse = std::function<bool(const ChatMsg& m, const std::string& effort, std::vector<int32_t>& body)>;
    Tokens tokens(const ChatPrompt& p, const Reuse& reuse = {}) const;
    // the generation prompt's text after <|im_start|>assistant\n
    static bool starts_in_reasoning(const std::string& effort) { return effort != "off"; }
    std::vector<int32_t> enc(const std::string& structure) const { return tk.encode(structure, true); }
    std::vector<int32_t> data(const std::string& text) const { return tk.encode(text, false); }
    const Tokenizer& tok() const { return tk; }

private:
    std::vector<ChatMsg> ordered(const std::vector<ChatMsg>& msgs) const;
    std::string assistant_text(const ChatMsg& m, const std::string& effort) const;
    const Tokenizer& tk;
};

// The reply as it streams: reasoning (the generation prompt opens <think>) until </think>, then the content; stop
// strings cut the content; <tool_call> blocks (when tools are given) are kept out of the content and parsed at the end.
// Text is released only when it can no longer become a tag or stop string and ends on a whole UTF-8 character.
class ReplyParser {
public:
    ReplyParser(const Tokenizer& tk, bool reasoning_first, std::vector<std::string> stops, bool tools);
    struct Delta { bool reasoning; std::string text; };
    // the tokens generated so far (a growing list); returns the new deltas. done(): a stop string or the end
    std::vector<Delta> feed(const std::vector<int32_t>& gen, bool final);
    bool stop_hit() const { return stop_at_ != std::string::npos; }
    const std::string& stop_string() const { return stop_str_; }
    int consumed() const { return (int) n_tok_; }   // tokens taken in (an end-of-generation token included)
    bool eog() const { return eog_; }
    // after the final feed
    std::string reasoning() const { return reasoning_; }
    std::string content() const { return content_; }
    std::vector<ToolCall> tool_calls(std::string& error) const;   // args as raw strings (one newline trimmed each side)
    bool in_reasoning() const { return in_reasoning_; }
    // the reply as the model produced it, up to what was released: kept = the whole tokens it covers, tail = the text
    // of the released part past them (re-encoded when the reply comes back as history); closed = </think> was produced
    void kept(int& n, std::string& tail) const;
    // cut the reply at what was released (a client that went away)
    void cut_at_released();

private:
    void scan(bool final, std::vector<Delta>& out);
    const Tokenizer& tk;
    bool in_reasoning_, tools_;
    std::vector<std::string> stops_;
    std::string text_;              // the whole generated text (end-of-generation tokens excluded)
    std::vector<size_t> tok_end_;   // text_ offset after each token
    size_t n_tok_ = 0;
    bool eog_ = false;
    size_t released_ = 0;          // text_ bytes handed out (as deltas, or part of tags)
    size_t content_start_ = std::string::npos;
    size_t tool_start_ = std::string::npos;   // text_ offset of the first <tool_call>
    size_t stop_at_ = std::string::npos;      // text_ offset where a stop string begins
    std::string stop_str_;
    std::string reasoning_, content_;
};

}  // namespace ruby
