// ruby-tok: tokenize text with the engine's tokenizer. Usage: ruby-tok model.gguf "text" [--chat]
//   ruby-tok model.gguf --pieces id...                 the text of tokens
//   ruby-tok model.gguf --count out.txt list.txt       token frequencies over the files listed in list.txt (one path a
//                                                      line): out.txt = every token id, most frequent first (ties and
//                                                      unseen ids in id order) - a draft-vocab ranking for ruby-engine
#include <algorithm>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include <cstdio>
#include <cstring>

#include "../src/platform.hpp"
#include "../src/tokenizer.hpp"

int main(int argc, char** argv) {
    if (argc < 3) { std::fprintf(stderr, "usage: ruby-tok model.gguf \"text\" [--chat]\n"); return 2; }
    ruby::utf8_console();
    const auto args = ruby::utf8_args(argc, argv);
    try {
        ruby::Tokenizer tok(args[1]);
        if (args[2] == "--pieces") {
            for (size_t i = 3; i < args.size(); ++i) {
                const int t = std::atoi(args[i].c_str());
                std::printf("%6d -> '%s'\n", t, tok.piece(t).c_str());
            }
            return 0;
        }
        if (args[2] == "--count" && args.size() >= 5) {
            std::vector<long long> cnt(tok.n_vocab(), 0);
            std::ifstream lst(args[4]);
            std::string path;
            long long files = 0, total = 0;
            while (std::getline(lst, path)) {
                if (!path.empty() && path.back() == '\r') path.pop_back();
                std::ifstream f(path, std::ios::binary);
                if (!f) continue;
                std::stringstream ss;
                ss << f.rdbuf();
                const std::string text = ss.str();
                if (text.empty() || text.size() > (8u << 20)) continue;
                for (size_t at = 0; at < text.size(); at += 65536) {   // chunked at line ends
                    size_t end = std::min(text.size(), at + 65536);
                    if (end < text.size()) {
                        const size_t nl = text.find('\n', end);
                        end = nl == std::string::npos ? text.size() : nl + 1;
                    }
                    for (int32_t t : tok.encode(text.substr(at, end - at))) if (t >= 0 && t < tok.n_vocab()) { ++cnt[t]; ++total; }
                    at = end - 65536;
                }
                ++files;
            }
            std::vector<int> ord(tok.n_vocab());
            for (int i = 0; i < tok.n_vocab(); ++i) ord[i] = i;
            std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return cnt[a] > cnt[b]; });
            std::FILE* o = std::fopen(args[3].c_str(), "w");
            if (!o) throw std::runtime_error("cannot write " + args[3]);
            long long seen = 0;
            for (int i = 0; i < tok.n_vocab(); ++i) { std::fprintf(o, "%d\n", ord[i]); seen += cnt[ord[i]] > 0; }
            std::fclose(o);
            long long cum = 0;
            std::printf("%lld files, %lld tokens, %lld distinct ids;", files, total, seen);
            for (int n : {8192, 16384, 32768, 65536}) {
                cum = 0;
                for (int i = 0; i < n && i < tok.n_vocab(); ++i) cum += cnt[ord[i]];
                std::printf(" top %d covers %.2f%%", n, 100.0 * cum / std::max(1LL, total));
            }
            std::printf("\n");
            return 0;
        }
        std::string text = args[2];
        if (args.size() > 3 && args[3] == "--chat") {
            text = tok.chat_prompt({{"user", text}});
            std::printf("prompt: [%s]\n", text.c_str());
        }
        auto ids = tok.encode(text);
        std::printf("n_vocab %d, %zu tokens:", tok.n_vocab(), ids.size());
        for (int32_t t : ids) std::printf(" %d", t);
        std::printf("\n");
        for (int32_t t : ids) std::printf("%6d -> '%s'%s\n", t, tok.piece(t).c_str(), tok.is_eog(t) ? " (eog)" : "");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ruby-tok: %s\n", e.what());
        return 1;
    }
    return 0;
}
