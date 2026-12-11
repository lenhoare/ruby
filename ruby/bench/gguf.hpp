// ruby.cpp - minimal GGUF reader: tensor table + raw byte reads (no mmap, no allocation of tensor data).
#pragma once

#include <cstdint>
#include <cstdio>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "ggml.h"

namespace ruby {

struct GgufTensor {
    std::string name;
    std::vector<int64_t> ne;   // ne[0] is the contiguous (reduction) dimension
    int type = -1;             // ggml_type id (GGUF uses the same ids)
    uint64_t offset = 0;       // from the start of the data section
    uint64_t nbytes = 0;
    int64_t nelem() const { int64_t n = 1; for (auto d : ne) n *= d; return n; }
};

inline uint64_t row_bytes(int type, int64_t n) {
    const auto* tr = ggml_get_type_traits((ggml_type) type);
    return (uint64_t) (n / tr->blck_size) * tr->type_size;
}

class Gguf {
public:
    explicit Gguf(const std::string& path) : path_(path) {
        f_ = std::fopen(path.c_str(), "rb");
        if (!f_) throw std::runtime_error("gguf: cannot open " + path);
        if (u32() != 0x46554747u) throw std::runtime_error("gguf: bad magic in " + path);
        u32();   // version
        const uint64_t nt = u64(), nkv = u64();
        uint64_t align = 32;
        for (uint64_t i = 0; i < nkv; ++i) {
            const std::string key = str();
            const uint32_t t = u32();
            if (key == "general.alignment" && t == 4) align = u32();
            else skip(t);
        }
        for (uint64_t i = 0; i < nt; ++i) {
            GgufTensor g;
            g.name = str();
            const uint32_t nd = u32();
            for (uint32_t d = 0; d < nd; ++d) g.ne.push_back((int64_t) u64());
            g.type = (int) u32();
            g.offset = u64();
            g.nbytes = row_bytes(g.type, g.ne[0]) * (uint64_t) (g.nelem() / g.ne[0]);
            idx_[g.name] = t_.size();
            t_.push_back(std::move(g));
        }
        const uint64_t pos = (uint64_t) _ftelli64(f_);
        data_ = (pos + align - 1) / align * align;
    }
    ~Gguf() { if (f_) std::fclose(f_); }
    Gguf(const Gguf&) = delete;
    Gguf& operator=(const Gguf&) = delete;

    const std::vector<GgufTensor>& tensors() const { return t_; }
    const GgufTensor* find(const std::string& n) const {
        auto it = idx_.find(n);
        return it == idx_.end() ? nullptr : &t_[it->second];
    }
    // Reads `n` bytes starting `off` bytes into tensor `t`.
    void read(const GgufTensor& t, uint64_t off, uint64_t n, void* dst) const {
        if (off + n > t.nbytes) throw std::runtime_error("gguf: read past the end of " + t.name);
        _fseeki64(f_, (long long) (data_ + t.offset + off), SEEK_SET);
        if (std::fread(dst, 1, n, f_) != n) throw std::runtime_error("gguf: short read in " + t.name);
    }

private:
    uint32_t u32() { uint32_t v; rd(&v, 4); return v; }
    uint64_t u64() { uint64_t v; rd(&v, 8); return v; }
    std::string str() { std::string s(u64(), '\0'); if (!s.empty()) rd(s.data(), s.size()); return s; }
    void rd(void* p, size_t n) { if (std::fread(p, 1, n, f_) != n) throw std::runtime_error("gguf: truncated header"); }
    void skip(uint32_t t) {
        static const int sz[13] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
        if (t == 8) { str(); return; }
        if (t == 9) { const uint32_t at = u32(); const uint64_t n = u64(); for (uint64_t i = 0; i < n; ++i) skip(at); return; }
        if (t > 12) throw std::runtime_error("gguf: unknown kv type");
        _fseeki64(f_, sz[t], SEEK_CUR);
    }

    std::string path_;
    FILE* f_ = nullptr;
    uint64_t data_ = 0;
    std::vector<GgufTensor> t_;
    std::map<std::string, size_t> idx_;
};

}  // namespace ruby
