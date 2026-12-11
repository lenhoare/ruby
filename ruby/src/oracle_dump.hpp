// Reader for ruby-oracle's dump.bin: records "RORC" u32 pos, u32 name_len, name, u32 ggml type, u32 n_dims,
// i64 ne[4], u64 nbytes, data. A name can repeat at one position (the graph names both hyper-connection mixers of a
// layer "hc_norm-L", ...): get() takes the occurrence, in graph order.
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ruby {

struct DumpRec {
    int type = 0;   // ggml type: 0 F32, 1 F16, 26 I32
    int64_t ne[4] = {1, 1, 1, 1};
    std::vector<uint8_t> data;
    int64_t n() const { return ne[0] * ne[1] * ne[2] * ne[3]; }
    const float* f() const { return (const float*) data.data(); }
    const int32_t* i() const { return (const int32_t*) data.data(); }
};

class OracleDump {
public:
    explicit OracleDump(const std::string& path) {
        std::FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) throw std::runtime_error("cannot open " + path);
        char mg[4];
        while (std::fread(mg, 1, 4, f) == 4) {
            if (std::memcmp(mg, "RORC", 4)) throw std::runtime_error("bad record in " + path);
            uint32_t pos, nl, ty, nd;
            uint64_t nb;
            DumpRec r;
            std::fread(&pos, 4, 1, f);
            std::fread(&nl, 4, 1, f);
            std::string name(nl, '\0');
            std::fread(name.data(), 1, nl, f);
            std::fread(&ty, 4, 1, f);
            std::fread(&nd, 4, 1, f);
            std::fread(r.ne, 8, 4, f);
            std::fread(&nb, 8, 1, f);
            r.type = (int) ty;
            r.data.resize(nb);
            if (std::fread(r.data.data(), 1, nb, f) != nb) throw std::runtime_error("truncated " + path);
            recs_[{(int) pos, name}].push_back(std::move(r));
            if ((int) pos > max_pos_) max_pos_ = (int) pos;
        }
        std::fclose(f);
    }
    const DumpRec* find(int pos, const std::string& name, int occurrence = 0) const {
        auto it = recs_.find({pos, name});
        if (it == recs_.end() || occurrence >= (int) it->second.size()) return nullptr;
        return &it->second[occurrence];
    }
    const DumpRec& get(int pos, const std::string& name, int occurrence = 0) const {
        const DumpRec* r = find(pos, name, occurrence);
        if (!r) throw std::runtime_error("dump has no " + name + " #" + std::to_string(occurrence) + " at pos " + std::to_string(pos));
        return *r;
    }
    int count(int pos, const std::string& name) const {
        auto it = recs_.find({pos, name});
        return it == recs_.end() ? 0 : (int) it->second.size();
    }
    int max_pos() const { return max_pos_; }

private:
    std::map<std::pair<int, std::string>, std::vector<DumpRec>> recs_;
    int max_pos_ = -1;
};

}  // namespace ruby
