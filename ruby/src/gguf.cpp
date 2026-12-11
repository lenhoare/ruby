#include "gguf.hpp"

#include <cstring>
#include <sstream>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <io.h>
#include <windows.h>
#endif
#include <stdexcept>

namespace ruby {
namespace {

int fseek64(std::FILE* f, uint64_t off) {
#ifdef _WIN32
    return _fseeki64(f, (long long) off, SEEK_SET);
#else
    return fseeko(f, (off_t) off, SEEK_SET);
#endif
}
uint64_t ftell64(std::FILE* f) {
#ifdef _WIN32
    return (uint64_t) _ftelli64(f);
#else
    return (uint64_t) ftello(f);
#endif
}

struct Rd {
    std::FILE* f;
    const std::string& path;
    void raw(void* p, size_t n) {
        if (std::fread(p, 1, n, f) != n) throw std::runtime_error("gguf: truncated header in " + path);
    }
    template <class T> T get() { T v; raw(&v, sizeof v); return v; }
    std::string str() {
        const uint64_t n = get<uint64_t>();
        if (n > (1u << 30)) throw std::runtime_error("gguf: bad string length in " + path);
        std::string s(n, '\0');
        if (n) raw(s.data(), n);
        return s;
    }
};

enum : uint32_t { U8, I8, U16, I16, U32, I32, F32, BOOL, STR, ARR, U64, I64, F64 };

GValue read_scalar(Rd& r, uint32_t t) {
    switch (t) {
        case U8: return (uint64_t) r.get<uint8_t>();
        case I8: return (int64_t) r.get<int8_t>();
        case U16: return (uint64_t) r.get<uint16_t>();
        case I16: return (int64_t) r.get<int16_t>();
        case U32: return (uint64_t) r.get<uint32_t>();
        case I32: return (int64_t) r.get<int32_t>();
        case F32: return (double) r.get<float>();
        case BOOL: return r.get<uint8_t>() != 0;
        case STR: return r.str();
        case U64: return r.get<uint64_t>();
        case I64: return r.get<int64_t>();
        case F64: return r.get<double>();
        default: throw std::runtime_error("gguf: unknown value type " + std::to_string(t));
    }
}

GValue read_value(Rd& r, uint32_t t) {
    if (t != ARR) return read_scalar(r, t);
    const uint32_t et = r.get<uint32_t>();
    const uint64_t n = r.get<uint64_t>();
    switch (et) {
        case U8: case U16: case U32: case U64: {
            std::vector<uint64_t> v(n);
            for (auto& x : v) x = std::get<uint64_t>(read_scalar(r, et));
            return GArray{std::move(v)};
        }
        case I8: case I16: case I32: case I64: {
            std::vector<int64_t> v(n);
            for (auto& x : v) x = std::get<int64_t>(read_scalar(r, et));
            return GArray{std::move(v)};
        }
        case F32: case F64: {
            std::vector<double> v(n);
            for (auto& x : v) x = std::get<double>(read_scalar(r, et));
            return GArray{std::move(v)};
        }
        case BOOL: {
            std::vector<uint8_t> v(n);
            for (auto& x : v) x = r.get<uint8_t>() != 0;
            return GArray{std::move(v)};
        }
        case STR: {
            std::vector<std::string> v(n);
            for (auto& x : v) x = r.str();
            return GArray{std::move(v)};
        }
        default: throw std::runtime_error("gguf: unsupported array element type " + std::to_string(et));
    }
}

// "name-00001-of-00002.gguf" -> ("name-", 2); otherwise count 1
bool split_pattern(const std::string& path, std::string& prefix, int& count) {
    const std::string tail = ".gguf";
    if (path.size() < 20 || path.compare(path.size() - tail.size(), tail.size(), tail) != 0) return false;
    const size_t p = path.size() - tail.size() - 14;   // "00001-of-00002" is 14 characters
    if (path.compare(p + 5, 4, "-of-") != 0) return false;
    prefix = path.substr(0, p);
    count = std::atoi(path.substr(p + 9, 5).c_str());
    return count > 0;
}

}  // namespace

const char* gtype_name(GType t) {
    switch (t) {
        case GType::F32: return "F32"; case GType::F16: return "F16"; case GType::BF16: return "BF16";
        case GType::Q4_0: return "Q4_0"; case GType::Q4_1: return "Q4_1"; case GType::Q5_0: return "Q5_0";
        case GType::Q5_1: return "Q5_1"; case GType::Q8_0: return "Q8_0"; case GType::Q8_1: return "Q8_1";
        case GType::Q2_K: return "Q2_K"; case GType::Q3_K: return "Q3_K"; case GType::Q4_K: return "Q4_K";
        case GType::Q5_K: return "Q5_K"; case GType::Q6_K: return "Q6_K"; case GType::Q8_K: return "Q8_K";
        case GType::IQ2_XXS: return "IQ2_XXS"; case GType::IQ2_XS: return "IQ2_XS"; case GType::IQ3_XXS: return "IQ3_XXS";
        case GType::IQ1_S: return "IQ1_S"; case GType::IQ4_NL: return "IQ4_NL"; case GType::IQ3_S: return "IQ3_S";
        case GType::IQ2_S: return "IQ2_S"; case GType::IQ4_XS: return "IQ4_XS"; case GType::IQ1_M: return "IQ1_M";
        case GType::I8: return "I8"; case GType::I16: return "I16"; case GType::I32: return "I32";
        case GType::I64: return "I64"; case GType::F64: return "F64";
    }
    return "?";
}

GTypeSize gtype_size(GType t) {
    switch (t) {
        case GType::F32: return {4, 1}; case GType::F16: return {2, 1}; case GType::BF16: return {2, 1};
        case GType::I8: return {1, 1}; case GType::I16: return {2, 1}; case GType::I32: return {4, 1};
        case GType::I64: return {8, 1}; case GType::F64: return {8, 1};
        case GType::Q4_0: return {18, 32}; case GType::Q4_1: return {20, 32}; case GType::Q5_0: return {22, 32};
        case GType::Q5_1: return {24, 32}; case GType::Q8_0: return {34, 32}; case GType::Q8_1: return {36, 32};
        case GType::IQ4_NL: return {18, 32};
        case GType::Q2_K: return {84, 256}; case GType::Q3_K: return {110, 256}; case GType::Q4_K: return {144, 256};
        case GType::Q5_K: return {176, 256}; case GType::Q6_K: return {210, 256}; case GType::Q8_K: return {292, 256};
        case GType::IQ2_XXS: return {66, 256}; case GType::IQ2_XS: return {74, 256}; case GType::IQ3_XXS: return {98, 256};
        case GType::IQ1_S: return {50, 256}; case GType::IQ3_S: return {110, 256}; case GType::IQ2_S: return {82, 256};
        case GType::IQ4_XS: return {136, 256}; case GType::IQ1_M: return {56, 256};
    }
    return {0, 0};
}

Gguf::Gguf(const std::string& path) {
    std::string prefix;
    int count = 1;
    if (split_pattern(path, prefix, count) && count > 1) {
        char buf[32];
        for (int i = 1; i <= count; ++i) {
            std::snprintf(buf, sizeof buf, "%05d-of-%05d.gguf", i, count);
            paths_.push_back(prefix + buf);
        }
    } else {
        paths_.push_back(path);
    }
    for (size_t i = 0; i < paths_.size(); ++i) {
        std::FILE* f = std::fopen(paths_[i].c_str(), "rb");
        if (!f) {
            for (auto* g : files_) std::fclose(g);
            throw std::runtime_error("gguf: cannot open " + paths_[i]);
        }
        files_.push_back(f);
    }
    try {
        for (size_t i = 0; i < files_.size(); ++i) parse((int) i, i == 0);
    } catch (...) {
        for (auto* g : files_) std::fclose(g);
        files_.clear();
        throw;
    }
    if (has("split.count") && (size_t) i64("split.count") != files_.size())
        throw std::runtime_error("gguf: split.count does not match the files found");
}

Gguf::~Gguf() {
#ifdef _WIN32
    for (const uint8_t* v : views_) UnmapViewOfFile(v);
    for (void* h : map_handles_) CloseHandle((HANDLE) h);
#endif
    for (auto* f : files_) std::fclose(f);
}

void Gguf::map() {
#ifdef _WIN32
    if (mapped()) return;
    for (size_t i = 0; i < files_.size(); ++i) {
        HANDLE fh = (HANDLE) _get_osfhandle(_fileno(files_[i]));
        LARGE_INTEGER sz;
        if (!GetFileSizeEx(fh, &sz)) throw std::runtime_error("gguf: cannot size " + paths_[i]);
        HANDLE mh = CreateFileMappingW(fh, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!mh) throw std::runtime_error("gguf: cannot map " + paths_[i]);
        const void* v = MapViewOfFile(mh, FILE_MAP_READ, 0, 0, 0);
        if (!v) { CloseHandle(mh); throw std::runtime_error("gguf: cannot map a view of " + paths_[i]); }
        map_handles_.push_back(mh);
        views_.push_back((const uint8_t*) v);
        sizes_.push_back((uint64_t) sz.QuadPart);
    }
#else
    throw std::runtime_error("gguf: map() is only written for Windows so far");
#endif
}

const uint8_t* Gguf::data(const GTensor& t) const {
    if (!mapped()) throw std::runtime_error("gguf: data() needs map() first");
    if (t.offset + t.nbytes > sizes_[t.file]) throw std::runtime_error("gguf: tensor past the end of its file: " + t.name);
    return views_[t.file] + t.offset;
}

void Gguf::parse(int fi, bool first) {
    Rd r{files_[fi], paths_[fi]};
    char magic[4];
    r.raw(magic, 4);
    if (std::memcmp(magic, "GGUF", 4) != 0) throw std::runtime_error("gguf: not a GGUF file: " + paths_[fi]);
    const uint32_t version = r.get<uint32_t>();
    if (version < 2 || version > 3) throw std::runtime_error("gguf: unsupported version " + std::to_string(version));
    const uint64_t nt = r.get<uint64_t>(), nkv = r.get<uint64_t>();
    uint64_t alignment = 32;
    for (uint64_t i = 0; i < nkv; ++i) {
        std::string key = r.str();
        const uint32_t t = r.get<uint32_t>();
        GValue v = read_value(r, t);
        if (key == "general.alignment") alignment = std::get<uint64_t>(v);
        if (first || !kv_.count(key)) kv_[std::move(key)] = std::move(v);
    }
    std::vector<GTensor> local(nt);
    for (auto& t : local) {
        t.name = r.str();
        const uint32_t nd = r.get<uint32_t>();
        if (nd == 0 || nd > 4) throw std::runtime_error("gguf: bad dimension count for " + t.name);
        t.ne.resize(nd);
        for (auto& d : t.ne) d = r.get<int64_t>();
        t.type = (GType) r.get<uint32_t>();
        t.offset = r.get<uint64_t>();
        t.file = fi;
        const GTypeSize s = gtype_size(t.type);
        if (s.block_elems == 0) throw std::runtime_error("gguf: unknown tensor type for " + t.name);
        if (t.ne[0] % s.block_elems) throw std::runtime_error("gguf: row not a whole number of blocks in " + t.name);
        t.nbytes = (uint64_t) (t.nelem() / s.block_elems) * s.block_bytes;
    }
    const uint64_t data = (ftell64(files_[fi]) + alignment - 1) / alignment * alignment;
    for (auto& t : local) {
        t.offset += data;
        if (idx_.count(t.name)) throw std::runtime_error("gguf: duplicate tensor " + t.name);
        idx_[t.name] = tensors_.size();
        tensors_.push_back(std::move(t));
    }
}

int64_t Gguf::i64(const std::string& k) const {
    auto it = kv_.find(k);
    if (it == kv_.end()) throw std::runtime_error("gguf: missing key " + k);
    if (auto p = std::get_if<int64_t>(&it->second)) return *p;
    if (auto p = std::get_if<uint64_t>(&it->second)) return (int64_t) *p;
    if (auto p = std::get_if<bool>(&it->second)) return *p;
    throw std::runtime_error("gguf: key " + k + " is not an integer");
}

double Gguf::f64(const std::string& k) const {
    auto it = kv_.find(k);
    if (it == kv_.end()) throw std::runtime_error("gguf: missing key " + k);
    if (auto p = std::get_if<double>(&it->second)) return *p;
    return (double) i64(k);
}

std::string Gguf::str(const std::string& k) const {
    auto it = kv_.find(k);
    if (it == kv_.end()) throw std::runtime_error("gguf: missing key " + k);
    if (auto p = std::get_if<std::string>(&it->second)) return *p;
    throw std::runtime_error("gguf: key " + k + " is not a string");
}

std::vector<int64_t> Gguf::arr_i64(const std::string& k) const {
    auto it = kv_.find(k);
    if (it == kv_.end()) throw std::runtime_error("gguf: missing key " + k);
    if (auto a = std::get_if<GArray>(&it->second)) {
        if (auto v = std::get_if<std::vector<int64_t>>(a)) return *v;
        if (auto v = std::get_if<std::vector<uint64_t>>(a)) return {v->begin(), v->end()};
        if (auto v = std::get_if<std::vector<uint8_t>>(a)) return {v->begin(), v->end()};
    }
    return {i64(k)};   // a scalar stands for a one-element array
}

std::vector<double> Gguf::arr_f64(const std::string& k) const {
    auto it = kv_.find(k);
    if (it == kv_.end()) throw std::runtime_error("gguf: missing key " + k);
    if (auto a = std::get_if<GArray>(&it->second))
        if (auto v = std::get_if<std::vector<double>>(a)) return *v;
    std::vector<double> out;
    for (int64_t x : arr_i64(k)) out.push_back((double) x);
    return out;
}

std::vector<std::string> Gguf::arr_str(const std::string& k) const {
    auto it = kv_.find(k);
    if (it == kv_.end()) throw std::runtime_error("gguf: missing key " + k);
    if (auto a = std::get_if<GArray>(&it->second))
        if (auto v = std::get_if<std::vector<std::string>>(a)) return *v;
    throw std::runtime_error("gguf: key " + k + " is not a string array");
}

std::string Gguf::value_str(const std::string& k, size_t max_items) const {
    const GValue& v = kv_.at(k);
    std::ostringstream o;
    auto list = [&](const auto& vec) {
        o << "[" << vec.size() << "]";
        for (size_t i = 0; i < vec.size() && i < max_items; ++i) o << (i ? ", " : " ") << vec[i];
        if (vec.size() > max_items) o << ", ...";
    };
    std::visit([&](const auto& x) {
        using T = std::decay_t<decltype(x)>;
        if constexpr (std::is_same_v<T, GArray>) {
            std::visit([&](const auto& vec) {
                using E = typename std::decay_t<decltype(vec)>::value_type;
                if constexpr (std::is_same_v<E, uint8_t>) { std::vector<int> w(vec.begin(), vec.end()); list(w); }
                else list(vec);
            }, x);
        } else if constexpr (std::is_same_v<T, std::string>) {
            o << '"' << (x.size() > 80 ? x.substr(0, 80) + "..." : x) << '"';
        } else {
            o << x;
        }
    }, v);
    return o.str();
}

const GTensor* Gguf::find(const std::string& name) const {
    auto it = idx_.find(name);
    return it == idx_.end() ? nullptr : &tensors_[it->second];
}

const GTensor& Gguf::get(const std::string& name) const {
    const GTensor* t = find(name);
    if (!t) throw std::runtime_error("gguf: missing tensor " + name);
    return *t;
}

void Gguf::read_tensor(const GTensor& t, void* dst) const { read_tensor(t, 0, t.nbytes, dst); }

void Gguf::read_tensor(const GTensor& t, uint64_t off, uint64_t n, void* dst) const {
    if (off + n > t.nbytes) throw std::runtime_error("gguf: read past the end of " + t.name);
    std::FILE* f = files_[t.file];
    if (fseek64(f, t.offset + off) != 0) throw std::runtime_error("gguf: seek failed in " + t.name);
    if (std::fread(dst, 1, n, f) != n) throw std::runtime_error("gguf: short read in " + t.name);
}

}  // namespace ruby
