// ruby.cpp GGUF reader: header, metadata (all value types), tensor table; split files (name-0000N-of-0000M.gguf).
// Tensor data is read on demand with read_tensor(); nothing is memory-mapped.
#pragma once

#include <cstdint>
#include <cstdio>
#include <map>
#include <memory>
#include <string>
#include <variant>
#include <vector>

namespace ruby {

enum class GType : uint32_t {   // ggml tensor types used by this model (values match ggml.h)
    F32 = 0, F16 = 1, Q4_0 = 2, Q4_1 = 3, Q5_0 = 6, Q5_1 = 7, Q8_0 = 8, Q8_1 = 9, Q2_K = 10, Q3_K = 11, Q4_K = 12,
    Q5_K = 13, Q6_K = 14, Q8_K = 15, IQ2_XXS = 16, IQ2_XS = 17, IQ3_XXS = 18, IQ1_S = 19, IQ4_NL = 20, IQ3_S = 21,
    IQ2_S = 22, IQ4_XS = 23, I8 = 24, I16 = 25, I32 = 26, I64 = 27, F64 = 28, IQ1_M = 29, BF16 = 30,
};
const char* gtype_name(GType t);
// bytes per block and elements per block; {0, 0} for a type this build does not know
struct GTypeSize { uint32_t block_bytes, block_elems; };
GTypeSize gtype_size(GType t);

struct GTensor {
    std::string name;
    GType type{};
    std::vector<int64_t> ne;   // ggml order: ne[0] is the contiguous (row) dimension
    int file = 0;              // split index
    uint64_t offset = 0;       // absolute file offset of the data
    uint64_t nbytes = 0;
    int64_t nelem() const { int64_t n = 1; for (int64_t d : ne) n *= d; return n; }
    int64_t nrows() const { return ne.empty() ? 0 : nelem() / ne[0]; }
};

// a metadata value: scalars widen to int64 / uint64 / double; arrays keep their element type
using GArray = std::variant<std::vector<int64_t>, std::vector<uint64_t>, std::vector<double>, std::vector<std::string>,
                            std::vector<uint8_t> /* bool */>;
using GValue = std::variant<int64_t, uint64_t, double, bool, std::string, GArray>;

class Gguf {
public:
    // path: any one of the split files, or a single file
    explicit Gguf(const std::string& path);
    ~Gguf();
    Gguf(const Gguf&) = delete;
    Gguf& operator=(const Gguf&) = delete;

    const std::map<std::string, GValue>& kv() const { return kv_; }
    bool has(const std::string& k) const { return kv_.count(k) != 0; }
    // typed getters: throw if the key is missing (unless a default is given) or has the wrong kind
    int64_t i64(const std::string& k) const;
    int64_t i64(const std::string& k, int64_t def) const { return has(k) ? i64(k) : def; }
    double f64(const std::string& k) const;
    double f64(const std::string& k, double def) const { return has(k) ? f64(k) : def; }
    std::string str(const std::string& k) const;
    std::vector<int64_t> arr_i64(const std::string& k) const;   // accepts signed, unsigned and bool arrays
    std::vector<double> arr_f64(const std::string& k) const;
    std::vector<std::string> arr_str(const std::string& k) const;
    std::string value_str(const std::string& k, size_t max_items = 8) const;   // for printing

    const std::vector<GTensor>& tensors() const { return tensors_; }
    const GTensor* find(const std::string& name) const;
    const GTensor& get(const std::string& name) const;   // throws if absent
    void read_tensor(const GTensor& t, void* dst) const;
    void read_tensor(const GTensor& t, uint64_t off, uint64_t n, void* dst) const;
    // memory-map every file (read-only); afterwards data() gives a tensor's bytes in place
    void map();
    bool mapped() const { return !views_.empty(); }
    const uint8_t* data(const GTensor& t) const;
    int n_files() const { return (int) files_.size(); }
    const std::string& file_path(int i) const { return paths_[i]; }

private:
    void parse(int file_index, bool first);
    std::vector<std::FILE*> files_;
    std::vector<const uint8_t*> views_;
    std::vector<void*> map_handles_;
    std::vector<uint64_t> sizes_;
    std::vector<std::string> paths_;
    std::map<std::string, GValue> kv_;
    std::vector<GTensor> tensors_;
    std::map<std::string, size_t> idx_;
};

}  // namespace ruby
