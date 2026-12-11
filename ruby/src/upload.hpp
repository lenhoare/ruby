// ruby.cpp weight upload: large sequential file reads into two pinned buffers, each copied to the GPU
// asynchronously while the next chunk is read (instead of page-faulting through the memory map).
#pragma once

#include <cstdint>
#include <vector>

#include <cuda_runtime.h>

#include "gguf.hpp"

namespace ruby {

class Uploader {
public:
    explicit Uploader(const Gguf& g, size_t chunk_bytes = 64u << 20);
    ~Uploader();
    Uploader(const Uploader&) = delete;
    Uploader& operator=(const Uploader&) = delete;

    // one piece of a read: bytes [off, off + n) of the read range land at dev
    struct Piece { uint64_t off, n; void* dev; };
    // reads bytes [src_off, src_off + n) of tensor t once, sequentially, and copies the pieces out of it
    void read(const GTensor& t, uint64_t src_off, uint64_t n, const std::vector<Piece>& pieces);
    void tensor(const GTensor& t, void* dev) { read(t, 0, t.nbytes, {{0, t.nbytes, dev}}); }
    void finish();   // waits for every copy
    uint64_t bytes_read() const { return bytes_read_; }

private:
    const Gguf& g_;
    size_t chunk_;
    uint8_t* buf_[2] = {nullptr, nullptr};
    cudaEvent_t done_[2] = {nullptr, nullptr};
    cudaStream_t s_ = nullptr;
    int cur_ = 0;
    uint64_t bytes_read_ = 0;
};

}  // namespace ruby
