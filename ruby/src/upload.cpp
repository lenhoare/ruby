#include "upload.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace ruby {
namespace {
void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("upload: ") + what + ": " + cudaGetErrorString(e));
}
}  // namespace

Uploader::Uploader(const Gguf& g, size_t chunk_bytes) : g_(g), chunk_(chunk_bytes) {
    ck(cudaStreamCreateWithFlags(&s_, cudaStreamNonBlocking), "stream");
    for (int i = 0; i < 2; ++i) {
        ck(cudaHostAlloc((void**) &buf_[i], chunk_, cudaHostAllocDefault), "pinned buffer");
        ck(cudaEventCreateWithFlags(&done_[i], cudaEventDisableTiming), "event");
        ck(cudaEventRecord(done_[i], s_), "event record");
    }
}

Uploader::~Uploader() {
    if (s_) cudaStreamSynchronize(s_);
    for (int i = 0; i < 2; ++i) {
        if (buf_[i]) cudaFreeHost(buf_[i]);
        if (done_[i]) cudaEventDestroy(done_[i]);
    }
    if (s_) cudaStreamDestroy(s_);
}

void Uploader::read(const GTensor& t, uint64_t src_off, uint64_t n, const std::vector<Piece>& pieces) {
    for (uint64_t pos = 0; pos < n; pos += chunk_) {
        const uint64_t len = std::min<uint64_t>(chunk_, n - pos);
        ck(cudaEventSynchronize(done_[cur_]), "waiting for a buffer");   // its previous copies are done
        g_.read_tensor(t, src_off + pos, len, buf_[cur_]);
        bytes_read_ += len;
        for (const Piece& p : pieces) {   // the part of each piece inside [pos, pos + len)
            const uint64_t a = std::max(p.off, pos), b = std::min(p.off + p.n, pos + len);
            if (a >= b) continue;
            ck(cudaMemcpyAsync((uint8_t*) p.dev + (a - p.off), buf_[cur_] + (a - pos), b - a, cudaMemcpyHostToDevice, s_), "copy");
        }
        ck(cudaEventRecord(done_[cur_], s_), "event record");
        cur_ ^= 1;
    }
}

void Uploader::finish() { ck(cudaStreamSynchronize(s_), "finishing the upload"); }

}  // namespace ruby
