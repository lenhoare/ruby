// ruby.cpp - GPU kernel timing through CUPTI activity records: only kernel execution time counts (no launch
// overhead, no host time), and kernels launched inside other libraries (ggml-cuda, Strata) are seen too.
#pragma once

#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <string>
#include <vector>

#include <cupti.h>

namespace ruby {

struct KernelRec { std::string name; uint64_t ns; };

class KTimer {
public:
    static KTimer& get() { static KTimer t; return t; }

    // Call before the first CUDA call in the process.
    void init() {
        ck(cuptiActivityRegisterCallbacks(&buf_req, &buf_done), "register callbacks");
        ck(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL), "enable kernel activity");
    }
    // Drops every record so far (the caller has synchronized the device).
    void reset() { cuptiActivityFlushAll(1); std::lock_guard<std::mutex> l(mu_); recs_.clear(); }
    // Every record since the last reset (the caller has synchronized the device).
    std::vector<KernelRec> take() {
        cuptiActivityFlushAll(1);
        std::lock_guard<std::mutex> l(mu_);
        std::vector<KernelRec> r;
        r.swap(recs_);
        return r;
    }

    // "_ZN6strata7kernels18native_mmvq_kernelILi14E..." -> "native_mmvq_kernel<14>"; anything else unchanged.
    static std::string short_name(const char* m) {
        std::string s = m ? m : "?";
        if (s.rfind("_Z", 0) != 0) return s;
        size_t i = 2;
        if (i < s.size() && s[i] == 'N') ++i;
        std::string last;
        while (i < s.size() && std::isdigit((unsigned char) s[i])) {
            size_t n = 0;
            while (i < s.size() && std::isdigit((unsigned char) s[i])) n = n * 10 + (s[i++] - '0');
            if (i + n > s.size()) break;
            last = s.substr(i, n);
            i += n;
        }
        if (last.empty()) return s;
        if (s.compare(i, 3, "ILi") == 0) {   // first template argument, when it is an int
            size_t j = i + 3; std::string v;
            if (j < s.size() && s[j] == 'n') { v = "-"; ++j; }
            while (j < s.size() && std::isdigit((unsigned char) s[j])) v += s[j++];
            if (!v.empty()) last += "<" + v + ">";
        } else if (s.compare(i, 2, "IL") == 0) {   // an enum argument: ILN9ggml_typeE14E -> <14>
            size_t j = s.find('E', i + 2);
            if (j != std::string::npos) {
                std::string v; ++j;
                while (j < s.size() && std::isdigit((unsigned char) s[j])) v += s[j++];
                if (!v.empty()) last += "<" + v + ">";
            }
        }
        return last;
    }

private:
    static void ck(CUptiResult r, const char* what) {
        if (r != CUPTI_SUCCESS) {
            const char* e = nullptr;
            cuptiGetResultString(r, &e);
            std::fprintf(stderr, "CUPTI %s: %s\n", what, e ? e : "?");
            std::exit(1);
        }
    }
    static void CUPTIAPI buf_req(uint8_t** buf, size_t* size, size_t* max_records) {
        *size = 16u << 20;
        *buf = (uint8_t*) _aligned_malloc(*size, 8);
        *max_records = 0;
    }
    static void CUPTIAPI buf_done(CUcontext, uint32_t, uint8_t* buf, size_t, size_t valid) {
        KTimer& t = get();
        CUpti_Activity* r = nullptr;
        std::lock_guard<std::mutex> l(t.mu_);
        while (cuptiActivityGetNextRecord(buf, valid, &r) == CUPTI_SUCCESS) {
            if (r->kind == CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL || r->kind == CUPTI_ACTIVITY_KIND_KERNEL) {
                const auto* k = (const CUpti_ActivityKernel13*) r;
                t.recs_.push_back({short_name(k->name), k->end - k->start});
            }
        }
        _aligned_free(buf);
    }

    std::mutex mu_;
    std::vector<KernelRec> recs_;
};

}  // namespace ruby
