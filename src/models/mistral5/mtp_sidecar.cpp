// src/models/mistral5/mtp_sidecar.cpp - external .mtp sidecar loader, validator, CPU reference forward pass, and GPU
// runner for blended MTP + EAGLE-3 speculative decoding on Mistral 5.
#include "models/mistral5/mtp_sidecar.hpp"

#include "basalt/core/device_take.hpp"
#include "basalt/kernels/bf16_gemv.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/row_norm.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/models/mistral5/kernels.hpp"
#include "basalt/platform/file.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <utility>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;

namespace {

size_t dtype_elem_bytes(uint32_t dtype) {
    switch (static_cast<SidecarDType>(dtype)) {
    case SidecarDType::Fp32: return 4;
    case SidecarDType::Bf16: return 2;
    case SidecarDType::Int32: return 4;
    default: return 0;
    }
}

const char* dtype_name(uint32_t dtype) {
    switch (static_cast<SidecarDType>(dtype)) {
    case SidecarDType::Fp32: return "FP32";
    case SidecarDType::Bf16: return "BF16";
    case SidecarDType::Int32: return "INT32";
    default: return "UNKNOWN";
    }
}

float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

bool read_exact(std::FILE* f, uint64_t offset, void* dst, uint64_t bytes, std::string& err, const std::string& what) {
    if (offset > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) ||
        platform::fseek64(f, static_cast<int64_t>(offset), SEEK_SET) != 0) {
        err = what + ": seek failed at offset " + std::to_string(offset);
        return false;
    }
    if (bytes > 0 && std::fread(dst, 1, static_cast<size_t>(bytes), f) != static_cast<size_t>(bytes)) {
        err = what + ": short read (" + std::to_string(bytes) + " bytes)";
        return false;
    }
    return true;
}

bool check_tensor(const MtpSidecarFile& f, const char* name, SidecarDType dtype, uint32_t ndim,
                  uint64_t d0, uint64_t d1, std::string& err) {
    const MtpSidecarTensor* t = f.find(name);
    if (!t) {
        err = f.path + ": missing required tensor '" + name + "'";
        return false;
    }
    if (t->dtype != static_cast<uint32_t>(dtype)) {
        err = f.path + ": tensor '" + name + "' has dtype " + dtype_name(t->dtype) + ", expected " +
              dtype_name(static_cast<uint32_t>(dtype));
        return false;
    }
    if (t->ndim != ndim || t->shape[0] != d0 || (ndim == 2 && t->shape[1] != d1)) {
        err = f.path + ": tensor '" + name + "' has incompatible shape";
        return false;
    }
    return true;
}

void rms_norm_cpu(const float* x, const float* w, int n, float eps, float* out) {
    double ss = 0.0;
    for (int i = 0; i < n; ++i) ss += static_cast<double>(x[i]) * static_cast<double>(x[i]);
    const double inv = 1.0 / std::sqrt(ss / static_cast<double>(n) + static_cast<double>(eps));
    for (int i = 0; i < n; ++i) out[i] = static_cast<float>(static_cast<double>(x[i]) * inv * static_cast<double>(w[i]));
}

void bf16_matvec_cpu(const uint16_t* w, int rows, int cols, const float* x, float* y) {
    for (int r = 0; r < rows; ++r) {
        double acc = 0.0;
        const uint16_t* row = w + static_cast<size_t>(r) * cols;
        for (int c = 0; c < cols; ++c) acc += static_cast<double>(bf16_to_f32(row[c])) * static_cast<double>(x[c]);
        y[r] = static_cast<float>(acc);
    }
}

}  // namespace

bool MtpSidecarFile::open(const std::string& file_path, std::string& err) {
    path = file_path;
    tensors.clear();
    file_bytes = 0;
    if (!platform::file_size(file_path, file_bytes)) {
        err = "cannot stat sidecar '" + file_path + "'";
        return false;
    }
    if (file_bytes < sizeof(MtpSidecarHeader)) {
        err = file_path + ": truncated .mtp sidecar header (" + std::to_string(file_bytes) + " bytes)";
        return false;
    }
    std::FILE* f = platform::open_file_utf8(file_path, "rb");
    if (!f) {
        err = "cannot open sidecar '" + file_path + "'";
        return false;
    }
    auto close_f = [&]() {
        if (f) {
            std::fclose(f);
            f = nullptr;
        }
    };
    if (!read_exact(f, 0, &header, sizeof(header), err, file_path)) {
        close_f();
        return false;
    }
    if (std::memcmp(header.magic, kSidecarMagic, 4) != 0) {
        close_f();
        err = file_path + ": invalid .mtp magic (expected 'CMTP')";
        return false;
    }
    if (header.version != kSidecarVersion) {
        close_f();
        err = file_path + ": unsupported .mtp version " + std::to_string(header.version) +
              " (expected " + std::to_string(kSidecarVersion) + ")";
        return false;
    }
    if (header.n_tensors == 0 || header.n_tensors > 256) {
        close_f();
        err = file_path + ": invalid tensor count " + std::to_string(header.n_tensors);
        return false;
    }
    const uint64_t dir_bytes = static_cast<uint64_t>(header.n_tensors) * sizeof(MtpSidecarTensor);
    if (sizeof(MtpSidecarHeader) + dir_bytes > file_bytes) {
        close_f();
        err = file_path + ": truncated .mtp tensor directory";
        return false;
    }
    std::vector<MtpSidecarTensor> dir(header.n_tensors);
    if (!read_exact(f, sizeof(MtpSidecarHeader), dir.data(), dir_bytes, err, file_path)) {
        close_f();
        return false;
    }
    close_f();

    for (const MtpSidecarTensor& t : dir) {
        const size_t name_len = strnlen(t.name, sizeof(t.name));
        if (name_len == 0 || name_len == sizeof(t.name)) {
            err = file_path + ": malformed tensor name in .mtp directory";
            return false;
        }
        const std::string name(t.name, name_len);
        const size_t elem = dtype_elem_bytes(t.dtype);
        if (elem == 0 || t.ndim < 1 || t.ndim > 2 || t.shape[0] == 0 || (t.ndim == 2 && t.shape[1] == 0)) {
            err = file_path + ": invalid dtype or shape for tensor '" + name + "'";
            return false;
        }
        const uint64_t d1 = t.ndim == 2 ? t.shape[1] : 1;
        if (t.shape[0] > std::numeric_limits<uint64_t>::max() / d1) {
            err = file_path + ": shape overflow for tensor '" + name + "'";
            return false;
        }
        const uint64_t nelem = t.shape[0] * d1;
        if (nelem > std::numeric_limits<uint64_t>::max() / elem || nelem * elem != t.bytes) {
            err = file_path + ": byte size mismatch for tensor '" + name + "'";
            return false;
        }
        if (t.offset < sizeof(MtpSidecarHeader) + dir_bytes || t.offset > file_bytes || t.bytes > file_bytes - t.offset) {
            err = file_path + ": tensor '" + name + "' extends past end of file";
            return false;
        }
        if (!tensors.emplace(name, t).second) {
            err = file_path + ": duplicate tensor '" + name + "'";
            return false;
        }
    }
    return true;
}

bool MtpSidecarFile::validate_for_model(int n_embd, int n_vocab, int n_blocks, std::string& err) const {
    if (header.n_embd != static_cast<uint32_t>(n_embd)) {
        err = path + ": n_embd mismatch (sidecar=" + std::to_string(header.n_embd) +
              ", model=" + std::to_string(n_embd) + ")";
        return false;
    }
    if (header.n_vocab != static_cast<uint32_t>(n_vocab)) {
        err = path + ": n_vocab mismatch (sidecar=" + std::to_string(header.n_vocab) +
              ", model=" + std::to_string(n_vocab) + ")";
        return false;
    }
    if (header.draft_vocab > header.n_vocab) {
        err = path + ": draft_vocab (" + std::to_string(header.draft_vocab) +
              ") exceeds n_vocab (" + std::to_string(header.n_vocab) + ")";
        return false;
    }
    if (header.n_ff == 0 || (header.n_ff % 16) != 0) {
        err = path + ": n_ff (" + std::to_string(header.n_ff) + ") must be a positive multiple of 16";
        return false;
    }
    if (header.n_taps < 1 || header.n_taps > kSidecarMaxTaps) {
        err = path + ": n_taps (" + std::to_string(header.n_taps) + ") must be in 1.." + std::to_string(kSidecarMaxTaps);
        return false;
    }
    if (header.max_depth < 1 || header.max_depth > kSidecarMaxDepth) {
        err = path + ": max_depth (" + std::to_string(header.max_depth) + ") must be in 1.." + std::to_string(kSidecarMaxDepth);
        return false;
    }
    if (!std::isfinite(header.rms_eps) || header.rms_eps <= 0.0f) {
        err = path + ": rms_eps must be finite and > 0";
        return false;
    }
    if (!std::isfinite(header.blend_alpha) || header.blend_alpha < 0.0f || header.blend_alpha > 1.0f) {
        err = path + ": blend_alpha must be in [0, 1]";
        return false;
    }
    for (uint32_t i = 0; i < header.n_taps; ++i) {
        if (header.tap_layers[i] < -1 || header.tap_layers[i] >= n_blocks) {
            err = path + ": tap_layers[" + std::to_string(i) + "]=" + std::to_string(header.tap_layers[i]) +
                  " out of range [-1, " + std::to_string(n_blocks - 1) + "]";
            return false;
        }
    }

    const uint64_t E = header.n_embd;
    const uint64_t F = header.n_ff;
    const uint64_t V = output_vocab();
    if (!check_tensor(*this, "eagle.fc", SidecarDType::Bf16, 2, E, header.n_taps * E, err) ||
        !check_tensor(*this, "eagle.enorm", SidecarDType::Fp32, 1, E, 0, err) ||
        !check_tensor(*this, "eagle.hnorm", SidecarDType::Fp32, 1, E, 0, err) ||
        !check_tensor(*this, "eagle.eh_proj", SidecarDType::Bf16, 2, E, 2 * E, err) ||
        !check_tensor(*this, "eagle.ffn_norm", SidecarDType::Fp32, 1, E, 0, err) ||
        !check_tensor(*this, "eagle.gate_proj", SidecarDType::Bf16, 2, F, E, err) ||
        !check_tensor(*this, "eagle.up_proj", SidecarDType::Bf16, 2, F, E, err) ||
        !check_tensor(*this, "eagle.down_proj", SidecarDType::Bf16, 2, E, F, err) ||
        !check_tensor(*this, "eagle.out_norm", SidecarDType::Fp32, 1, E, 0, err) ||
        !check_tensor(*this, "eagle.lm_head", SidecarDType::Bf16, 2, V, E, err))
        return false;
    if (header.draft_vocab > 0) {
        if (!check_tensor(*this, "eagle.draft_map", SidecarDType::Int32, 1, header.draft_vocab, 0, err)) return false;
    }
    return true;
}

const MtpSidecarTensor* MtpSidecarFile::find(const std::string& name) const {
    auto it = tensors.find(name);
    return it != tensors.end() ? &it->second : nullptr;
}

bool MtpSidecarFile::needs_block_taps() const {
    for (uint32_t i = 0; i < header.n_taps; ++i)
        if (header.tap_layers[i] >= 0) return true;
    return false;
}

uint64_t MtpSidecarFile::device_weight_bytes() const {
    uint64_t total = 0;
    for (const auto& [name, t] : tensors) total += (t.bytes + 255ull) & ~255ull;
    return total;
}

bool write_sidecar_file(const std::string& path, MtpSidecarHeader header,
                        const std::vector<MtpSidecarWriteTensor>& tensors, std::string& err) {
    std::memcpy(header.magic, kSidecarMagic, 4);
    header.version = kSidecarVersion;
    header.n_tensors = static_cast<uint32_t>(tensors.size());
    std::FILE* f = platform::open_file_utf8(path, "wb");
    if (!f) {
        err = "cannot create sidecar '" + path + "'";
        return false;
    }
    std::vector<MtpSidecarTensor> dir(tensors.size());
    uint64_t off = sizeof(MtpSidecarHeader) + static_cast<uint64_t>(tensors.size()) * sizeof(MtpSidecarTensor);
    auto align64 = [](uint64_t v) { return (v + 63ull) & ~63ull; };
    for (size_t i = 0; i < tensors.size(); ++i) {
        const auto& src = tensors[i];
        if (src.name.empty() || src.name.size() >= sizeof(dir[i].name)) {
            std::fclose(f);
            err = "invalid tensor name '" + src.name + "'";
            return false;
        }
        off = align64(off);
        std::strncpy(dir[i].name, src.name.c_str(), sizeof(dir[i].name) - 1);
        dir[i].dtype = static_cast<uint32_t>(src.dtype);
        dir[i].ndim = src.ndim;
        dir[i].shape[0] = src.shape[0];
        dir[i].shape[1] = src.shape[1];
        dir[i].offset = off;
        dir[i].bytes = src.bytes;
        off += src.bytes;
    }
    bool ok = std::fwrite(&header, sizeof(header), 1, f) == 1 &&
              (dir.empty() || std::fwrite(dir.data(), sizeof(MtpSidecarTensor), dir.size(), f) == dir.size());
    uint64_t cur = sizeof(MtpSidecarHeader) + static_cast<uint64_t>(dir.size()) * sizeof(MtpSidecarTensor);
    static constexpr uint8_t kZeros[64] = {};
    for (size_t i = 0; ok && i < tensors.size(); ++i) {
        if (dir[i].offset > cur) {
            const size_t pad = static_cast<size_t>(dir[i].offset - cur);
            ok = std::fwrite(kZeros, 1, pad, f) == pad;
            cur = dir[i].offset;
        }
        if (ok && tensors[i].bytes > 0) {
            ok = std::fwrite(tensors[i].data, 1, static_cast<size_t>(tensors[i].bytes), f) ==
                 static_cast<size_t>(tensors[i].bytes);
            cur += tensors[i].bytes;
        }
    }
    std::fclose(f);
    if (!ok) err = "failed writing sidecar '" + path + "'";
    return ok;
}

bool MtpSidecarHost::load(const std::string& path, int n_embd, int n_vocab, int n_blocks, std::string& err) {
    if (!file.open(path, err) || !file.validate_for_model(n_embd, n_vocab, n_blocks, err)) return false;
    std::FILE* f = platform::open_file_utf8(path, "rb");
    if (!f) {
        err = "cannot open sidecar '" + path + "'";
        return false;
    }
    auto read_vec = [&](const char* name, auto& vec) -> bool {
        const MtpSidecarTensor* t = file.find(name);
        if (!t) return false;
        vec.resize(static_cast<size_t>(t->bytes / sizeof(vec[0])));
        return read_exact(f, t->offset, vec.data(), t->bytes, err, path);
    };
    const bool ok = read_vec("eagle.fc", fc) && read_vec("eagle.enorm", enorm) && read_vec("eagle.hnorm", hnorm) &&
                    read_vec("eagle.eh_proj", eh_proj) && read_vec("eagle.ffn_norm", ffn_norm) &&
                    read_vec("eagle.gate_proj", gate_proj) && read_vec("eagle.up_proj", up_proj) &&
                    read_vec("eagle.down_proj", down_proj) && read_vec("eagle.out_norm", out_norm) &&
                    read_vec("eagle.lm_head", lm_head) &&
                    (file.header.draft_vocab == 0 || read_vec("eagle.draft_map", draft_map));
    std::fclose(f);
    if (!ok) return false;
    for (int32_t id : draft_map) {
        if (id < 0 || id >= n_vocab) {
            err = path + ": eagle.draft_map contains out-of-range token id " + std::to_string(id);
            return false;
        }
    }
    return true;
}

void MtpSidecarHost::forward_step(int step, const float* h_taps, const float* h_prev, const float* tok_embd,
                                  const float* mtp_logits, float blend_alpha,
                                  std::vector<float>& h_next, std::vector<float>& logits,
                                  int32_t& pick_token, float& confidence) const {
    const int E = static_cast<int>(file.header.n_embd);
    const int F = static_cast<int>(file.header.n_ff);
    const int V = file.output_vocab();
    const float eps = file.header.rms_eps;

    std::vector<float> h_in(static_cast<size_t>(E));
    if (step == 0) {
        bf16_matvec_cpu(fc.data(), E, static_cast<int>(file.header.n_taps) * E, h_taps, h_in.data());
    } else {
        std::copy(h_prev, h_prev + E, h_in.data());
    }

    std::vector<float> cat(static_cast<size_t>(2 * E));
    rms_norm_cpu(tok_embd, enorm.data(), E, eps, cat.data());
    rms_norm_cpu(h_in.data(), hnorm.data(), E, eps, cat.data() + E);

    std::vector<float> x(static_cast<size_t>(E));
    bf16_matvec_cpu(eh_proj.data(), E, 2 * E, cat.data(), x.data());

    std::vector<float> xn(static_cast<size_t>(E));
    rms_norm_cpu(x.data(), ffn_norm.data(), E, eps, xn.data());

    std::vector<float> gate(static_cast<size_t>(F)), up(static_cast<size_t>(F));
    bf16_matvec_cpu(gate_proj.data(), F, E, xn.data(), gate.data());
    bf16_matvec_cpu(up_proj.data(), F, E, xn.data(), up.data());
    for (int i = 0; i < F; ++i) {
        const double g = gate[static_cast<size_t>(i)];
        const double silu = g / (1.0 + std::exp(-g));
        gate[static_cast<size_t>(i)] = static_cast<float>(silu * static_cast<double>(up[static_cast<size_t>(i)]));
    }

    std::vector<float> ffn_out(static_cast<size_t>(E));
    bf16_matvec_cpu(down_proj.data(), E, F, gate.data(), ffn_out.data());

    h_next.resize(static_cast<size_t>(E));
    for (int i = 0; i < E; ++i) h_next[static_cast<size_t>(i)] = x[static_cast<size_t>(i)] + ffn_out[static_cast<size_t>(i)];

    std::vector<float> h_out(static_cast<size_t>(E));
    rms_norm_cpu(h_next.data(), out_norm.data(), E, eps, h_out.data());

    logits.resize(static_cast<size_t>(V));
    bf16_matvec_cpu(lm_head.data(), V, E, h_out.data(), logits.data());

    if (mtp_logits != nullptr && blend_alpha < 1.0f) {
        const float w_mtp = 1.0f - blend_alpha;
        for (int i = 0; i < V; ++i)
            logits[static_cast<size_t>(i)] = w_mtp * mtp_logits[i] + blend_alpha * logits[static_cast<size_t>(i)];
    }

    int best = 0;
    float best_v = logits[0];
    for (int i = 1; i < V; ++i) {
        if (logits[static_cast<size_t>(i)] > best_v) {
            best_v = logits[static_cast<size_t>(i)];
            best = i;
        }
    }
    double sum_exp = 0.0;
    for (int i = 0; i < V; ++i) sum_exp += std::exp(static_cast<double>(logits[static_cast<size_t>(i)] - best_v));
    confidence = static_cast<float>(1.0 / sum_exp);
    pick_token = draft_map.empty() ? best : draft_map[static_cast<size_t>(best)];
}

MtpSidecarScratch::~MtpSidecarScratch() {
    for (void* p : bufs) (void) cudaFree(p);
}

uint64_t MtpSidecarScratch::device_bytes(const MtpSidecarHeader& hdr) {
    const uint64_t E = hdr.n_embd;
    const uint64_t F = hdr.n_ff;
    const uint64_t V = hdr.draft_vocab > 0 ? hdr.draft_vocab : hdr.n_vocab;
    const uint64_t lp_scr = bk::row_logprobs_scratch_floats(1, static_cast<int>(V));
    auto aligned = [](uint64_t b) { return (std::max<uint64_t>(b, 16) + 255ull) & ~255ull; };
    return aligned(E * 4) * 7 + aligned(2 * E * 4) + aligned(F * 4) * 2 + aligned(V * 4) * 2 +
           aligned(lp_scr * 4) + aligned(sizeof(int32_t));
}

bool MtpSidecarScratch::init(const MtpSidecarHeader& hdr, std::string& err) {
    const size_t E = hdr.n_embd;
    const size_t F = hdr.n_ff;
    const size_t V = hdr.draft_vocab > 0 ? hdr.draft_vocab : hdr.n_vocab;
    bool ok = true;
    auto fbuf = [&](size_t n) { return static_cast<float*>(core::device_take(bufs, n * sizeof(float), ok)); };
    d_emb = fbuf(E);
    d_hfused = fbuf(E);
    d_cat = fbuf(2 * E);
    d_x = fbuf(E);
    d_xn = fbuf(E);
    d_gate = fbuf(F);
    d_up = fbuf(F);
    d_ffn = fbuf(E);
    d_hnext = fbuf(E);
    d_hout = fbuf(E);
    d_logits = fbuf(V);
    d_blend = fbuf(V);
    d_lp_scr = fbuf(bk::row_logprobs_scratch_floats(1, static_cast<int>(V)));
    d_raw_pick = static_cast<int32_t*>(core::device_take(bufs, sizeof(int32_t), ok));
    if (!ok) {
        for (void* p : bufs) (void) cudaFree(p);
        bufs.clear();
        err = "out of device memory for .mtp sidecar per-session scratch";
        return false;
    }
    return true;
}

MtpSidecarDevice::~MtpSidecarDevice() {
    for (void* p : bufs_) (void) cudaFree(p);
}

void* MtpSidecarDevice::alloc_dev(size_t bytes, bool& ok) {
    void* p = core::device_take(bufs_, bytes, ok);
    if (p) vram_bytes_ += bytes;
    return p;
}

bool MtpSidecarDevice::load(const std::string& path, int n_embd, int n_vocab, int n_blocks,
                            float blend_override, std::string& err) {
    MtpSidecarHost host;
    if (!host.load(path, n_embd, n_vocab, n_blocks, err)) return false;
    file_ = std::move(host.file);
    draft_map_host_ = host.draft_map;
    blend_alpha_ = blend_override >= 0.0f ? blend_override : file_.header.blend_alpha;
    vram_bytes_ = 0;

    bool ok = true;
    auto upload = [&](const auto& vec) -> const typename std::decay_t<decltype(vec)>::value_type* {
        using T = typename std::decay_t<decltype(vec)>::value_type;
        if (vec.empty()) return nullptr;
        const size_t bytes = vec.size() * sizeof(T);
        void* p = alloc_dev(bytes, ok);
        if (!ok || !p) return nullptr;
        if (cudaMemcpy(p, vec.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            ok = false;
            return nullptr;
        }
        return static_cast<const T*>(p);
    };

    d_fc_ = upload(host.fc);
    d_enorm_ = upload(host.enorm);
    d_hnorm_ = upload(host.hnorm);
    d_eh_proj_ = upload(host.eh_proj);
    d_ffn_norm_ = upload(host.ffn_norm);
    d_gate_proj_ = upload(host.gate_proj);
    d_up_proj_ = upload(host.up_proj);
    d_down_proj_ = upload(host.down_proj);
    d_out_norm_ = upload(host.out_norm);
    d_lm_head_ = upload(host.lm_head);
    d_draft_map_ = upload(host.draft_map);

    if (!ok) {
        for (void* p : bufs_) (void) cudaFree(p);
        bufs_.clear();
        vram_bytes_ = 0;
        err = path + ": failed allocating or uploading .mtp sidecar to GPU";
        return false;
    }
    return true;
}

void MtpSidecarDevice::step_gpu(int step, const uint16_t* embd_table, const int32_t* tok_dev, const float* h_taps,
                                const float* mtp_logits, float alpha, MtpSidecarScratch& scratch,
                                int32_t* pick_out, float* lp_out, void* stream) const {
    const int E = static_cast<int>(file_.header.n_embd);
    const int F = static_cast<int>(file_.header.n_ff);
    const int V = file_.output_vocab();
    const float eps = file_.header.rms_eps;
    auto st = static_cast<cudaStream_t>(stream);

    const float* h_in = scratch.d_hnext;
    if (step == 0) {
        const int in_dim = static_cast<int>(file_.header.n_taps) * E;
        bk::bf16_gemv_fp32_mmvf_multi(h_taps, in_dim, d_fc_, scratch.d_hfused, E, in_dim, E, 1, st);
        h_in = scratch.d_hfused;
    }

    embed_rows(embd_table, tok_dev, 1, E, scratch.d_emb, stream);
    mtp_concat(scratch.d_emb, h_in, d_enorm_, d_hnorm_, eps, 1, E, scratch.d_cat, stream);
    bk::bf16_gemv_fp32_mmvf_multi(scratch.d_cat, 2 * E, d_eh_proj_, scratch.d_x, E, 2 * E, E, 1, st);
    bk::rms_norm_rows(scratch.d_x, d_ffn_norm_, 1, E, eps, scratch.d_xn, st);
    bk::bf16_gemv_fp32_mmvf_multi(scratch.d_xn, E, d_gate_proj_, scratch.d_gate, F, E, F, 1, st);
    bk::bf16_gemv_fp32_mmvf_multi(scratch.d_xn, E, d_up_proj_, scratch.d_up, F, E, F, 1, st);
    swiglu_mul(scratch.d_gate, scratch.d_up, F, stream);
    bk::bf16_gemv_fp32_mmvf_multi(scratch.d_gate, F, d_down_proj_, scratch.d_ffn, E, F, E, 1, st);
    add(scratch.d_x, scratch.d_ffn, scratch.d_hnext, E, stream);
    bk::rms_norm_rows(scratch.d_hnext, d_out_norm_, 1, E, eps, scratch.d_hout, st);
    bk::bf16_gemv_fp32_mmvf_multi(scratch.d_hout, E, d_lm_head_, scratch.d_logits, V, E, V, 1, st);

    const float* final_logits = scratch.d_logits;
    if (mtp_logits != nullptr && alpha < 1.0f) {
        blend_logits(mtp_logits, scratch.d_logits, alpha, V, scratch.d_blend, stream);
        final_logits = scratch.d_blend;
    }

    bk::SamplerParams greedy;
    greedy.greedy = true;
    greedy.temperature = 0.0f;
    int32_t* raw = d_draft_map_ ? scratch.d_raw_pick : pick_out;
    bk::sample_tokens(final_logits, 1, V, nullptr, 0, greedy, raw, st);
    bk::row_logprobs(final_logits, 1, V, raw, 0, lp_out, scratch.d_lp_scr, st);
    if (d_draft_map_) map_token_id(d_draft_map_, static_cast<int>(draft_map_host_.size()), raw, pick_out, stream);
}

}  // namespace basalt::models::mistral5
