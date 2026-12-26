#pragma once

#include <cuda_runtime.h>
#include <chrono>
#include <utility>

#include "hal/cuda/cuda_bvh.hpp"
#include "hal/render_backend.hpp"
#include "sora/shared/restir.h"

namespace sora::hal::gpu {

inline void check(cudaError_t result) {
    if (result != cudaSuccess) throw std::runtime_error(std::string("CUDA: ") + cudaGetErrorString(result));
}

template<class T>
class Buffer {
public:
    Buffer() = default;
    Buffer(Buffer&& other) noexcept : data_(std::exchange(other.data_, nullptr)),
                                     capacity_(std::exchange(other.capacity_, 0)) {}
    Buffer& operator=(Buffer&& other) noexcept {
        std::swap(data_, other.data_);
        std::swap(capacity_, other.capacity_);
        return *this;
    }
    ~Buffer() { if (data_) cudaFree(data_); }
    T* get() const { return data_; }
    std::size_t bytes() const { return capacity_ * sizeof(T); }
    T* reserve(std::size_t n) {
        if (capacity_ < n) {
            if (data_) check(cudaFree(std::exchange(data_, nullptr)));
            capacity_ = 0;
            check(cudaMalloc(reinterpret_cast<void**>(&data_), n * sizeof(T)));
            capacity_ = n;
        }
        return data_;
    }
    void upload(const std::vector<T>& src) {
        if (src.empty()) *this = {};
        else check(cudaMemcpy(reserve(src.size()), src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
    void read(T* dst, std::size_t n) const {
        check(cudaMemcpy(dst, data_, n * sizeof(T), cudaMemcpyDeviceToHost));
    }
private:
    T* data_ = nullptr;
    std::size_t capacity_ = 0;
};

struct MeshStorage {
    std::uint64_t topology = 0, points = 0;
    Buffer<Node> nodes;
    Buffer<Vec3> positions, normals;
    Buffer<u32> indices;
};

struct Geometry {
    std::shared_ptr<const scene::SceneState> state;
    std::vector<MeshStorage> storage;
    Buffer<Node> nodes;
    Buffer<MeshView> meshes;
    Buffer<scene::DrawInstance> instances;
    Buffer<Material> materials;
    Buffer<LightItem> lights;
    u32 light_count = 0;
    bool motion = false;

    UploadStats upload(const scene::Snapshot& snapshot);
    std::size_t bytes() const;
    World world() const { return {nodes.get(), meshes.get(), instances.get(), materials.get(), lights.get()}; }
};

struct Triangle {
    Vec3 a, b, c;
    SORA_HD Vec3 at(float u, float v) const { return a * (1 - u - v) + b * u + c * v; }
    SORA_HD Vec3 normal() const { return cross(b - a, c - a); }
};

SORA_HD Triangle triangle(World w, u32 instance, u32 primitive, float time) {
    const auto& in = w.instances[instance];
    const auto mesh = w.meshes[in.mesh];
    const u32* ids = mesh.indices + primitive * 3;
    const Affine m = lerp(in.transform.open, in.transform.close, time);
    return {transform_point(m, mesh.positions[ids[0]]), transform_point(m, mesh.positions[ids[1]]),
            transform_point(m, mesh.positions[ids[2]])};
}

SORA_HD LightTriangle light_at(World w, u32 id, float time) {
    const auto l = w.lights[id];
    const auto t = triangle(w, l.instance, l.primitive, time);
    return light_triangle(t.a, t.b - t.a, t.c - t.a, w.materials[w.instances[l.instance].material].emission,
                          l.pick_pdf);
}

struct Surface {
    Vec3 position;
    SurfaceNormals normals;
    float double_area;
};

SORA_HD Surface surface(World w, HitItem h, Vec3 wo, float time) {
    const auto& in = w.instances[h.instance];
    const auto mesh = w.meshes[in.mesh];
    const Triangle tri = triangle(w, h.instance, h.primitive, time);
    const Vec3 normal = tri.normal();
    const float area = length(normal);
    const Vec3 ng = normal / area;
    Vec3 ns = ng;
    if (mesh.normals) {
        const u32* ids = mesh.indices + 3 * h.primitive;
        const Triangle normals{mesh.normals[ids[0]], mesh.normals[ids[1]], mesh.normals[ids[2]]};
        const Affine m = lerp(in.transform.open, in.transform.close, time);
        ns = normalize(transform_normal(m, normals.at(h.b1, h.b2)));
    }
    return {tri.at(h.b1, h.b2), orient_normals(ng, ns, wo), area};
}

struct Counters {
    unsigned long long paths, shadows, nan, inf, mismatch, samples;
};

__device__ inline bool valid(Vec3 c, Counters* counts) {
    if (is_nan_bits(c.x) || is_nan_bits(c.y) || is_nan_bits(c.z)) atomicAdd(&counts->nan, 1ull);
    else if (is_inf_bits(c.x) || is_inf_bits(c.y) || is_inf_bits(c.z)) atomicAdd(&counts->inf, 1ull);
    else return true;
    return false;
}

constexpr u32 threads = 128;
inline u32 blocks(u32 n) { return (n + threads - 1) / threads; }
__device__ inline u32 index() { return blockIdx.x * blockDim.x + threadIdx.x; }

enum Stage { Raygen, Trace, Shade, Shadow, Accumulate, Primary, Resample, Temporal, Atrous, Coverage, Post, Stages };

// Adjacent events delimit intervals on the default stream. Read in batches,
// so profiling never requires a host round trip between bounces.
class Timer {
public:
    Timer() { mark(Trace); }
    ~Timer() { for (auto e : events_) cudaEventDestroy(e); }
    void mark(Stage stage);
    void finish(RenderStats& stats, const RenderConfig& config);
private:
    void collect();
    std::vector<cudaEvent_t> events_;
    std::vector<Stage> stages_;
    double ms_[Stages]{};
};

struct PrimaryHit {
    HitItem hit;
    float time;
    Vec3 position, normal;
    bool front;
    u32 samples;
};
struct History {
    Buffer<PrimaryHit> primary;
    Buffer<Reservoir> reservoirs;
    Buffer<Vec3> color;
    Buffer<float> count;
    Buffer<u32> extra;
    std::size_t bytes() const {
        return primary.bytes() + reservoirs.bytes() + color.bytes() + count.bytes() + extra.bytes();
    }
};
struct Fast {
    History current, previous;
    Buffer<Vec3> scratch;
    CameraBasis camera{};
    std::shared_ptr<const scene::SceneState> state;
    u32 width = 0, height = 0, bounces = 0;
    bool denoise = false, restir = false;
    std::size_t bytes() const { return current.bytes() + previous.bytes() + scratch.bytes(); }
};

struct FrameData {
    FrameParams params;
    World world;
    Counters* counts;
    Vec3* film;
    PrimaryHit* primary;
    Reservoir* reservoirs;
};

struct Workspace {
    Buffer<RayItem> rays[2];
    Buffer<HitItem> hits;
    Buffer<ShadowRayItem> shadows;
    Buffer<Vec3> throughput, radiance;
    Buffer<float> time, pdf;
    Buffer<u32> sizes;
    std::size_t bytes() const {
        return rays[0].bytes() + rays[1].bytes() + hits.bytes() + shadows.bytes() + throughput.bytes() +
               radiance.bytes() + time.bytes() + pdf.bytes() + sizes.bytes();
    }
};

void trace_paths(FrameData f, const RenderConfig& config, Workspace& workspace, Timer& timer, RenderStats& stats);
void render_fast(FrameData f, const RenderConfig& config, const Geometry& geometry, Workspace& workspace,
                 Fast& fast, Timer& timer, RenderStats& stats);

}  // namespace sora::hal::gpu
