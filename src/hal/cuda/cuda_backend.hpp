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
    Buffer<LightNode> light_tree;  // with the next, empty until it is wanted
    Buffer<u32> light_trails;
    u32 light_count = 0;
    float brightest_light = 0;
    bool motion = false;

    UploadStats upload(const scene::Snapshot& snapshot);
    void sync_light_tree();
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
    unsigned long long light_mismatch;  // see RenderConfig::verify
    unsigned long long wanted;  // extra samples that the pixels of a fast frame ask for, times 256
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
    // Call this after the last allocation: those of a first frame are not a part of its GPU time.
    void start() { mark(Trace); }
    ~Timer() { for (auto e : events_) cudaEventDestroy(e); }
    void mark(Stage stage);
    void finish(RenderStats& stats, const RenderConfig& config);
private:
    void collect();
    std::vector<cudaEvent_t> events_;
    std::vector<Stage> stages_;
    double ms_[Stages]{};
};

// --- Records of the fast mode, see cuda_fast.cu ---------------------------------------------------

// The surface behind the centre of a pixel.
struct SeenSurface {
    float depth;   // along the view axis; zero where the ray left the scene
    u32 instance;  // with kSeenFromFront on the front side
    float time;    // at which it was hit, or kAnyTime if it stands still
    Vec3 position, geometric, shading;  // normals towards the viewer
};
// Where that surface was one frame ago.
struct Track {
    float x, y;    // film position in the previous frame
    float wanted;  // samples for this frame, the regular ones included
    u32 taps;      // which of the four pixels around (x, y) show the same surface, one bit each
};
// Result of one path. `arrived` is what came along the first scattered ray; the weights split it into both signals.
struct PathSlot {
    Vec3 diffuse, specular, specular_weight, arrived;
    float diffuse_weight, nearness;
};
struct PathName {
    u32 pixel;
    ChainSample sample;
};
struct PathRay {
    Vec3 origin, direction, throughput;
    float pdf;
    u32 slot;
};
struct SlotRange {
    u32 first, count;
};
// Two independent sums or means of one signal. Their difference measures the noise.
struct ChainPair {
    Vec3 a, b;
    float count_a, count_b;
};
struct PixelLight {
    ChainPair diffuse, specular;
    float near, near_weight;  // weighted sum of nearness() of what a reflection shows, and of the weights
};
struct Signal {
    Vec3 color;
    float split;  // half the difference of the chains' brightness
};
struct Signals {
    Signal diffuse, specular;
};
struct Noise {
    float diffuse, specular;
};
struct Needs {
    float samples;     // that the pixel could still use
    bool one_surface;  // is there only one in the 3 x 3 pixels around?
};
struct FastHistory {
    Buffer<SeenSurface> surfaces;
    Buffer<Reservoir> reservoirs;
    Buffer<PixelLight> light;
    Buffer<Signals> signals;
    Buffer<Needs> needs;
    std::size_t bytes() const {
        return surfaces.bytes() + reservoirs.bytes() + light.bytes() + signals.bytes() + needs.bytes();
    }
};
struct Fast {
    FastHistory current, previous;
    Buffer<Track> tracks;
    Buffer<PathSlot> slots;
    Buffer<PathName> names;
    Buffer<SlotRange> extra;
    Buffer<PathRay> rays[2];
    Buffer<ShadowRayItem> shadows;
    Buffer<PixelLight> sums;
    Buffer<Signals> scratch;
    Buffer<Noise> noise[2], samples;
    Buffer<Vec2> lobes;
    Buffer<u32> marks, edges, queues;
    // The sequence being rendered, and its latest frame.
    std::shared_ptr<const scene::SceneState> state;
    CameraBasis camera{};
    u32 width = 0, height = 0, bounces = 0, seed = 0, frame = 0, first_sample = 0, next_sample = 0, layers = 0;
    bool denoise = false;
    std::size_t bytes() const {
        return current.bytes() + previous.bytes() + tracks.bytes() + slots.bytes() + names.bytes() + extra.bytes() +
               rays[0].bytes() + rays[1].bytes() + shadows.bytes() + sums.bytes() + scratch.bytes() +
               noise[0].bytes() + noise[1].bytes() + samples.bytes() + lobes.bytes() + marks.bytes() + edges.bytes() +
               queues.bytes();
    }
};

struct FrameData {
    FrameParams params;
    World world;
    Counters* counts;
    Vec3* film;
};

struct Workspace {
    Buffer<RayItem> rays[2];
    Buffer<HitItem> hits;
    Buffer<ShadowRayItem> shadows;
    Buffer<Vec3> throughput, radiance;
    Buffer<float> time, pdf;
    Buffer<LightVertex> vertices;
    Buffer<u32> sizes;
    std::size_t bytes() const {
        return rays[0].bytes() + rays[1].bytes() + hits.bytes() + shadows.bytes() + throughput.bytes() +
               radiance.bytes() + time.bytes() + pdf.bytes() + vertices.bytes() + sizes.bytes();
    }
};

void trace_paths(FrameData f, const RenderConfig& config, Workspace& workspace, Timer& timer, RenderStats& stats);
void render_fast(FrameData f, const RenderConfig& config, const Geometry& geometry, Fast& fast, Timer& timer,
                 RenderStats& stats);

}  // namespace sora::hal::gpu
