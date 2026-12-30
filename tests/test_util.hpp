// Minimal test support: checks, replicate statistics and the bridge to the oracle.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

#include "core/builtin_scenes.hpp"
#include "hal/render_backend.hpp"
#include "io/io.hpp"
#include "oracle/oracle.hpp"

namespace test {

inline int failures = 0;

#define CHECK(condition)                                                          \
    do {                                                                          \
        if (!(condition)) {                                                       \
            ++test::failures;                                                     \
            std::printf("FAIL %s:%d: %s\n", __FILE_NAME__, __LINE__, #condition); \
        }                                                                         \
    } while (0)

inline int finish() {
    std::printf(failures ? "%d check(s) failed\n" : "all checks passed\n", failures);
    return failures ? 1 : 0;
}

template <class F>
bool throws(F&& f) {
    try {
        f();
    } catch (const std::exception&) {
        return true;
    }
    return false;
}

using Image = std::vector<double>;  // interleaved linear RGB

inline Image to_image(const sora::hal::RenderOutput& out) {
    Image image;
    image.reserve(out.linear.size() * 3);
    for (sora::Vec3 c : out.linear) image.insert(image.end(), {c.x, c.y, c.z});
    return image;
}

// Oracle input from a snapshot: a world-space triangle soup at shutter open and close.
inline oracle::Scene to_oracle(const sora::scene::SceneState& state) {
    const auto triple = [](sora::Vec3 v) { return oracle::Triple{v.x, v.y, v.z}; };
    oracle::Scene scene;
    for (const auto& slot : state.materials) {
        const sora::Material m = slot.value.value_or(sora::Material{});
        scene.materials.push_back(
            {triple(m.base_color), m.roughness, m.metallic, m.specular, m.ior, triple(m.emission)});
    }
    for (const auto& slot : state.instances) {
        if (!slot.value || !slot.value->visible) continue;
        const auto& in = *slot.value;
        const auto& mesh = *state.meshes[in.mesh.index].value->data;
        for (std::size_t i = 0; i < mesh.indices.size(); i += 3) {
            oracle::Triangle t;
            t.material = static_cast<int>(in.material.index);
            t.has_vertex_normals = !mesh.normals.empty();
            for (std::size_t k = 0; k < 3; ++k) {
                const auto v = mesh.indices[i + k];
                t.position_open[k] = triple(transform_point(in.transform.open, mesh.positions[v]));
                t.position_close[k] = triple(transform_point(in.transform.close, mesh.positions[v]));
                if (t.has_vertex_normals) {
                    t.normal_open[k] = triple(transform_normal(in.transform.open, mesh.normals[v]));
                    t.normal_close[k] = triple(transform_normal(in.transform.close, mesh.normals[v]));
                }
            }
            scene.triangles.push_back(t);
        }
    }
    const auto& c = state.camera;
    scene.camera = {triple(c.position), triple(c.target), triple(c.up), c.vfov_deg};
    scene.environment = triple(state.environment);
    return scene;
}

// Independent replicates of one estimator. Error bars come from the spread between replicates,
// which stays valid for stratified (Sobol) samples, unlike the spread between samples.
struct Replicates {
    std::vector<Image> images;
};

inline Replicates replicate(int count, const std::function<Image(int)>& render) {
    Replicates r;
    for (int i = 0; i < count; ++i) r.images.push_back(render(i));
    return r;
}

struct Estimate {
    double mean = 0, variance_of_mean = 0;
};

inline Estimate estimate(const Replicates& r, const std::function<double(const Image&)>& statistic) {
    std::vector<double> v;
    for (const auto& image : r.images) v.push_back(statistic(image));
    const double n = static_cast<double>(v.size());
    Estimate e;
    for (double x : v) e.mean += x / n;
    for (double x : v) e.variance_of_mean += (x - e.mean) * (x - e.mean) / (n * (n - 1));
    return e;
}

inline double z_score(const Estimate& a, const Estimate& b) {
    // Images are sums of FP32 numbers. Where a colour is always the same, only their rounding differs.
    if (std::abs(a.mean - b.mean) <= 1e-6 * std::max(std::abs(a.mean), std::abs(b.mean))) return 0.0;
    const double sigma = std::sqrt(a.variance_of_mean + b.variance_of_mean);
    if (sigma > 0) return (a.mean - b.mean) / sigma;
    return a.mean == b.mean ? 0.0 : INFINITY;
}

// Mean of `channel` (3: luminance) over the pixel rectangle [x0, x1) x [y0, y1).
inline std::function<double(const Image&)> region_mean(int width, int x0, int x1, int y0, int y1, int channel) {
    return [=](const Image& image) {
        double sum = 0;
        for (int y = y0; y < y1; ++y)
            for (int x = x0; x < x1; ++x) {
                const double* p = &image[static_cast<std::size_t>(y * width + x) * 3];
                sum += channel == 3 ? 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2] : p[channel];
            }
        return sum / ((x1 - x0) * (y1 - y0));
    };
}

// Signed difference picture: red where a > b, blue where a < b; full scale is the image mean.
inline void write_heatmap(const std::string& path, int width, int height, const Replicates& a, const Replicates& b) {
    const auto average = [](const Replicates& r, std::size_t i) {
        double s = 0;
        for (const auto& image : r.images) s += image[i * 3] + image[i * 3 + 1] + image[i * 3 + 2];
        return s / static_cast<double>(r.images.size());
    };
    const std::size_t n = static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
    double scale = 1e-12;
    for (std::size_t i = 0; i < n; ++i) scale += average(b, i) / static_cast<double>(n);
    std::vector<std::uint8_t> rgba(n * 4, 255);
    for (std::size_t i = 0; i < n; ++i) {
        const double d = std::clamp((average(a, i) - average(b, i)) / scale, -1.0, 1.0);
        rgba[i * 4] = static_cast<std::uint8_t>(255 * std::max(0.0, d));
        rgba[i * 4 + 1] = 0;
        rgba[i * 4 + 2] = static_cast<std::uint8_t>(255 * std::max(0.0, -d));
    }
    sora::io::write_png(path, static_cast<std::uint32_t>(width), static_cast<std::uint32_t>(height), rgba);
    std::printf("  wrote %s\n", path.c_str());
}

// Compares two estimators: |z| <= 3.5 for the image means (R, G, B, luminance), and a
// Bonferroni-widened bound for an 8 x 8 grid of tiles, which catches errors that cancel out.
inline void compare(const std::string& label, int width, int height, const Replicates& a, const Replicates& b) {
    const int before = failures;
    static const char* kNames[] = {"R", "G", "B", "luminance"};
    std::printf("%s\n", label.c_str());
    for (int c = 0; c < 4; ++c) {
        const auto statistic = region_mean(width, 0, width, 0, height, c);
        const Estimate ea = estimate(a, statistic), eb = estimate(b, statistic);
        const double z = z_score(ea, eb);
        std::printf("  %-9s %.6f vs %.6f  diff %+.3f%%  z %+.2f\n", kNames[c], ea.mean, eb.mean,
                    eb.mean > 0 ? 100 * (ea.mean / eb.mean - 1) : 0.0, z);
        CHECK(std::abs(z) <= 3.5);
    }
    constexpr int kGrid = 8;
    double worst = 0, sum2 = 0;
    for (int ty = 0; ty < kGrid; ++ty)
        for (int tx = 0; tx < kGrid; ++tx)
            for (int c = 0; c < 3; ++c) {
                const auto s = region_mean(width, tx * width / kGrid, (tx + 1) * width / kGrid, ty * height / kGrid,
                                           (ty + 1) * height / kGrid, c);
                const double z = z_score(estimate(a, s), estimate(b, s));
                worst = std::max(worst, std::abs(z));
                sum2 += z * z;
            }
    const double rms = std::sqrt(sum2 / (kGrid * kGrid * 3));
    std::printf("  tiles     max |z| %.2f  rms z %.2f\n", worst, rms);
    CHECK(worst <= 5.5);
    CHECK(rms <= 1.5);
    if (failures > before) write_heatmap("heatmap_" + std::to_string(before) + ".png", width, height, a, b);
}

inline Replicates replicate_backend(sora::hal::RenderBackend& backend, sora::hal::RenderConfig config, int count,
                                    std::uint32_t first_seed) {
    return replicate(count, [&](int i) {
        config.seed = first_seed + static_cast<std::uint32_t>(i);
        sora::hal::RenderOutput out;
        backend.render(config, out);
        CHECK(out.stats.nan_count == 0 && out.stats.inf_count == 0 && out.stats.time_mismatch_count == 0);
        return to_image(out);
    });
}

inline Replicates replicate_oracle(const oracle::Scene& scene, oracle::Settings settings, int count) {
    return replicate(count, [&](int i) {
        settings.seed = 1000 + static_cast<std::uint64_t>(i);
        return oracle::render(scene, settings);
    });
}

}  // namespace test
