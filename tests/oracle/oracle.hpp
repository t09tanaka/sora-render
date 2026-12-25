// Layer B: an independent reference path tracer.
//
// This directory must never include anything from the engine. It is written from
// docs/RENDERING_CONTRACT.md and textbook formulas only, in double precision, so that a
// mistake in the engine's shared maths cannot also be present here.
#pragma once

#include <array>
#include <cstdint>
#include <vector>

namespace oracle {

using Triple = std::array<double, 3>;

struct Material {
    Triple base_color{0.8, 0.8, 0.8};
    double roughness = 0.5;
    double metallic = 0.0;
    double specular = 1.0;
    double ior = 1.5;
    Triple emission{0.0, 0.0, 0.0};
};

// World-space triangle at shutter time 0 and 1. Positions (and vertex normals, which are
// normalised after interpolation) vary linearly in between.
struct Triangle {
    std::array<Triple, 3> position_open;
    std::array<Triple, 3> position_close;
    std::array<Triple, 3> normal_open{};
    std::array<Triple, 3> normal_close{};
    bool has_vertex_normals = false;
    int material = 0;
};

struct Camera {
    Triple position{0, 0, 5};
    Triple target{0, 0, 0};
    Triple up{0, 1, 0};
    double vfov_deg = 40.0;
};

struct Scene {
    std::vector<Material> materials;
    std::vector<Triangle> triangles;
    Camera camera;
    Triple environment{0, 0, 0};
};

enum class Sampling { UniformHemisphere, CosineHemisphere };

struct Settings {
    int width = 64;
    int height = 64;
    int samples_per_pixel = 16;
    int max_bounces = 8;
    std::uint64_t seed = 1;
    Sampling sampling = Sampling::CosineHemisphere;
    int threads = 0;  // 0: hardware concurrency
};

// Linear RGB, row-major from the top-left pixel: width * height * 3 values.
std::vector<double> render(const Scene& scene, const Settings& settings);

// f(wo, wi) for unit directions around the shading normal ns; exposed for direct
// comparison with the engine's BRDF.
Triple evaluate_brdf(const Material& material, const Triple& ns, const Triple& wo,
                     const Triple& wi);

}  // namespace oracle
