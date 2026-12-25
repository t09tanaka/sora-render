// Layer B: an independent reference path tracer, written from docs/RENDERING_CONTRACT.md
// and textbook formulas only. Naive on purpose: no NEE, no MIS, no BRDF importance
// sampling, no Russian roulette and no clamping.
#include "oracle.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <limits>
#include <thread>

namespace oracle {
namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kRayEpsilon = 1e-7;

// ---- Vector helpers ----

Triple operator+(const Triple& a, const Triple& b) { return {a[0] + b[0], a[1] + b[1], a[2] + b[2]}; }
Triple operator-(const Triple& a, const Triple& b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
Triple operator*(const Triple& a, const Triple& b) { return {a[0] * b[0], a[1] * b[1], a[2] * b[2]}; }
Triple operator*(const Triple& a, double s) { return {a[0] * s, a[1] * s, a[2] * s}; }
double dot(const Triple& a, const Triple& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
Triple cross(const Triple& a, const Triple& b) {
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}
Triple normalize(const Triple& a) { return a * (1.0 / std::sqrt(dot(a, a))); }
Triple lerp(const Triple& a, const Triple& b, double t) { return a * (1.0 - t) + b * t; }

// ---- Random numbers ----

// splitmix64 (Steele, Lea, Flood 2014): one independent stream per (seed, pixel, sample).
struct Rng {
    std::uint64_t state;
    static std::uint64_t mix(std::uint64_t z) {
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    Rng(std::uint64_t seed, std::uint64_t pixel, std::uint64_t sample)
        : state(mix(mix(mix(seed) + pixel) + sample)) {}
    double uniform() {  // [0, 1)
        state += 0x9e3779b97f4a7c15ULL;
        return static_cast<double>(mix(state) >> 11) * 0x1.0p-53;
    }
};

// ---- Bounding volume hierarchy (median split over bounds of both shutter ends) ----

struct Box {
    static constexpr double kInf = std::numeric_limits<double>::infinity();
    Triple lo{kInf, kInf, kInf};
    Triple hi{-kInf, -kInf, -kInf};
    void grow(const Triple& p) {
        for (int k = 0; k < 3; ++k) {
            lo[k] = std::min(lo[k], p[k]);
            hi[k] = std::max(hi[k], p[k]);
        }
    }
    // Slab test (PBRT). The far distance is padded so flat boxes are not missed by rounding.
    bool hit(const Triple& origin, const Triple& inverse, double t_max) const {
        double near = 0.0, far = t_max;
        for (int k = 0; k < 3; ++k) {
            double a = (lo[k] - origin[k]) * inverse[k];
            double b = (hi[k] - origin[k]) * inverse[k];
            if (a > b) std::swap(a, b);
            b += std::abs(b) * 1e-12 + 1e-12;
            // A NaN (origin on a slab, parallel ray) leaves the interval unchanged.
            if (a > near) near = a;
            if (b < far) far = b;
        }
        return near <= far;
    }
};

struct Hit {
    double distance = std::numeric_limits<double>::infinity();
    double b1 = 0, b2 = 0;
    int triangle = -1;
};

class Bvh {
public:
    explicit Bvh(const std::vector<Triangle>& triangles) : triangles_(triangles) {
        for (int i = 0; i < static_cast<int>(triangles.size()); ++i) order_.push_back(i);
        if (!order_.empty()) build(0, static_cast<int>(order_.size()));
    }

    Hit intersect(const Triple& origin, const Triple& direction, double time) const {
        Hit best;
        if (nodes_.empty()) return best;
        const Triple inverse{1.0 / direction[0], 1.0 / direction[1], 1.0 / direction[2]};
        int stack[64];
        int size = 0;
        stack[size++] = 0;
        while (size > 0) {
            const int index = stack[--size];
            const Node& node = nodes_[index];
            if (!node.box.hit(origin, inverse, best.distance)) continue;
            if (node.count > 0) {
                for (int i = node.first; i < node.first + node.count; ++i)
                    intersect_triangle(order_[i], origin, direction, time, best);
            } else {
                stack[size++] = index + 1;   // left child follows its parent
                stack[size++] = node.first;  // right child
            }
        }
        return best;
    }

private:
    struct Node {
        Box box;
        int first = 0;  // leaf: first entry of order_; inner: right child
        int count = 0;  // 0 for inner nodes
    };

    void build(int begin, int end) {
        const int index = static_cast<int>(nodes_.size());
        nodes_.emplace_back();
        Box box, centres;
        for (int i = begin; i < end; ++i) {
            const Triangle& tri = triangles_[order_[i]];
            for (int v = 0; v < 3; ++v) {
                box.grow(tri.position_open[v]);
                box.grow(tri.position_close[v]);
            }
            centres.grow(centroid(order_[i]));
        }
        nodes_[index].box = box;
        if (end - begin <= 4) {
            nodes_[index].first = begin;
            nodes_[index].count = end - begin;
            return;
        }
        const Triple extent = centres.hi - centres.lo;
        const int axis = static_cast<int>(std::max_element(extent.begin(), extent.end()) - extent.begin());
        const int middle = (begin + end) / 2;
        std::nth_element(order_.begin() + begin, order_.begin() + middle, order_.begin() + end,
                         [&](int a, int b) { return centroid(a)[axis] < centroid(b)[axis]; });
        build(begin, middle);
        nodes_[index].first = static_cast<int>(nodes_.size());
        build(middle, end);
    }

    Triple centroid(int i) const {
        const Triangle& tri = triangles_[i];
        Triple sum{0, 0, 0};
        for (int v = 0; v < 3; ++v) sum = sum + tri.position_open[v] + tri.position_close[v];
        return sum * (1.0 / 6.0);
    }

    // Möller & Trumbore 1997, two-sided.
    void intersect_triangle(int i, const Triple& origin, const Triple& direction, double time,
                            Hit& best) const {
        const Triangle& tri = triangles_[i];
        const Triple v0 = lerp(tri.position_open[0], tri.position_close[0], time);
        const Triple e1 = lerp(tri.position_open[1], tri.position_close[1], time) - v0;
        const Triple e2 = lerp(tri.position_open[2], tri.position_close[2], time) - v0;
        const Triple p = cross(direction, e2);
        const double det = dot(e1, p);
        if (det == 0.0) return;
        const Triple s = origin - v0;
        const double b1 = dot(s, p) / det;
        if (!(b1 >= 0.0 && b1 <= 1.0)) return;
        const Triple q = cross(s, e1);
        const double b2 = dot(direction, q) / det;
        if (!(b2 >= 0.0 && b1 + b2 <= 1.0)) return;
        const double distance = dot(e2, q) / det;
        if (distance > kRayEpsilon && distance < best.distance) best = {distance, b1, b2, i};
    }

    const std::vector<Triangle>& triangles_;
    std::vector<int> order_;
    std::vector<Node> nodes_;
};

// ---- BRDF ----

// Schlick 1994.
double schlick(double f0, double cosine) {
    const double m = 1.0 - std::clamp(cosine, 0.0, 1.0);
    return f0 + (1.0 - f0) * m * m * m * m * m;
}

double tan_squared(double cosine) { return std::max(0.0, 1.0 - cosine * cosine) / (cosine * cosine); }

// GGX distribution, Walter et al. 2007, eq. 33.
double ggx_d(double cos_h, double alpha) {
    if (cos_h <= 0.0) return 0.0;
    const double a2 = alpha * alpha;
    const double c2 = cos_h * cos_h;
    const double sum = a2 + tan_squared(cos_h);
    return a2 / (kPi * c2 * c2 * sum * sum);
}

// Smith Lambda for GGX, Heitz 2014, eq. 72.
double ggx_lambda(double cosine, double alpha) {
    return 0.5 * (std::sqrt(1.0 + alpha * alpha * tan_squared(cosine)) - 1.0);
}

// ---- Path tracing ----

struct Surface {
    Triple ng, ns;
};

// Contract section 1: two-sided shading frame.
Surface surface_at(const Triangle& tri, const Hit& hit, double time, const Triple& wo) {
    const Triple v0 = lerp(tri.position_open[0], tri.position_close[0], time);
    const Triple v1 = lerp(tri.position_open[1], tri.position_close[1], time);
    const Triple v2 = lerp(tri.position_open[2], tri.position_close[2], time);
    Triple ng = normalize(cross(v1 - v0, v2 - v0));
    Triple ns = ng;
    if (tri.has_vertex_normals) {
        const double weight[3] = {1.0 - hit.b1 - hit.b2, hit.b1, hit.b2};
        Triple sum{0, 0, 0};
        for (int v = 0; v < 3; ++v)
            sum = sum + lerp(tri.normal_open[v], tri.normal_close[v], time) * weight[v];
        if (dot(sum, sum) > 0.0) ns = normalize(sum);
    }
    if (dot(ng, wo) < 0.0) ng = ng * -1.0;
    if (dot(ns, ng) < 0.0) ns = ns * -1.0;
    if (dot(ns, wo) <= 0.0) ns = ng;
    return {ng, ns};
}

// Direction on the hemisphere around n: z = cos(theta) uniform (uniform solid angle) or
// sqrt-distributed (Malley's method), PBRT section 13.6.
Triple sample_hemisphere(const Triple& n, Sampling sampling, Rng& rng) {
    const double xi = rng.uniform();
    const double phi = 2.0 * kPi * rng.uniform();
    const double z = sampling == Sampling::UniformHemisphere ? xi : std::sqrt(1.0 - xi);
    const double r = std::sqrt(std::max(0.0, 1.0 - z * z));
    const Triple axis = std::abs(n[0]) < 0.5 ? Triple{1, 0, 0} : Triple{0, 1, 0};
    const Triple t = normalize(cross(axis, n));
    const Triple b = cross(n, t);
    return t * (r * std::cos(phi)) + b * (r * std::sin(phi)) + n * z;
}

Triple trace(const Scene& scene, const Bvh& bvh, const Settings& settings, Triple origin,
             Triple direction, double time, Rng& rng) {
    Triple radiance{0, 0, 0};
    Triple throughput{1, 1, 1};
    for (int bounce = 0;; ++bounce) {
        const Hit hit = bvh.intersect(origin, direction, time);
        if (hit.triangle < 0) return radiance + throughput * scene.environment;

        const Triangle& tri = scene.triangles[hit.triangle];
        const Material& material = scene.materials[tri.material];
        const Triple wo = direction * -1.0;

        // Emission is one-sided, decided by the unflipped geometric normal (section 2).
        const Triple v0 = lerp(tri.position_open[0], tri.position_close[0], time);
        const Triple v1 = lerp(tri.position_open[1], tri.position_close[1], time);
        const Triple v2 = lerp(tri.position_open[2], tri.position_close[2], time);
        if (dot(cross(v1 - v0, v2 - v0), wo) > 0.0) radiance = radiance + throughput * material.emission;
        if (bounce >= settings.max_bounces) return radiance;

        const Surface surface = surface_at(tri, hit, time, wo);
        const Triple wi = sample_hemisphere(surface.ns, settings.sampling, rng);
        const double cos_i = dot(surface.ns, wi);
        if (!(dot(surface.ng, wi) > 0.0 && cos_i > 0.0)) return radiance;

        // Monte Carlo weight f cos / pdf, with pdf = 1 / 2pi or cos / pi.
        const double weight = settings.sampling == Sampling::UniformHemisphere ? 2.0 * kPi * cos_i : kPi;
        throughput = throughput * evaluate_brdf(material, surface.ns, wo, wi) * weight;
        if (throughput[0] == 0.0 && throughput[1] == 0.0 && throughput[2] == 0.0) return radiance;

        origin = origin + direction * hit.distance;
        direction = wi;
    }
}

}  // namespace

Triple evaluate_brdf(const Material& material, const Triple& ns, const Triple& wo,
                     const Triple& wi) {
    const double cos_i = dot(ns, wi);
    const double cos_o = dot(ns, wo);
    if (!(cos_i > 0.0 && cos_o > 0.0)) return {0, 0, 0};

    const double alpha = std::max(material.roughness * material.roughness, 0.002);
    const Triple h = normalize(wo + wi);
    const double cos_d = dot(wo, h);
    const double ratio = (material.ior - 1.0) / (material.ior + 1.0);
    const double r0 = ratio * ratio;

    const double d = ggx_d(dot(ns, h), alpha);
    // Height-correlated Smith masking-shadowing, Heitz 2014, eq. 99.
    const double g2 = 1.0 / (1.0 + ggx_lambda(cos_o, alpha) + ggx_lambda(cos_i, alpha));
    const double diffuse_transmission = (1.0 - material.specular * schlick(r0, cos_i)) *
                                        (1.0 - material.specular * schlick(r0, cos_o));
    const double dielectric = material.specular * schlick(r0, cos_d);

    Triple f{};
    for (int k = 0; k < 3; ++k) {
        const double diffuse =
            (1.0 - material.metallic) * material.base_color[k] / kPi * diffuse_transmission;
        const double fresnel = (1.0 - material.metallic) * dielectric +
                               material.metallic * schlick(material.base_color[k], cos_d);
        // Microfacet reflection, Walter et al. 2007, eq. 20.
        f[k] = diffuse + d * g2 * fresnel / (4.0 * cos_i * cos_o);
    }
    return f;
}

std::vector<double> render(const Scene& scene, const Settings& settings) {
    const int width = std::max(settings.width, 0);
    const int height = std::max(settings.height, 0);
    const std::size_t pixels = static_cast<std::size_t>(width) * height;
    std::vector<double> image(pixels * 3, 0.0);
    if (pixels == 0 || settings.samples_per_pixel <= 0) return image;

    const Bvh bvh(scene.triangles);
    const Camera& camera = scene.camera;
    const Triple forward = normalize(camera.target - camera.position);
    const Triple right = normalize(cross(forward, camera.up));
    const Triple true_up = cross(right, forward);
    const double half_height = std::tan(camera.vfov_deg * kPi / 360.0);

    // Each pixel depends only on (seed, pixel, sample), so scheduling cannot change it.
    std::atomic<std::size_t> next{0};
    auto worker = [&] {
        for (std::size_t p = next++; p < pixels; p = next++) {
            const int x = static_cast<int>(p % width);
            const int y = static_cast<int>(p / width);
            Triple sum{0, 0, 0};
            for (int s = 0; s < settings.samples_per_pixel; ++s) {
                Rng rng(settings.seed, p, static_cast<std::uint64_t>(s));
                const double time = rng.uniform();
                const double jx = rng.uniform();
                const double jy = rng.uniform();
                const double u = (2.0 * (x + jx) / width - 1.0) * half_height * width / height;
                const double v = (1.0 - 2.0 * (y + jy) / height) * half_height;
                const Triple direction = normalize(forward + right * u + true_up * v);
                sum = sum + trace(scene, bvh, settings, camera.position, direction, time, rng);
            }
            for (int k = 0; k < 3; ++k) image[p * 3 + k] = sum[k] / settings.samples_per_pixel;
        }
    };

    unsigned count = settings.threads > 0 ? static_cast<unsigned>(settings.threads)
                                          : std::thread::hardware_concurrency();
    count = std::max(count, 1u);
    std::vector<std::thread> threads;
    for (unsigned i = 1; i < count; ++i) threads.emplace_back(worker);
    worker();
    for (std::thread& thread : threads) thread.join();
    return image;
}

}  // namespace oracle
