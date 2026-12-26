// Arithmetic behind the denoiser of the fast mode, on the CPU: packed surfaces, the motion of reflections, the
// noise that is left after filtering, and the exact area of a light's outline inside a pixel. Everything is
// compared with an independent calculation in double precision.
#include <random>

#include "sora/shared/coverage.h"
#include "sora/shared/filter.h"
#include "test_util.hpp"

using namespace sora;

namespace {

std::mt19937 rng(12);
float uniform() { return static_cast<float>(rng() >> 8) * 0x1p-24f; }
float between(float a, float b) { return a + (b - a) * uniform(); }
Vec3 direction() {
    const float z = 2 * uniform() - 1, phi = 2 * kPi * uniform(), r = f_sqrt(1 - z * z);
    return vec3(r * std::cos(phi), r * std::sin(phi), z);
}

void packed_surfaces() {
    double worst = 0, worst_short = 0;
    for (int i = 0; i < 100000; ++i) {
        const float side = i % 2 == 0 ? 1.0f : -1.0f;
        const Vec3 n = i >= 6 ? direction() : i < 2 ? vec3(side, 0, 0) : i < 4 ? vec3(0, side, 0) : vec3(0, 0, side);
        const u32 packed = pack_normal(n);
        worst = std::max<double>(worst, length(unpack_normal(packed) - n));
        const u32 surface = pack_surface(packed, static_cast<u32>(i), static_cast<u32>(i) & 1u);
        worst_short = std::max<double>(worst_short, length(surface_normal(surface) - n));
    }
    std::printf("packed normals: worst error %.1e rad, %.1e in guides\n", worst, worst_short);
    CHECK(worst < 1e-4 && worst_short < 2.5e-3);

    const u32 a = pack_normal(vec3(0, 1, 0)), b = pack_normal(vec3(1, 0, 0));
    CHECK(same_instance(pack_surface(a, 7, 1), pack_surface(b, 7, 1)));
    CHECK(!same_instance(pack_surface(a, 7, 1), pack_surface(a, 7, 0)));
    for (u32 other = 1; other < 512; ++other)
        CHECK(!same_instance(pack_surface(a, 7, 1), pack_surface(a, 7 + other, 1)));

    const u32 packed = pack_unorm16x2(0.25f, 2.0f);
    CHECK(std::abs(unpack_unorm16(packed) - 0.25f) < 1e-5f && unpack_unorm16(packed >> 16) == 1.0f);
}

// --- Reflections ----------------------------------------------------------------------------------

struct Double3 {
    double x, y, z;
};
Double3 operator+(Double3 a, Double3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
Double3 operator-(Double3 a, Double3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
Double3 operator*(Double3 a, double s) { return {a.x * s, a.y * s, a.z * s}; }
double dot(Double3 a, Double3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
double length(Double3 a) { return std::sqrt(dot(a, a)); }
Double3 unit(Double3 a) { return a * (1 / length(a)); }

// The point near the origin of a mirror with the normal (0, 0, 1) and the given curvature in which `eye` sees
// `object`: there the normal halves the angle between the two. Found by Newton's method.
Double3 reflection_point(double curvature, Double3 eye, Double3 object) {
    const auto at = [&](double u, double v) {
        if (curvature == 0) return Double3{u, v, 0};
        const double r = 1 / curvature;
        return unit({u * curvature, v * curvature, 1}) * r - Double3{0, 0, r};
    };
    const auto error = [&](double u, double v) {
        const Double3 p = at(u, v), n = curvature == 0 ? Double3{0, 0, 1} : unit({u * curvature, v * curvature, 1});
        const Double3 half = unit(eye - p) + unit(object - p), off = half - n * dot(half, n);
        return std::array<double, 2>{off.x, off.y};
    };
    double u = 0, v = 0;
    for (int i = 0; i < 30; ++i) {
        const double h = 1e-6;
        const auto f = error(u, v), fu = error(u + h, v), fv = error(u, v + h);
        const double a = (fu[0] - f[0]) / h, b = (fv[0] - f[0]) / h, c = (fu[1] - f[1]) / h, d = (fv[1] - f[1]) / h;
        const double determinant = a * d - b * c;
        u -= (d * f[0] - b * f[1]) / determinant;
        v -= (a * f[1] - c * f[0]) / determinant;
    }
    return at(u, v);
}

// Where a moving eye finds a reflection again, for flat, convex and concave mirrors, along the plane of
// incidence and across it.
void reflections_move_as_in_a_mirror() {
    double worst = 0;
    int cases = 0;
    for (double curvature : {0.0, 0.5, 4.0, -0.05})
        for (double angle : {0.0, 0.5, 1.2})
            for (double object_distance : {0.3, 2.0, 50.0})
                for (double turn : {0.0, 0.7, 1.5707963}) {
                    const double view = 3, step = 1e-4 * view;
                    const Double3 to_eye = {std::sin(angle), 0, std::cos(angle)}, eye = to_eye * view;
                    const Double3 object = Double3{-to_eye.x, 0, to_eye.z} * object_distance;
                    const Double3 shift = Double3{std::cos(turn), std::sin(turn), 0} * step;
                    const Double3 before = reflection_point(curvature, eye, object),
                                  exact = reflection_point(curvature, eye + shift, object) - before;
                    CHECK(length(before) < 1e-9);
                    const MirrorBend bend = mirror_bend(static_cast<float>(view), static_cast<float>(object_distance),
                                                        static_cast<float>(curvature), static_cast<float>(to_eye.z));
                    const Vec3 moved = reflection_shift(
                        vec3(0, 0, 1), vec3(static_cast<float>(to_eye.x), 0, static_cast<float>(to_eye.z)),
                        static_cast<float>(view), bend,
                        vec3(static_cast<float>(shift.x), static_cast<float>(shift.y), static_cast<float>(shift.z)));
                    worst = std::max(worst, length(Double3{moved.x, moved.y, moved.z} - exact) / length(exact));
                    ++cases;
                }
    std::printf("motion of reflections: worst relative error %.4f in %d cases\n", worst, cases);
    CHECK(worst < 0.01);

    // A concave mirror may focus the object in the eye. Whatever is returned there, it must be a number.
    const MirrorBend focus = mirror_bend(1, 1, -1, 1);
    CHECK(focus.across > 0 && focus.along > 0 && std::isfinite(1 / focus.across) && std::isfinite(1 / focus.along));

    for (float d : {0.1f, 1.0f, 30.0f}) CHECK(std::abs(distance_from_nearness(2, nearness(2, d)) / d - 1) < 1e-4f);
    CHECK(same_distance(0.5f, 0.5f) == 1 && same_distance(0.5f, 0.52f) == 1);
    CHECK(same_distance(0.5f, 0.7f) == 0 && same_distance(0.7f, 0.5f) == 0);
    CHECK(same_distance(0.5f, 0.58f) > 0 && same_distance(0.5f, 0.58f) < 1);
}

// --- Noise ------------------------------------------------------------------------------------------

// The predicted variance is the true one of the cascade of wavelet passes. That is computed here from the
// filter kernel itself, on white noise.
void variance_is_propagated() {
    constexpr int kSize = 31;  // pixels along one side that all four passes reach together
    std::vector<double> kernel(kSize * kSize, 0.0);
    kernel[kSize / 2 * kSize + kSize / 2] = 1;
    double truth = 1, predicted = 1;
    for (u32 pass = 0; pass < 4; ++pass) {
        const int step = 1 << pass;
        std::vector<double> wider(kernel.size(), 0.0);
        double squares = 0, total = 0;
        for (int dy = -1; dy <= 1; ++dy)
            for (int dx = -1; dx <= 1; ++dx) {
                const int off = std::abs(dx) + std::abs(dy);  // 0 in the middle, 2 at the corners
                const double w = off == 0 ? 0.25 : pass_is_wide(pass) ? (off == 2 ? 0.1875 : 0.0) : off == 2 ? 0.0625 : 0.125;
                squares += w * w;
                total += w;
                for (int y = 0; y < kSize; ++y)
                    for (int x = 0; x < kSize; ++x) {
                        const int qx = x + dx * step, qy = y + dy * step;
                        if (w > 0 && qx >= 0 && qy >= 0 && qx < kSize && qy < kSize)
                            wider[qy * kSize + qx] += kernel[y * kSize + x] * w;
                    }
            }
        CHECK(std::abs(total - 1) < 1e-12);
        kernel = wider;
        double energy = 0;
        for (double w : kernel) energy += w * w;
        const double factor = energy / (truth * squares);
        predicted = variance_of_mean(1, static_cast<float>(squares), static_cast<float>(predicted),
                                     static_cast<float>(squares * predicted), pass_correlation(pass));
        std::printf("wavelet pass %u: variance is %.4f times that of independent noise, %.2e of the input\n", pass + 1,
                    factor, energy);
        CHECK(std::abs(predicted / energy - 1) < 1e-3);
        truth = energy;
    }

    // Closed weights: never less than independent noise would leave, never more than there was.
    for (int i = 0; i < 1000; ++i) {
        float total = 0, sum2 = 0, sum_wv = 0, sum_w2v = 0, most = 0;
        for (int k = 0; k < 9; ++k) {
            const float w = rng() % 3 == 0 && k > 0 ? 0 : 0.01f + uniform(), v = uniform();
            total += w;
            sum2 += w * w;
            sum_wv += w * v;
            sum_w2v += w * w * v;
            if (w > 0) most = std::max(most, v);
        }
        const float independent = variance_of_mean(total, sum2, sum_wv, sum_w2v, 0);
        CHECK(std::abs(independent - sum_w2v / (total * total)) < 1e-6f);
        for (u32 pass = 1; pass < 4; ++pass) {
            const float v = variance_of_mean(total, sum2, sum_wv, sum_w2v, pass_correlation(pass));
            CHECK(v >= independent && v <= most * 1.0001f);
        }
    }
}

void two_chains() {
    for (int i = 0; i < 10000; ++i) {
        const Vec3 mean = vec3(between(-1, 1), between(-1, 1), between(-1, 1));
        const float split = between(-1, 1);
        const Vec3 a = mean + vec3(split), b = mean - vec3(split);
        CHECK(std::abs(chain_distance2(mean, split) - std::min(dot(a, a), dot(b, b))) < 2e-6f);
    }
    for (int i = 0; i < 1000; ++i) {
        std::vector<float> values(3 + rng() % 7);
        Smallest3 s = no_values();
        for (float& v : values) s = add_value(s, v = rng() % 4 == 0 ? 0.5f : uniform());
        std::sort(values.begin(), values.end());
        CHECK(s.first == values[0] && s.second == values[1] && s.third == values[2]);
    }
    CHECK(add_value(add_value(no_values(), 1), 2).third == no_values().third);  // two values have no third
}

void memory() {
    // Sharp reflections: 2 to 4 samples. Rough ones: 8 to 16.
    CHECK(specular_memory(0) >= 2 && specular_memory(0.1f) <= 4);
    CHECK(specular_memory(0.5f) >= 8 && specular_memory(1) <= 16);
    for (float r = 0; r < 0.99f; r += 0.01f) CHECK(specular_memory(r + 0.01f) >= specular_memory(r));

    // Noise and tiny differences leave the history alone; a real change shortens it, a bigger one more.
    const float variance = 0.25f, pixels = 64, sigma = f_sqrt(variance / pixels);
    const auto limit = [&](float difference) { return history_limit(difference, variance, pixels, 4, 200, 2); };
    CHECK(limit(0) > 1e8f && limit(3.9f * sigma) > 1e8f && limit(-3.9f * sigma) > 1e8f);
    CHECK(history_limit(0.02f, 1e-8f, pixels, 4, 200, 2) > 1e8f);
    CHECK(limit(6 * sigma) < 1 && limit(-6 * sigma) == limit(6 * sigma) && limit(12 * sigma) < limit(6 * sigma));
}

// Where the light changes steadily, the memory balances the lag of a long one against the noise of a short one.
void memory_follows_changes() {
    const float filtered = 200;
    double worst = 0;
    for (float slope : {0.003f, 0.01f, 0.03f, 0.1f, 0.3f, 1.0f})
        for (float variance : {0.01f, 0.3f, 10.0f}) {
            const auto error = [&](double m) { return slope * slope * m * m + variance / (filtered * (1 + m)); };
            double least = 1e30;
            for (double m = 1e-4; m < 1e4; m *= 1.01) least = std::min(least, error(m));
            worst = std::max(worst, error(memory_of_change(slope, variance, filtered, 1)) / least - 1);
        }
    std::printf("memory where the light changes: at most %.1f%% above the least error\n", 100 * worst);
    CHECK(worst < 0.03);
    CHECK(memory_of_change(0, 1, filtered, 1) > 1000);  // nothing changes, no limit
    CHECK(memory_of_change(1, 1, filtered, 1) < 0.01f);  // everything does
    CHECK(memory_of_change(0.1f, 1, filtered, 2) == 2 * memory_of_change(0.1f, 1, filtered, 1));
}

// --- Coverage ---------------------------------------------------------------------------------------

struct Point {
    double x, y;
};
using Polygon = std::vector<Point>;

double area(const Polygon& p) {
    double sum = 0;
    for (std::size_t i = 0; i < p.size(); ++i) {
        const Point a = p[i], b = p[(i + 1) % p.size()];
        sum += a.x * b.y - b.x * a.y;
    }
    return std::abs(sum) / 2;
}

// Area of a polygon inside the pixel (x, y), by clipping it against the four sides (Sutherland & Hodgman 1974).
double clipped_area(Polygon p, double x, double y) {
    const auto inside = [&](Point q, int side) {
        return side == 0 ? q.x - x : side == 1 ? x + 1 - q.x : side == 2 ? q.y - y : y + 1 - q.y;
    };
    for (int side = 0; side < 4; ++side) {
        Polygon kept;
        for (std::size_t i = 0; i < p.size(); ++i) {
            const Point a = p[i], b = p[(i + 1) % p.size()];
            const double da = inside(a, side), db = inside(b, side);
            if (da >= 0) kept.push_back(a);
            if ((da >= 0) != (db >= 0)) {
                const double t = da / (da - db);
                kept.push_back({a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t});
            }
        }
        p = kept;
    }
    return area(p);
}

// The same with the functions that the GPU uses.
double crossed_area(const Polygon& p, double x, double y) {
    float sum = 0;
    for (std::size_t i = 0; i < p.size(); ++i) {
        const Point a = p[i], b = p[(i + 1) % p.size()];
        const RowCrossing c = cross_row(static_cast<float>(a.x), static_cast<float>(a.y - y), static_cast<float>(b.x),
                                        static_cast<float>(b.y - y));
        sum += crossing_area({c.height, c.x0 - static_cast<float>(x), c.x1 - static_cast<float>(x)});
    }
    return std::abs(sum);
}

void outlines_cover_exact_areas() {
    constexpr int kSize = 12;
    double worst = 0, worst_total = 0;
    const auto check = [&](const Polygon& p) {
        double total = 0;
        for (int y = 0; y < kSize; ++y)
            for (int x = 0; x < kSize; ++x) {
                const double covered = crossed_area(p, x, y);
                worst = std::max(worst, std::abs(covered - clipped_area(p, x, y)));
                total += covered;
            }
        worst_total = std::max(worst_total, std::abs(total - area(p)));
    };
    for (int i = 0; i < 20000; ++i) {
        // From slivers that fall between pixel centres to triangles over the whole grid.
        const double size = std::pow(10.0, between(-2, 1)), x = between(0, static_cast<float>(kSize - size)),
                     y = between(0, static_cast<float>(kSize - size));
        Polygon p;
        for (int k = 0; k < 3; ++k) p.push_back({x + size * uniform(), y + size * uniform()});
        // Corners on pixel borders, and edges along them.
        if (i % 4 == 0)
            for (Point& q : p) q = {std::round(q.x), std::round(q.y)};
        if (i % 4 == 1) p[1].y = p[0].y;
        if (i % 4 == 2) p[1].x = p[0].x;
        check(p);
    }
    // A triangle cut off in front of the eye has four corners.
    for (int i = 0; i < 1000; ++i) {
        const double x = between(0, 5), y = between(0, 5), w = between(0.1f, 6), h = between(0.1f, 6);
        const double s = between(0, 0.5f);
        check({{x, y}, {x + w, y}, {x + w * (1 - s), y + h}, {x + w * s, y + h}});
    }
    std::printf("coverage: worst error %.1e of a pixel, %.1e in the sum over all pixels\n", worst, worst_total);
    CHECK(worst < 2e-5 && worst_total < 1e-4);

    // Outlines that share an edge leave no gap and count nothing twice: two halves of a square.
    const Polygon lower = {{1.3, 1.6}, {4.7, 1.6}, {4.7, 5.2}}, upper = {{1.3, 1.6}, {4.7, 5.2}, {1.3, 5.2}};
    for (int y = 0; y < 7; ++y)
        for (int x = 0; x < 7; ++x) {
            const double square = std::max(0.0, std::min(x + 1.0, 4.7) - std::max(double(x), 1.3)) *
                                  std::max(0.0, std::min(y + 1.0, 5.2) - std::max(double(y), 1.6));
            CHECK(std::abs(crossed_area(lower, x, y) + crossed_area(upper, x, y) - square) < 1e-6);
        }
}

}  // namespace

int main() {
    packed_surfaces();
    reflections_move_as_in_a_mirror();
    variance_is_propagated();
    two_chains();
    memory();
    memory_follows_changes();
    outlines_cover_exact_areas();
    return test::finish();
}
