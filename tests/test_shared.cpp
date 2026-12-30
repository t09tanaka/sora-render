// Unit tests for the shared numeric headers, including a term-by-term comparison of the BRDF
// with the oracle's independent implementation.
#include <array>
#include <numeric>
#include <random>

#include "sora/shared/tonemap.h"
#include "sora/shared/wave_types.h"
#include "test_util.hpp"

using namespace sora;

namespace {

std::mt19937 rng(7);
float uniform() { return static_cast<float>(rng() >> 8) * 0x1p-24f; }
Vec3 hemisphere() {
    const float z = f_lerp(0.02f, 1.0f, uniform()), phi = 2 * kPi * uniform(), r = f_sqrt(1 - z * z);
    return vec3(r * std::cos(phi), r * std::sin(phi), z);
}

std::vector<Material> materials() {
    std::vector<Material> list;
    for (float roughness : {0.2f, 0.4f, 0.8f, 1.0f})
        for (float metallic : {0.0f, 0.5f, 1.0f})
            for (float specular : {0.0f, 1.0f})
                list.push_back(scene::make_material({0.9f, 0.5f, 0.1f}, roughness, metallic, specular, 1.5f));
    return list;
}

void brdf() {
    double worst_oracle = 0, worst_reciprocity = 0, worst_norm = 0, worst_weight = 0, highest_albedo = 0,
           worst_albedo = 0;
    for (const Material& m : materials()) {
        const oracle::Material om{{m.base_color.x, m.base_color.y, m.base_color.z}, m.roughness, m.metallic,
                                  m.specular, m.ior, {}};
        for (int i = 0; i < 500; ++i) {
            const Vec3 wo = hemisphere(), wi = hemisphere();
            const Vec3 f = eval_brdf(m, wo, wi).f, r = eval_brdf(m, wi, wo).f;
            const auto g = oracle::evaluate_brdf(om, {0, 0, 1}, {wo.x, wo.y, wo.z}, {wi.x, wi.y, wi.z});
            worst_oracle = std::max(worst_oracle, std::abs(f.x - g[0]) / g[0]);
            worst_oracle = std::max(worst_oracle, std::abs(f.z - g[2]) / g[2]);
            worst_reciprocity = std::max<double>(worst_reciprocity, std::abs(f.y - r.y) / f.y);
        }
        // The pdf integrates to the fraction of valid samples, and weights equal f cos / pdf.
        for (float cos_o : {0.95f, 0.5f, 0.2f}) {
            const Vec3 wo = vec3(f_sqrt(1 - cos_o * cos_o), 0, cos_o);
            double integral = 0, reference_albedo = 0;
            constexpr int kSteps = 600;
            for (int a = 0; a < kSteps; ++a)
                for (int b = 0; b < kSteps; ++b) {
                    const float z = (static_cast<float>(a) + 0.5f) / kSteps, phi = 2 * kPi * (static_cast<float>(b) + 0.5f) / kSteps;
                    const float s = f_sqrt(1 - z * z);
                    const Vec3 wi = vec3(s * std::cos(phi), s * std::sin(phi), z);
                    integral += eval_brdf(m, wo, wi).pdf;
                    reference_albedo += oracle::evaluate_brdf(om, {0, 0, 1}, {wo.x, wo.y, wo.z}, {wi.x, wi.y, wi.z})[0] * z;
                }
            integral *= 2.0 * kPi / (kSteps * kSteps);
            reference_albedo *= 2.0 * kPi / (kSteps * kSteps);
            constexpr int kSamples = 40000;
            int valid = 0;
            double albedo = 0, second_moment = 0;
            for (int i = 0; i < kSamples; ++i) {
                const BrdfSample s = sample_brdf(m, wo, uniform(), {uniform(), uniform()});
                if (s.pdf <= 0) continue;
                ++valid;
                albedo += s.weight.x / kSamples;
                second_moment += static_cast<double>(s.weight.x) * s.weight.x / kSamples;
                const BrdfEval e = eval_brdf(m, wo, s.wi);
                worst_weight = std::max<double>(worst_weight, std::abs(s.weight.x - e.f.x * s.wi.z / e.pdf));
            }
            worst_norm = std::max(worst_norm, std::abs(integral - static_cast<double>(valid) / kSamples));
            highest_albedo = std::max(highest_albedo, albedo);
            // Sampled weights against quadrature of the oracle's BRDF: fails if the directions
            // drawn do not follow the pdf that divides them.
            const double sigma = std::sqrt(std::max(0.0, second_moment - albedo * albedo) / kSamples);
            worst_albedo = std::max(worst_albedo, std::abs(albedo - reference_albedo));
            CHECK(std::abs(albedo - reference_albedo) < 4 * sigma + 0.002);
        }
    }
    std::printf("brdf: vs oracle %.2e  reciprocity %.2e  pdf normalisation %.4f  max albedo %.4f\n", worst_oracle,
                worst_reciprocity, worst_norm, highest_albedo);
    std::printf("brdf: sampled albedo vs oracle quadrature, worst difference %.4f\n", worst_albedo);
    CHECK(worst_oracle < 1e-3);
    CHECK(worst_reciprocity < 1e-4);
    CHECK(worst_norm < 0.012);
    CHECK(worst_weight < 1e-5);
    CHECK(highest_albedo <= 1.005);
}

// Mirror directions of GGX normals come from a cap that leaves out what would go below the surface. None that stays above it
// may be left out, the density has to be that of the directions drawn, and it has to be worth the while.
void bounded_reflections() {
    double most_outside = -1.0, worst_norm = 0.0, worst_bin = 0.0, worst_loss = 0.0;
    struct Widths {
        float x, y;
    };
    for (const Widths a : {Widths{0.002f, 0.002f}, {0.05f, 0.05f}, {0.3f, 0.3f}, {0.7f, 0.7f}, {1.0f, 1.0f}, {0.8f, 0.1f}, {0.1f, 0.6f},
                           {3.0f, 0.4f}, {2.0f, 1.0f}}) {
        const float least = std::min(a.x, a.y);
        const auto density = [&](Vec3 wo, Vec3 wi, bool bounded) {
            const Vec3 h = normalize(wo + wi);
            const double x = h.x / a.x, y = h.y / a.y, q = x * x + y * y + double{h.z} * h.z;
            const double d = 1.0 / (kPi * a.x * a.y * q * q);
            const double sx = a.x * wo.x / wo.z, sy = a.y * wo.y / wo.z, lambda = 0.5 * (std::sqrt(1.0 + sx * sx + sy * sy) - 1.0);
            return bounded ? double{ggx_reflection_pdf(wo, least, static_cast<float>(d), static_cast<float>(lambda))}
                           : d / (4.0 * wo.z * (1.0 + lambda));
        };
        for (int i = 0; i < 200000; ++i) {
            const Vec3 wo = hemisphere(), wi = hemisphere();
            // Back to the direction on the sphere of the stretched space from which this one is made.
            const Vec3 h = normalize(wo + wi), vh = normalize(vec3(a.x * wo.x, a.y * wo.y, wo.z));
            const Vec3 stretched = normalize(vec3(h.x / a.x, h.y / a.y, h.z));
            const double height = 2.0 * dot(vh, stretched) * stretched.z - vh.z;
            most_outside = std::max(most_outside, -double{ggx_bound(wo, least)} * vh.z - height);
        }
        for (const float cos_o : {0.98f, 0.6f, 0.25f, 0.05f}) {
            const float phi_o = 0.7f, s = f_sqrt(1 - cos_o * cos_o);
            const Vec3 wo = vec3(s * std::cos(phi_o), s * std::sin(phi_o), cos_o);
            constexpr int kSamples = 200000, kZ = 6, kPhi = 8;
            std::array<double, kZ * kPhi> drawn{}, expected{};
            const auto bin = [&](Vec3 w) {
                const int z = std::min(static_cast<int>(w.z * kZ), kZ - 1);
                return z * kPhi + std::min(static_cast<int>((std::atan2(w.y, w.x) / (2 * kPi) + 0.5) * kPhi), kPhi - 1);
            };
            double kept = 0, kept_before = 0;
            for (int i = 0; i < kSamples; ++i) {
                const Vec3 wi = sample_ggx_reflection(wo, a.x, a.y, {uniform(), uniform()});
                CHECK(std::abs(length(wi) - 1.0f) < 1e-4f);
                if (wi.z <= 0) continue;
                kept += 1.0 / kSamples;
                drawn[static_cast<std::size_t>(bin(wi))] += 1.0 / kSamples;
            }
            if (least < 0.2f) continue;  // too narrow for the grid below; test_brdf() has those
            constexpr int kSteps = 1200;
            for (int i = 0; i < kSteps; ++i)
                for (int j = 0; j < kSteps; ++j) {
                    const float z = (static_cast<float>(i) + 0.5f) / kSteps, phi = 2 * kPi * (static_cast<float>(j) + 0.5f) / kSteps - kPi;
                    const float r = f_sqrt(1 - z * z);
                    const Vec3 wi = vec3(r * std::cos(phi), r * std::sin(phi), z);
                    expected[static_cast<std::size_t>(bin(wi))] += density(wo, wi, true) * 2.0 * kPi / (double{kSteps} * kSteps);
                    kept_before += density(wo, wi, false) * 2.0 * kPi / (double{kSteps} * kSteps);
                }
            worst_norm = std::max(worst_norm, std::abs(std::accumulate(expected.begin(), expected.end(), 0.0) - kept));
            for (std::size_t k = 0; k < drawn.size(); ++k)
                worst_bin = std::max(worst_bin, std::abs(drawn[k] - expected[k]) / std::sqrt(std::max(expected[k], 1e-4) / kSamples));
            worst_loss = std::max(worst_loss, (1.0 - kept) - (1.0 - kept_before) - 0.005);
        }
    }
    std::printf("bounded reflections: farthest outside of the cap %.1e  density against samples %.4f, by bins %.1f sigma\n",
                most_outside, worst_norm, worst_bin);
    CHECK(most_outside < 1e-5);
    CHECK(worst_norm < 0.006);
    CHECK(worst_bin < 5.0);
    CHECK(worst_loss <= 0.0);
    // Rough surfaces at grazing angles used to lose a good part of their rays.
    const Vec3 wo = normalize(vec3(1.0f, 0.0f, 0.1f));
    int below = 0;
    for (int i = 0; i < 10000; ++i) below += sample_ggx_reflection(wo, 1.0f, 1.0f, {uniform(), uniform()}).z <= 0;
    CHECK(below < 20);
}

// The density that sets the width of texture filters is a part of the image, so this is a copy of it that must not follow
// when sample_brdf() learns to draw directions in another way.
double filter_density(const Material& m, Vec3 wo, Vec3 wi) {
    const double f0 = m.specular * std::pow((m.ior - 1.0) / (m.ior + 1.0), 2);
    const double fresnel = f0 + (m.specular - f0) * std::pow(1.0 - wo.z, 5);
    const auto luma = [](double r, double g, double b) { return 0.2126 * r + 0.7152 * g + 0.0722 * b; };
    const double white = std::pow(1.0 - wo.z, 5), metal = m.metallic;
    const auto reflected = [&](double c) { return (1 - metal) * fresnel + metal * (c + (1 - c) * white); };
    const double spec = luma(reflected(m.base_color.x), reflected(m.base_color.y), reflected(m.base_color.z));
    const double diff = (1 - metal) * luma(m.base_color.x, m.base_color.y, m.base_color.z) * (1 - fresnel);
    const double chance = spec <= 0 ? 0 : diff <= 0 ? 1 : std::clamp(spec / (spec + diff), 0.1, 0.9);
    const double a2 = std::pow(std::max(double{m.roughness} * m.roughness, 0.002), 2);
    const Vec3 h = normalize(wo + wi);
    const double d = a2 / (kPi * std::pow((double{h.x} * h.x + double{h.y} * h.y) + a2 * h.z * h.z, 2));
    const double lambda = 0.5 * (std::sqrt(1 + a2 * (double{wo.x} * wo.x + double{wo.y} * wo.y) / (double{wo.z} * wo.z)) - 1);
    return (1 - chance) * wi.z / kPi + chance * d / ((1 + lambda) * 4 * wo.z);
}

void texture_filter_density() {
    double worst = 0;
    for (const Material& m : materials())
        for (int i = 0; i < 500; ++i) {
            const Vec3 wo = hemisphere();
            const BrdfSample s = sample_brdf(m, wo, uniform(), {uniform(), uniform()});
            if (s.pdf <= 0) continue;
            const double expected = filter_density(m, wo, s.wi);
            worst = std::max(worst, std::abs(s.filter_pdf - expected) / expected);
        }
    std::printf("brdf: density for texture filters off by %.2e at most\n", worst);
    CHECK(worst < 1e-4);
}

void random_numbers() {
    for (u32 sampler : {kSamplerPcg, kSamplerSobol}) {
        double mx = 0, my = 0, xy = 0;
        constexpr int kCount = 1 << 16;
        for (u32 i = 0; i < kCount; ++i) {
            const Sample2 s = sample_2d(sampler, 1, i % 256, i / 256, 3);
            CHECK(s.x >= 0 && s.x < 1 && s.y >= 0 && s.y < 1);
            mx += s.x / kCount;
            my += s.y / kCount;
            xy += (s.x - 0.5) * (s.y - 0.5) * 12 / kCount;
        }
        CHECK(std::abs(mx - 0.5) < 0.005 && std::abs(my - 0.5) < 0.005 && std::abs(xy) < 0.02);
    }
    // (0,2)-sequence property: any 16 consecutive scrambled samples from 0 hit every elementary interval.
    for (u32 pixel = 0; pixel < 64; ++pixel)
        for (u32 columns : {1u, 2u, 4u, 8u, 16u}) {
            u32 seen = 0;
            for (u32 i = 0; i < 16; ++i) {
                const Sample2 s = sample_2d(kSamplerSobol, 5, pixel, i, 2);
                seen |= 1u << (static_cast<u32>(s.x * static_cast<float>(columns)) * (16 / columns) +
                               static_cast<u32>(s.y * static_cast<float>(16 / columns)));
            }
            CHECK(seen == 0xffffu);
        }
    CHECK(unit_float(0xffffffffu) < 1.0f);
}

// The screen-space sampler on an image whose width is no power of two.
void blue_noise() {
    constexpr u32 kWidth = 37;
    const auto draw = [](u32 seed, u32 x, u32 y, u32 i, u32 dimension) {
        return sample_2d_pixel(kSamplerBlueNoise, seed, y * kWidth + x, kWidth, i, dimension);
    };
    // The other samplers do not look at the width.
    for (u32 sampler : {kSamplerPcg, kSamplerSobol})
        for (u32 i = 0; i < 64; ++i) {
            const Sample2 a = sample_2d_pixel(sampler, 3, i * 7, kWidth, i, 2), b = sample_2d(sampler, 3, i * 7, i, 2);
            CHECK(a.x == b.x && a.y == b.y);
        }
    // Unbiased: over the seeds, sample i of a pixel is uniform on the square, whatever the pixel and i are.
    constexpr u32 kSeeds = 16384, kCells = 8;
    double worst = 0;
    for (u32 pixel : {0u, 5u * kWidth + 36u, 28u * kWidth + 11u})
        for (u32 i : {0u, 1u, 7u}) {
            std::vector<double> cells(kCells * kCells);
            for (u32 seed = 0; seed < kSeeds; ++seed) {
                const Sample2 s = draw(seed, pixel % kWidth, pixel / kWidth, i, 5);
                CHECK(s.x >= 0 && s.x < 1 && s.y >= 0 && s.y < 1);
                ++cells[static_cast<u32>(s.y * kCells) * kCells + static_cast<u32>(s.x * kCells)];
            }
            const double expected = static_cast<double>(kSeeds) / (kCells * kCells);
            double chi2 = 0;
            for (double n : cells) chi2 += (n - expected) * (n - expected) / expected;
            worst = std::max(worst, chi2);
        }
    std::printf("blue noise: chi2 of single samples over the seeds %.1f (63 expected)\n", worst);
    CHECK(worst < 115.0);  // 1e-4 for one of them
    // The samples of one pixel are a (0,2)-sequence, as with kSamplerSobol.
    for (u32 pixel = 0; pixel < 64; ++pixel)
        for (u32 columns : {1u, 2u, 4u, 8u, 16u}) {
            u32 seen = 0;
            for (u32 i = 0; i < 16; ++i) {
                const Sample2 s = draw(5, pixel % 8, pixel / 8, i, 2);
                seen |= 1u << (static_cast<u32>(s.x * static_cast<float>(columns)) * (16 / columns) +
                               static_cast<u32>(s.y * static_cast<float>(16 / columns)));
            }
            CHECK(seen == 0xffffu);
        }
    // Two decisions of a pixel are independent: the mean of a function of both converges to the right value.
    double worst_mean = 0;
    for (u32 pixel = 0; pixel < 64; ++pixel) {
        double mean = 0;
        for (u32 i = 0; i < 4096; ++i)
            mean += (draw(9, pixel % 8, pixel / 8, i, 3).x < 0.3f) == (draw(9, pixel % 8, pixel / 8, i, 4).x < 0.3f) ? 1.0 / 4096 : 0;
        worst_mean = std::max(worst_mean, std::abs(mean - 0.58));
    }
    std::printf("blue noise: function of two decisions, worst error %.4f\n", worst_mean);
    CHECK(worst_mean < 0.04);  // five standard deviations of independent samples
    // Neighbours make up for each other: their errors are negatively correlated, and the mean of a block of 4 x 4 is far
    // more accurate than that of independent pixels. One sample per pixel, f = x^2.
    double covariance[2] = {}, block_variance[2] = {}, variance = 0;
    constexpr u32 kTrials = 4000;
    for (u32 seed = 0; seed < kTrials; ++seed)
        for (u32 which = 0; which < 2; ++which) {
            double e[16], mean = 0;
            for (u32 k = 0; k < 16; ++k) {
                const u32 x = 20 + k % 4, y = 12 + k / 4;
                const float u = which ? draw(seed, x, y, 0, 5).x : sample_2d(kSamplerSobol, seed, y * kWidth + x, 0, 5).x;
                e[k] = u * u - 1.0 / 3;
                mean += e[k] / 16;
                if (!which) variance += e[k] * e[k] / (16 * kTrials);
            }
            for (u32 k = 0; k < 16; k += 2) covariance[which] += e[k] * e[k + 1] / (8 * kTrials);
            block_variance[which] += mean * mean / kTrials;
        }
    std::printf("blue noise: correlation of neighbours %+.3f (sobol %+.3f), variance of a block of 16 %.4f (sobol %.4f)\n",
                covariance[1] / variance, covariance[0] / variance, block_variance[1] / variance, block_variance[0] / variance);
    CHECK(std::abs(covariance[0] / variance) < 0.03);
    CHECK(covariance[1] / variance < -0.3);
    CHECK(block_variance[1] < 0.1 * block_variance[0]);
}

void tonemapping() {
    CHECK(max_component(tonemap_agx(vec3(0.0f), 1)) < 0.01f);
    CHECK(tonemap_agx(vec3(1000.0f), 1).y > 0.97f);
    float previous = -1;
    for (int ev = -11; ev <= 4; ++ev) {
        const Vec3 c = tonemap_agx(vec3(0.18f), std::exp2(static_cast<float>(ev)));
        CHECK(c.y >= previous);                                                   // monotonic
        CHECK(std::abs(c.x - c.y) < 0.003f && std::abs(c.y - c.z) < 0.003f);  // neutral stays neutral
        previous = c.y;
    }
    CHECK(quantize_unorm8(-1) == 0 && quantize_unorm8(2) == 255);
}

void bit_tests() {
    CHECK(is_nan_bits(NAN) && !is_nan_bits(INFINITY) && !is_nan_bits(1));
    CHECK(is_inf_bits(-INFINITY) && !is_inf_bits(NAN) && !is_inf_bits(3e38f));
}

}  // namespace

int main() {
    brdf();
    bounded_reflections();
    texture_filter_density();
    random_numbers();
    blue_noise();
    tonemapping();
    bit_tests();
    return test::finish();
}
