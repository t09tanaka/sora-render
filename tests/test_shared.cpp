// Unit tests for the shared numeric headers, including a term-by-term comparison of the BRDF
// with the oracle's independent implementation.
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
    random_numbers();
    tonemapping();
    bit_tests();
    return test::finish();
}
