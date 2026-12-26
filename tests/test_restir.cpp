// Arithmetic behind the fast mode, on the CPU: light selection, resampled importance sampling with its
// MIS weights, the screen-space sampler, and the helpers of the denoiser.
#include <random>

#include "core/scene.hpp"
#include "sora/shared/filter.h"
#include "sora/shared/restir.h"
#include "test_util.hpp"

using namespace sora;

namespace {

std::mt19937 rng(11);
float uniform() { return static_cast<float>(rng() >> 8) * 0x1p-24f; }
Sample2 uniform2() { return {uniform(), uniform()}; }
Vec3 direction() {
    const float z = 2 * uniform() - 1, phi = 2 * kPi * uniform(), r = f_sqrt(1 - z * z);
    return vec3(r * std::cos(phi), r * std::sin(phi), z);
}

std::vector<LightItem> lights_with(const std::vector<double>& weights) {
    double total = 0;
    for (double w : weights) total += w;
    std::vector<LightItem> lights;
    for (double w : weights) lights.push_back({0, 0, static_cast<float>(w / total), 0});
    return lights;
}

// The table must reproduce the probabilities that the estimators divide by.
void alias_table() {
    std::vector<std::vector<double>> cases = {{1}, {1, 1, 1, 1}, {0, 1}, {1e-6, 1, 1e6}};
    cases.emplace_back();
    for (int i = 0; i < 1000; ++i) cases.back().push_back(std::pow(uniform(), 6));
    double worst = 0;
    for (const auto& weights : cases) {
        const auto lights = lights_with(weights);
        const auto table = scene::build_alias_table(lights);
        CHECK(table.size() == lights.size());
        std::vector<double> probability(lights.size(), 0.0);
        for (std::size_t i = 0; i < table.size(); ++i) {
            CHECK(table[i].threshold >= 0 && table[i].threshold <= 1 && table[i].alias < table.size());
            probability[i] += table[i].threshold / static_cast<double>(table.size());
            probability[table[i].alias] += (1.0 - table[i].threshold) / static_cast<double>(table.size());
        }
        for (std::size_t i = 0; i < lights.size(); ++i)
            worst = std::max(worst, std::abs(probability[i] - static_cast<double>(lights[i].pick_pdf)));
    }
    std::printf("alias table: worst probability error %.1e\n", worst);
    CHECK(worst < 1e-6);
    for (u32 count : {1u, 3u, 128u, 1000000u})
        for (float u : {0.0f, 0.5f, 0.99999994f}) {
            const LightSlot s = light_slot(u, count);
            CHECK(s.index < count && s.fraction >= 0 && s.fraction <= 1);
        }
}

void weighted_selection() {
    const float weights[] = {1, 0, 2, 5, 0, 0.5f};
    constexpr int kSteps = 100000;
    int counts[6] = {};
    for (int i = 0; i < kSteps; ++i) {
        Selection s = begin_selection((static_cast<float>(i) + 0.5f) / kSteps);
        int chosen = -1;
        for (int k = 0; k < 6; ++k) {
            s = select(s, weights[k]);
            if (s.taken) chosen = k;
            CHECK(s.u >= 0 && s.u < 1);
        }
        CHECK(chosen >= 0 && s.sum == 8.5f);
        ++counts[chosen];
    }
    for (int k = 0; k < 6; ++k) CHECK(std::abs(static_cast<double>(counts[k]) / kSteps - weights[k] / 8.5) < 1e-3);
    CHECK(!select(begin_selection(0.5f), NAN).taken);
    CHECK(contribution_weight(3.0f, 0.0f) == 0.0f);
}

// --- A small lit scene: two shading points and lights that face them, turn away or dip below them ---

LightTriangle light(Vec3 v0, Vec3 e1, Vec3 e2, Vec3 emission) {
    LightTriangle l{};
    l.v0 = v0;
    l.edge1 = e1;
    l.edge2 = e2;
    l.emission = emission;
    l.area = 0.5f * length(cross(e1, e2));
    return l;
}

struct Lighting {
    std::vector<LightTriangle> lights;

    Lighting() {
        lights = {light({-1, 2, -1}, {0.5f, 0, 0}, {0, 0, 0.5f}, vec3(10, 8, 5)),
                  light({1, 1, 0}, {0, 0.7f, 0.1f}, {0, 0, 0.8f}, vec3(1, 4, 9)),
                  light({0.3f, 0.5f, 0.2f}, {0.05f, 0, 0}, {0, 0, 0.05f}, vec3(200, 200, 200)),
                  light({2, -0.3f, -1}, {0, 0, 2}, {0, 1.5f, 0}, vec3(3, 3, 3)),       // half below the floor
                  light({-0.5f, 1, 0}, {0, 0, 0.5f}, {0.5f, 0, 0}, vec3(50, 50, 50))};  // faces away
        std::vector<double> power;
        for (const LightTriangle& l : lights) power.push_back(luminance(l.emission) * l.area);
        const auto items = lights_with(power);
        const auto table = scene::build_alias_table(items);
        for (std::size_t i = 0; i < lights.size(); ++i) {
            lights[i].pick_pdf = items[i].pick_pdf;
            lights[i].alias = table[i].alias;
            lights[i].alias_threshold = table[i].threshold;
        }
    }

    static Vec3 color(const ShadingPoint& x, const LightTriangle& l, const LightContribution& c) {
        return (x.material.base_color * c.diffuse + c.specular) * l.emission;
    }

    // All light at x that is the business of the light samples, by brute force.
    std::array<double, 3> reference(const ShadingPoint& x, float share) const {
        constexpr int kSteps = 600;
        std::array<double, 3> sum{};
        for (const LightTriangle& l : lights)
            for (int i = 0; i < kSteps; ++i)
                for (int j = 0; j < kSteps; ++j) {
                    const Sample2 b = sample_triangle(
                        {(static_cast<float>(i) + 0.5f) / kSteps, (static_cast<float>(j) + 0.5f) / kSteps});
                    const Vec3 c = color(x, l, light_contribution(x, l, b.x, b.y, share));
                    sum[0] += c.x / (double(kSteps) * kSteps);
                    sum[1] += c.y / (double(kSteps) * kSteps);
                    sum[2] += c.z / (double(kSteps) * kSteps);
                }
        return sum;
    }

    // RIS over `count` candidates, as in choose_light().
    Reservoir choose(const ShadingPoint& x, int count, float share) const {
        Reservoir r = empty_reservoir(0);
        Selection s = begin_selection(uniform());
        for (int i = 0; i < count; ++i) {
            const LightSlot slot = light_slot(uniform(), static_cast<u32>(lights.size()));
            const u32 index =
                slot.fraction < lights[slot.index].alias_threshold ? slot.index : lights[slot.index].alias;
            const Sample2 b = sample_triangle(uniform2());
            const float target = light_contribution(x, lights[index], b.x, b.y, share).target;
            s = select(s, target / (lights[index].pick_pdf * static_cast<float>(count)));
            if (s.taken) {
                r.light = index;
                r.b1 = b.x;
                r.b2 = b.y;
                r.target = target;
            }
        }
        r.weight = contribution_weight(s.sum, r.target);
        r.count = static_cast<float>(count);
        return r;
    }

    float target(const ShadingPoint& x, const Reservoir& r, float share) const {
        return r.light == kNoLight ? 0.0f : light_contribution(x, lights[r.light], r.b1, r.b2, share).target;
    }
    Vec3 value(const ShadingPoint& x, const Reservoir& r, float share) const {
        if (r.light == kNoLight) return vec3(0.0f);
        return color(x, lights[r.light], light_contribution(x, lights[r.light], r.b1, r.b2, share)) * r.weight;
    }
};

struct Mean {
    double sum[3] = {}, sum2[3] = {};
    int n = 0;
    void add(Vec3 c) {
        const double v[3] = {c.x, c.y, c.z};
        for (int k = 0; k < 3; ++k) {
            sum[k] += v[k];
            sum2[k] += v[k] * v[k];
        }
        ++n;
    }
    // Largest deviation from `expected` in standard errors.
    double z(const std::array<double, 3>& expected) const {
        double worst = 0;
        for (int k = 0; k < 3; ++k) {
            const double mean = sum[k] / n, variance = sum2[k] / n - mean * mean;
            worst = std::max(worst,
                             std::abs(mean - expected[static_cast<std::size_t>(k)]) / std::sqrt(variance / n + 1e-18));
        }
        return worst;
    }
};

ShadingPoint point_at(Vec3 position, Vec3 normal, float roughness, float metallic) {
    const Vec3 wo = normalize(vec3(0.6f, 0.8f, 0.3f));
    return shading_point(position, normal, normal, wo, scene::make_material({0.7f, 0.5f, 0.3f}, roughness, metallic));
}

void resampling_is_unbiased() {
    const Lighting lit;
    const float share = 32;
    const Vec3 up = vec3(0, 1, 0), tilted = normalize(vec3(0.5f, 1, 0.1f));
    for (float roughness : {0.3f, 0.9f})
        for (float metallic : {0.0f, 1.0f}) {
            const ShadingPoint x = point_at({0, 0, 0}, up, roughness, metallic);
            const ShadingPoint y = point_at({0.4f, 0.1f, 0.2f}, tilted, roughness, metallic);
            const auto expected = lit.reference(x, share);
            Mean one, many, temporal, spatial;
            constexpr int kTrials = 200000;
            for (int i = 0; i < kTrials; ++i) {
                one.add(lit.value(x, lit.choose(x, 1, share), share));
                const Reservoir own = lit.choose(x, 16, share), other = lit.choose(y, 16, share);
                many.add(lit.value(x, own, share));

                // Two reservoirs of different surface points with the balance heuristic, the older one
                // standing for more candidates than it has.
                {
                    const float count = 20;
                    Selection s = begin_selection(uniform());
                    Reservoir kept = own;
                    s = select(s, mis_balance(own.count * own.target, count * lit.target(y, own, share)) * own.target *
                                      own.weight);
                    const float here = lit.target(x, other, share);
                    s = select(s, mis_balance(count * other.target, own.count * here) * here * other.weight);
                    if (s.taken) {
                        kept = other;
                        kept.target = here;
                    }
                    kept.weight = contribution_weight(s.sum, kept.target);
                    temporal.add(lit.value(x, kept, share));
                }
                // Pairwise MIS with one usable neighbour and one that was rejected.
                {
                    const float n = 2;
                    Selection s = begin_selection(uniform());
                    Reservoir kept = own;
                    const float here = lit.target(x, other, share);
                    float own_share = 1 / n;  // of the rejected one
                    own_share += mis_canonical_term(other.count, lit.target(y, own, share), own.count, own.target, n);
                    s = select(s, mis_neighbor(other.count, other.target, own.count, here, n) * here * other.weight);
                    if (s.taken) {
                        kept = other;
                        kept.target = here;
                    }
                    s = select(s, own_share * own.target * own.weight);
                    if (s.taken) kept = own;
                    kept.weight = contribution_weight(s.sum, kept.target);
                    spatial.add(lit.value(x, kept, share));
                }
            }
            std::printf("roughness %.1f metallic %.0f: z = %.2f (1 candidate) %.2f (16) %.2f (temporal) %.2f (spatial)\n",
                        roughness, metallic, one.z(expected), many.z(expected), temporal.z(expected), spatial.z(expected));
            for (const Mean* m : {&one, &many, &temporal, &spatial}) CHECK(m->z(expected) < 4.5);
            CHECK(many.sum2[1] < one.sum2[1]);  // and it is worth the effort
        }
}

// Light samples and BRDF samples split every direction between them without a gap or an overlap.
void light_and_brdf_shares_add_up() {
    const Lighting lit;
    double worst = 0;
    for (int i = 0; i < 20000; ++i) {
        const ShadingPoint x =
            point_at({uniform() - 0.5f, 0, uniform() - 0.5f}, vec3(0, 1, 0), 0.2f + 0.8f * uniform(), uniform());
        const LightTriangle& l = lit.lights[rng() % lit.lights.size()];
        const Sample2 b = sample_triangle(uniform2());
        const LightContribution alone = light_contribution(x, l, b.x, b.y, 1e18f),
                                shared = light_contribution(x, l, b.x, b.y, 32);
        if (!(alone.target > 0)) continue;
        const float cos_light = -dot(normalize(cross(l.edge1, l.edge2)), shared.direction);
        const float light_pdf = area_to_solid_angle(l.pick_pdf / l.area, shared.distance * shared.distance, cos_light);
        const float brdf_pdf = eval_brdf(x.material, x.brdf.wo, to_local(x.basis, shared.direction)).pdf;
        worst = std::max<double>(
            worst, std::abs(shared.target / alone.target + light_share_of_brdf(brdf_pdf, light_pdf, 32) - 1));
    }
    std::printf("shares of light and BRDF samples: worst sum error %.1e\n", worst);
    CHECK(worst < 1e-3);

    for (int i = 0; i < 1000; ++i) {
        const float own_count = 1 + 30 * uniform(), own_target = uniform();
        const int n = 1 + static_cast<int>(rng() % 4);
        float sum = 0;
        for (int k = 0; k < n; ++k) {
            const bool rejected = rng() % 3 == 0;
            const float count = rejected ? 0 : 1 + 30 * uniform(), target = rng() % 4 == 0 ? 0 : uniform();
            sum += mis_neighbor(count, target, own_count, own_target, static_cast<float>(n)) +
                   mis_canonical_term(count, target, own_count, own_target, static_cast<float>(n));
        }
        CHECK(std::abs(sum - 1) < 1e-5f);
    }
}

// The two-part BRDF of the fast mode is the BRDF of the reference mode.
void split_brdf() {
    double worst = 0;
    for (float metallic : {0.0f, 0.5f, 1.0f})
        for (float roughness : {0.2f, 0.6f, 1.0f}) {
            const Material m = scene::make_material({0.9f, 0.5f, 0.1f}, roughness, metallic);
            for (int i = 0; i < 2000; ++i) {
                Vec3 wo = direction(), wi = direction();
                wo.z = std::abs(wo.z) + 1e-3f;
                wi.z = std::abs(wi.z) + 1e-3f;
                wo = normalize(wo);
                wi = normalize(wi);
                const BrdfEval whole = eval_brdf(m, wo, wi);
                const BrdfTerms parts = eval_brdf_terms(m, brdf_point(m, wo), wi);
                const Vec3 f = m.base_color * parts.diffuse + parts.specular;
                worst = std::max<double>(worst, std::abs(f.y - whole.f.y) / whole.f.y);
                worst = std::max<double>(worst, std::abs(parts.pdf - whole.pdf) / whole.pdf);
            }
        }
    std::printf("split BRDF: worst relative difference %.1e\n", worst);
    CHECK(worst < 1e-5);
}

void samplers() {
    // Second Sobol dimension from its direction numbers, one bit at a time.
    const auto textbook = [](u32 index) {
        u32 result = 0;
        for (u32 v = 1u << 31; index != 0; index >>= 1, v ^= v >> 1)
            if (index & 1u) result ^= v;
        return result;
    };
    for (u32 i = 0; i < 100000; ++i) {
        const u32 index = i < 1000 ? i : static_cast<u32>(rng());
        CHECK(sobol_dim1(index) == textbook(index));
    }
    // Every aligned block of 4 x 4 pixels fills all elementary intervals of each decision.
    for (u32 dimension = 0; dimension < 4; ++dimension)
        for (u32 block = 0; block < 32; ++block)
            for (u32 columns : {1u, 2u, 4u, 8u, 16u}) {
                u32 seen = 0;
                for (u32 k = 0; k < 16; ++k) {
                    const Sample2 s = sample_2d_screen(3, morton_code(4 * (block % 8) + k % 4, 4 * (block / 8) + k / 4),
                                                       0, dimension);
                    seen |= 1u << (static_cast<u32>(s.x * static_cast<float>(columns)) * (16 / columns) +
                                   static_cast<u32>(s.y * static_cast<float>(16 / columns)));
                }
                CHECK(seen == 0xffffu);
            }
    CHECK(morton_code(0xffff, 0) == 0x55555555u && morton_code(0, 0xffff) == 0xaaaaaaaau && morton_code(5, 3) == 27u);
}

void filter_helpers() {
    double worst_angle = 0;
    for (int i = 0; i < 100000; ++i) {
        const float side = i % 2 == 0 ? 1.0f : -1.0f;
        const Vec3 n = i >= 6 ? direction() : i < 2 ? vec3(side, 0, 0) : i < 4 ? vec3(0, side, 0) : vec3(0, 0, side);
        worst_angle = std::max<double>(worst_angle, length(unpack_normal(pack_normal(n)) - n));
    }
    std::printf("packed normals: worst error %.1e rad\n", worst_angle);
    CHECK(worst_angle < 1e-4);
    const u32 packed = pack_unorm16x2(0.25f, 2.0f);
    CHECK(std::abs(unpack_unorm16(packed) - 0.25f) < 1e-5f && unpack_unorm16(packed >> 16) == 1.0f);

    for (float d : {0.1f, 1.0f, 30.0f}) CHECK(std::abs(distance_from_nearness(2, nearness(2, d)) / d - 1) < 1e-4f);
    // Mirror equation: 1 / image = 1 / object + 2 / radius.
    CHECK(mirror_image_distance(3, 0, 1) == 3);
    CHECK(std::abs(mirror_image_distance(3, 1 / 0.5f, 1) - 1 / (1 / 3.0f + 2 / 0.5f)) < 1e-6f);
    CHECK(mirror_image_distance(3, -10, 1) > 1000);  // a concave mirror past its focus

    CHECK(color_weight(vec3(0.0f), 0, 3) == 1 && color_weight(vec3(1.0f), 0, 3) == 0);
    CHECK(color_weight(vec3(0.1f), 1, 3) > color_weight(vec3(0.5f), 1, 3));
    CHECK(color_weight(vec3(0.5f), 4, 3) > color_weight(vec3(0.5f), 1, 3));

    // Noise and tiny differences leave the history alone; a real change shortens it, a bigger one more.
    const float variance = 0.25f, pixels = 64, sigma = f_sqrt(variance / pixels);
    const auto limit = [&](float difference) { return history_limit(difference, variance, pixels, 4, 200, 2); };
    CHECK(limit(0) > 1e8f && limit(3.9f * sigma) > 1e8f && limit(-3.9f * sigma) > 1e8f);
    CHECK(history_limit(0.02f, 1e-8f, pixels, 4, 200, 2) > 1e8f);
    CHECK(limit(6 * sigma) < 1 && limit(-6 * sigma) == limit(6 * sigma) && limit(12 * sigma) < limit(6 * sigma));
}

}  // namespace

int main() {
    alias_table();
    weighted_selection();
    resampling_is_unbiased();
    light_and_brdf_shares_add_up();
    split_brdf();
    samplers();
    filter_helpers();
    return test::finish();
}
