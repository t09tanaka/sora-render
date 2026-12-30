// Arithmetic behind the light transport of the fast mode, on the CPU: light selection, resampled importance
// sampling with its MIS weights, thinned paths, and the random numbers of the two sample chains.
#include <complex>
#include <numbers>
#include <random>
#include <set>
#include <utility>

#include "core/scene.hpp"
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
    // An infinite weight leaves everything as it was.
    const Selection one = select(begin_selection(0.5f), 2.0f), still = select_finite(one, INFINITY);
    CHECK(one.taken && !still.taken && still.sum == 2.0f && still.u == one.u);
    CHECK(select_finite(one, 3.0f).sum == 5.0f && !select_finite(one, NAN).taken);
}

// Records keep what is put into them.
void packed_records() {
    for (int i = 0; i < 1000; ++i) {
        Reservoir r = empty_reservoir();
        r.light = i == 0 ? kNoLight : i == 1 ? kNoPackedLight - 1u : static_cast<u32>(rng()) % 100000u;
        r.b1 = uniform();
        r.b2 = uniform();
        r.weight = 1e6f * uniform();
        r.target = 1e-6f * uniform();
        r.count = static_cast<float>(rng() % 256u);
        const Reservoir u = unpack_reservoir(pack_reservoir(r));
        CHECK(u.light == r.light && u.b1 == r.b1 && u.b2 == r.b2 && u.weight == r.weight && u.target == r.target &&
              u.count == r.count);
    }
    const Reservoir none = unpack_reservoir(pack_reservoir(empty_reservoir()));
    CHECK(none.light == kNoLight && none.count == 0 && none.weight == 0);

    // The corner of a light is set off a little to its bright side, by enough to matter where it is.
    for (float far : {0.0f, 300.0f}) {
        const Vec3 corner = vec3(far + 1, 2, 3), e1 = vec3(0.3f, 0, 0.1f), e2 = vec3(0, 0.2f, 0.1f);
        const LightTriangle l = light_triangle(corner, e1, e2, vec3(1.0f), 1.0f);
        const Vec3 normal = normalize(cross(e1, e2));
        CHECK(std::abs(length(l.area_normal) - 0.5f * length(cross(e1, e2))) < 1e-6f);
        CHECK(dot(l.v0 - corner, normal) > 0.5e-4f && dot(l.v0 - corner, normal) < 4e-4f * std::max(far, 1.0f));
        CHECK(length(light_corner(l) - corner) < 1e-6f * std::max(far, 4.0f));
    }
}

// --- A small lit scene: two shading points and lights that face them, turn away or dip below them ---

struct Lighting {
    std::vector<LightTriangle> lights;
    std::vector<AliasEntry> table;

    Lighting() {
        lights = {
            light_triangle({-1, 2, -1}, {0.5f, 0, 0}, {0, 0, 0.5f}, vec3(10, 8, 5), 0),
            light_triangle({1, 1, 0}, {0, 0.7f, 0.1f}, {0, 0, 0.8f}, vec3(1, 4, 9), 0),
            light_triangle({0.3f, 0.5f, 0.2f}, {0.05f, 0, 0}, {0, 0, 0.05f}, vec3(200, 200, 200), 0),
            light_triangle({2, -0.3f, -1}, {0, 0, 2}, {0, 1.5f, 0}, vec3(3, 3, 3), 0),         // half below the floor
            light_triangle({-0.5f, 1, 0}, {0, 0, 0.5f}, {0.5f, 0, 0}, vec3(50, 50, 50), 0)};  // faces away
        std::vector<double> power;
        for (const LightTriangle& l : lights) power.push_back(luminance(l.emission) * length(l.area_normal));
        const auto items = lights_with(power);
        table = scene::build_alias_table(items);
        for (std::size_t i = 0; i < lights.size(); ++i) lights[i].pick_pdf = items[i].pick_pdf;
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

    // RIS over `count` candidates, as in choose_light(): stratified over the table, with the points of an R2
    // set, and judged by the approximate target.
    Reservoir choose(const ShadingPoint& x, int count, float share) const {
        Reservoir r = empty_reservoir();
        const Sample2 pick = uniform2(), point = uniform2();
        const TargetPoint at = target_point(x);
        Selection s = begin_selection(pick.y);
        for (int i = 0; i < count; ++i) {
            const LightSlot slot = light_slot((static_cast<float>(i) + pick.x) / static_cast<float>(count),
                                              static_cast<u32>(lights.size()));
            const u32 index = slot.fraction < table[slot.index].threshold ? slot.index : table[slot.index].alias;
            const Sample2 b = sample_triangle(rotate_r2(point, static_cast<u32>(i)));
            const float target = light_target(at, lights[index], b.x, b.y, share);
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
        return r.light == kNoLight ? 0.0f : light_target(target_point(x), lights[r.light], r.b1, r.b2, share);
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
            Mean one, many, reused;
            constexpr int kTrials = 200000;
            for (int i = 0; i < kTrials; ++i) {
                one.add(lit.value(x, lit.choose(x, 1, share), share));
                const Reservoir own = lit.choose(x, 16, share), other = lit.choose(y, 16, share);
                many.add(lit.value(x, own, share));

                // The reservoir of a different surface point, an earlier one that stands for more candidates
                // than it has, joined to that of the point itself as in fast_reservoirs().
                const float count = 20;
                Reservoir kept = own;
                Selection s = begin_selection(uniform());
                s = select(s, mis_balance(own.count * own.target, count * lit.target(y, own, share)) * own.target *
                                  own.weight);
                const float here = lit.target(x, other, share);
                s = select(s, mis_balance(count * lit.target(y, other, share), own.count * here) * here * other.weight);
                if (s.taken) {
                    kept = other;
                    kept.target = here;
                }
                kept.weight = contribution_weight(s.sum, kept.target);
                reused.add(lit.value(x, kept, share));
            }
            std::printf("roughness %.1f metallic %.0f: z = %.2f (1 candidate) %.2f (16) %.2f (reuse)\n", roughness,
                        metallic, one.z(expected), many.z(expected), reused.z(expected));
            for (const Mean* m : {&one, &many, &reused}) CHECK(m->z(expected) < 4.5);
            CHECK(many.sum2[1] < one.sum2[1]);  // and it is worth the effort
        }
}

// Reservoirs choose by an approximation. It may be off, but must not be blind to any light that counts.
void cheap_target_sees_every_light() {
    const Lighting lit;
    std::vector<double> ratios;
    for (int i = 0; i < 200000; ++i) {
        const Vec3 normal = normalize(vec3(0.6f * uniform() - 0.3f, 1, 0.6f * uniform() - 0.3f));
        const ShadingPoint x = point_at({2 * uniform() - 1, 0.3f * uniform(), 2 * uniform() - 1}, normal,
                                        0.05f + 0.95f * uniform(), static_cast<float>(rng() % 3) * 0.5f);
        const LightTriangle& l = lit.lights[rng() % lit.lights.size()];
        const Sample2 b = sample_triangle(uniform2());
        const float exact = light_contribution(x, l, b.x, b.y, 32).target,
                    cheap = light_target(target_point(x), l, b.x, b.y, 32);
        CHECK((exact > 0) == (cheap > 0) && std::isfinite(cheap));
        if (exact > 0) ratios.push_back(cheap / exact);
    }
    std::sort(ratios.begin(), ratios.end());
    const auto at = [&](double share) { return ratios[static_cast<std::size_t>(share * double(ratios.size() - 1))]; };
    std::printf("approximate target over the exact one: least %.2f  1%% %.2f  median %.2f  99%% %.2f\n", at(0),
                at(0.01), at(0.5), at(0.99));
    CHECK(ratios.size() > 50000);
    // Where it is too low, a sample that is chosen after all gets a weight as much too high. The opposite
    // only wastes samples.
    CHECK(at(0) > 0.2 && at(0.01) > 0.7 && std::abs(at(0.5) - 1) < 0.1 && at(0.99) < 10);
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
        const float area = length(l.area_normal), cos_light = -dot(l.area_normal, shared.direction) / area;
        const float light_pdf = area_to_solid_angle(l.pick_pdf / area, shared.distance * shared.distance, cos_light);
        const float brdf_pdf = eval_brdf_terms(x.material, x.brdf, to_local(x.basis, shared.direction)).pdf;
        worst = std::max<double>(
            worst, std::abs(shared.target / alone.target + light_share_of_brdf(brdf_pdf, light_pdf, 32) - 1));
    }
    std::printf("shares of light and BRDF samples: worst sum error %.1e\n", worst);
    CHECK(worst < 1e-3);

    for (int i = 0; i < 1000; ++i) {
        const float mine = i % 5 == 0 ? 0 : 30 * uniform(), other = i % 7 == 0 ? 0 : 30 * uniform();
        CHECK(std::abs(mis_balance(mine, other) + mis_balance(other, mine) - (mine + other > 0 ? 1 : 0)) < 1e-6f);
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
                const BrdfTerms parts = eval_brdf_terms(m, brdf_point(m, wo, kLeastSpecular), wi);
                const Vec3 f = m.base_color * parts.diffuse + parts.specular;
                worst = std::max<double>(worst, std::abs(f.y - whole.f.y) / whole.f.y);
                worst = std::max<double>(worst, std::abs(parts.pdf - whole.filter_pdf) / whole.filter_pdf);
            }
        }
    std::printf("split BRDF: worst relative difference %.1e\n", worst);
    CHECK(worst < 1e-5);
}

// Leaving out rays of the diffuse lobe and dividing the rest by thinned_pdf() changes no mean, whatever the
// share and however small the chance of a reflection is.
void thinned_paths_are_unbiased() {
    const auto light = [](Vec3 wi) { return 1.0f + 3.0f * wi.x * wi.x + (wi.y > 0.8f ? 5.0f : 0.0f); };
    for (float metallic : {0.0f, 0.5f})
        for (float roughness : {0.2f, 0.7f}) {
            const Material m = scene::make_material({0.8f, 0.6f, 0.4f}, roughness, metallic);
            const BrdfPoint b = brdf_point(m, normalize(vec3(0.5f, -0.2f, 0.7f)), kLeastReflected);
            CHECK(b.p_spec >= kLeastReflected);
            const auto run = [&](float survival, int count, Mean& mean) {
                double traced = 0;
                for (int i = 0; i < count; ++i) {
                    const float u_lobe = uniform();
                    Vec3 value = vec3(0.0f);
                    if (u_lobe < b.p_spec || uniform() < survival) {
                        ++traced;
                        const Vec3 wi = sample_direction(b, u_lobe, uniform2());
                        if (wi.z > 0) {
                            const BrdfTerms f = eval_brdf_terms(m, b, wi);
                            const Vec3 sum = m.base_color * f.diffuse + f.specular;
                            value = sum * (light(wi) * wi.z / thinned_pdf(b, f.pdf, wi.z, survival));
                        }
                    }
                    mean.add(value);
                }
                return traced / count;
            };
            Mean all, some;
            const double full = run(1.0f, 2000000, all), share = run(0.25f, 2000000, some);
            const double n = all.n;
            const std::array<double, 3> expected = {all.sum[0] / n, all.sum[1] / n, all.sum[2] / n};
            const double z = some.z(expected) / std::sqrt(2.0);  // the expectation is as noisy at best
            std::printf("metallic %.1f roughness %.1f: %.0f%% of the rays, z = %.2f\n", metallic, roughness,
                        100 * share, z);
            CHECK(full == 1 && std::abs(share - (b.p_spec + 0.25 * (1 - b.p_spec))) < 0.01);
            CHECK(z < 4.5);
        }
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

// Regular and extra samples share the sequences of their chain. Nobody may use a number twice, neither within
// a frame nor in a later one, or the same noise would enter the history again and pass for a second opinion.
void sample_numbers_are_unique() {
    for (u32 spp : {1u, 2u, 3u, 5u})
        for (u32 parity : {0u, 1u}) {
            std::set<std::pair<u32, u32>> used;
            std::array<u32, 2> counts{};
            u32 taken = 0;
            for (u32 frame = 0; frame < 300; ++frame) {
                std::array<u32, 2> in_frame{};
                const auto take = [&](ChainSample s) {
                    CHECK(s.chain < 2u && s.index < 1u << 31);  // packed into one word together
                    CHECK(used.emplace(s.chain, s.index).second);
                    ++counts[s.chain];
                    ++in_frame[s.chain];
                    ++taken;
                };
                for (u32 k = 0; k < spp; ++k) take(regular_sample(frame * spp + k, parity));
                const u32 extra = frame % 7 == 0 ? kMaxExtraPerFrame : frame % 3;
                for (u32 k = 0; k < extra; ++k) take(extra_sample(frame, (frame + 1u) * spp, k, parity));
                // Within a frame the chains take turns, extra samples included.
                CHECK(std::max(in_frame[0], in_frame[1]) - std::min(in_frame[0], in_frame[1]) <= 1u);
            }
            CHECK(used.size() == taken);
        }
    // One sample per frame: a pixel updates one chain at a time, its four neighbours the other one, and the
    // next frame has it the other way round.
    for (u32 frame = 0; frame < 16; ++frame)
        for (u32 parity : {0u, 1u}) {
            const u32 chain = regular_sample(frame, parity).chain;
            CHECK(regular_sample(frame, parity ^ 1u).chain != chain);
            CHECK(regular_sample(frame + 1, parity).chain != chain);
            CHECK(regular_sample(frame + 2, parity).index == regular_sample(frame, parity).index + 1u);
        }
}

// With one sample per frame, the pixels that belong to a chain form one colour of a checkerboard. Every block
// of 16 neighbours on that lattice fills all elementary intervals of each decision.
void checkerboards_are_stratified() {
    for (u32 parity : {0u, 1u})
        for (u32 dimension = 0; dimension < 4; ++dimension)
            for (u32 block = 0; block < 16; ++block)
                for (u32 columns : {1u, 2u, 4u, 8u, 16u}) {
                    u32 seen = 0;
                    std::set<u32> codes;
                    for (u32 k = 0; k < 16; ++k) {
                        // x + y = 2u + parity and x - y = 2v + parity - 2^15 with (u, v) in an aligned square.
                        const u32 u = 0x4000u + 4 * (block % 4) + k % 4, v = 0x4000u + 4 * (block / 4) + k / 4;
                        const u32 x = u + v - 0x4000u + parity, y = u + 0x4000u - v;
                        CHECK(((x + y) & 1u) == parity);
                        codes.insert(morton_code_checkerboard(x, y));
                        const Sample2 s = sample_2d_chain(3, x, y, regular_sample(5, parity), 1, dimension);
                        seen |= 1u << (static_cast<u32>(s.x * static_cast<float>(columns)) * (16 / columns) +
                                       static_cast<u32>(s.y * static_cast<float>(16 / columns)));
                    }
                    CHECK(codes.size() == 16 && seen == 0xffffu);
                }
}

// Length of the mean of exp(2 pi i phase): near zero if the phases fill the circle, one if they all agree.
class Phases {
public:
    void add(double phase) {
        sum_ += std::polar(1.0, 2 * std::numbers::pi * phase);
        ++count_;
    }
    double length() const { return std::abs(sum_) / count_; }

private:
    std::complex<double> sum_;
    double count_ = 0;
};

// Whatever one decision is, the others have to be free: over the frames of one pixel as well as over the
// pixels of one frame, within a chain and between the two. Sequences that moved in step, such as rotations
// of all dimensions by the same increments, would give two uniforms a constant difference or sum.
void decisions_are_independent() {
    constexpr u32 kCount = 4096, kDimensions = 5;
    const double bound = 6 / std::sqrt(double(kCount));  // six standard deviations for independent numbers
    double worst = 0;
    for (u32 per_frame : {1u, 2u})
        for (bool over_time : {true, false}) {
            std::vector<std::vector<double>> values;  // [chain, dimension, component][sample]
            for (u32 chain = 0; chain < 2; ++chain)
                for (u32 dimension = 0; dimension < kDimensions; ++dimension) {
                    std::vector<double> xs, ys;
                    for (u32 i = 0; i < kCount; ++i) {
                        const u32 x = over_time ? 77 : 100 + i % 64, y = over_time ? 40 : 200 + i / 64;
                        const Sample2 s =
                            sample_2d_chain(9, x, y, {chain, over_time ? i : 12u}, per_frame, dimension);
                        xs.push_back(s.x);
                        ys.push_back(s.y);
                    }
                    values.push_back(std::move(xs));
                    values.push_back(std::move(ys));
                }
            for (std::size_t a = 0; a < values.size(); ++a) {
                Phases alone;
                for (double v : values[a]) alone.add(v);
                CHECK(alone.length() < bound);
                for (std::size_t b = 0; b < a; ++b) {
                    Phases difference, sum;
                    for (std::size_t i = 0; i < kCount; ++i) {
                        difference.add(values[a][i] - values[b][i]);
                        sum.add(values[a][i] + values[b][i]);
                    }
                    worst = std::max({worst, difference.length(), sum.length()});
                }
            }
        }
    std::printf("decisions in step: worst %.3f, bound %.3f\n", worst, bound);
    CHECK(worst < bound);

    // The points of an R2 set around one random offset fill the square.
    Phases difference, sum;
    for (u32 k = 0; k < 32; ++k) {
        const Sample2 p = rotate_r2({0.3f, 0.6f}, k);
        CHECK(p.x >= 0 && p.x < 1 && p.y >= 0 && p.y < 1);
        difference.add(p.x - p.y);
        sum.add(p.x + p.y);
    }
    CHECK(difference.length() < 0.1 && sum.length() < 0.1);
}

// The rays of a pixel on an edge: each has a row and a column of its own, whatever the offset, and the times
// are spread evenly without following either coordinate.
void points_in_a_pixel_are_stratified() {
    double worst = 0;
    for (u32 count : {4u, 8u, 32u, 64u})
        for (int trial = 0; trial < 200; ++trial) {
            const Sample3 u = {uniform(), uniform(), uniform()};
            std::set<int> rows, columns;
            std::vector<double> times;
            Phases steps[4];
            for (u32 k = 0; k < count; ++k) {
                const Sample3 p = sample_in_pixel(u, k);
                CHECK(p.x >= 0 && p.x < 1 && p.y >= 0 && p.y < 1 && p.z >= 0 && p.z < 1);
                columns.insert(static_cast<int>(p.x * static_cast<float>(count)));
                rows.insert(static_cast<int>(p.y * static_cast<float>(count)));
                times.push_back(p.z);
                steps[0].add(p.x - p.z);
                steps[1].add(p.x + p.z);
                steps[2].add(p.y - p.z);
                steps[3].add(p.y + p.z);
            }
            CHECK(rows.size() == count && columns.size() == count);
            std::sort(times.begin(), times.end());
            double gap = 1 - times.back() + times.front();
            for (std::size_t k = 1; k < count; ++k) gap = std::max(gap, times[k] - times[k - 1]);
            CHECK(gap < 2.0 / count);
            if (count >= 32)
                for (const Phases& p : steps) worst = std::max(worst, p.length());
        }
    std::printf("times in step with places: worst %.2f\n", worst);  // one if they were
    CHECK(worst < 0.5);
}

}  // namespace

int main() {
    alias_table();
    weighted_selection();
    packed_records();
    resampling_is_unbiased();
    cheap_target_sees_every_light();
    light_and_brdf_shares_add_up();
    split_brdf();
    thinned_paths_are_unbiased();
    samplers();
    sample_numbers_are_unique();
    checkerboards_are_stratified();
    decisions_are_independent();
    points_in_a_pixel_are_stratified();
    return test::finish();
}
