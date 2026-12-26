// Compile-only check that the shared headers are valid CUDA device code. Needs no CUDA toolkit.
#ifndef __CUDA__
#error "compile this file with -x cuda"
#endif
#include "sora/shared/coverage.h"
#include "sora/shared/film.h"
#include "sora/shared/filter.h"
#include "sora/shared/restir.h"
#include "sora/shared/tonemap.h"

__attribute__((device)) float use_shared_headers(sora::Material m, sora::Vec3 wo, sora::u32 i) {
    const sora::Sample2 u = sora::sample_2d(sora::kSamplerSobol, 1u, i, i, 0u);
    const sora::BrdfSample s = sora::sample_brdf(m, wo, u.x, u);
    const sora::Vec3 c = sora::tonemap_agx(s.weight * sora::roulette_survival(s.weight, 4u), 1.0f);
    return sora::luminance(c) * sora::mis_power(s.pdf, u.y);
}

__attribute__((device)) float use_fast_headers(sora::ShadingPoint x, sora::LightTriangle light, sora::u32 i) {
    const sora::Sample2 u = sora::sample_2d_chain(1u, i, i, sora::regular_sample(i, 0u), 1u, 0u);
    const sora::LightContribution c = sora::light_contribution(x, light, u.x, u.y, 32.0f);
    const float target = sora::light_target(sora::target_point(x), light, u.x, u.y, 32.0f);
    const sora::Selection s = sora::select(sora::begin_selection(u.x), target);
    const sora::Vec3 n = sora::unpack_normal(sora::pack_normal(x.normal));
    const sora::Vec3 d = sora::film_grain(c.specular + n, 0.1f, 1u, i, i, 1080u);
    const float area = sora::crossing_area(sora::cross_row(u.x, 0.0f, u.y, 1.0f));
    return sora::contribution_weight(s.sum, target) * sora::chain_distance2(d, area);
}
