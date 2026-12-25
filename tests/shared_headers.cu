// Compile-only check that the shared headers are valid CUDA device code. Needs no CUDA toolkit.
#ifndef __CUDA__
#error "compile this file with -x cuda"
#endif
#include "sora/shared/tonemap.h"
#include "sora/shared/wave_types.h"

__attribute__((device)) float use_shared_headers(sora::Material m, sora::Vec3 wo, sora::u32 i) {
    const sora::Sample2 u = sora::sample_2d(sora::kSamplerSobol, 1u, i, i, 0u);
    const sora::BrdfSample s = sora::sample_brdf(m, wo, u.x, u);
    const sora::Vec3 c = sora::tonemap_agx(s.weight * sora::roulette_survival(s.weight, 4u), 1.0f);
    return sora::luminance(c) * sora::mis_power(s.pdf, u.y);
}
