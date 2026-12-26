// Last step of both integrators: the scene-linear image, its mean luminance and the 8-bit image for
// display. The look (LUT and grain) is part of the latter only.
#include <metal_stdlib>

#include "hal/metal/metal_types.h"
#include "sora/shared/film.h"
#include "sora/shared/tonemap.h"

using namespace sora;

static Vec3 look_up(constant PresentParams& p, device const Vec3* lut, Vec3 color) {
    const u32 n = p.lut_size;
    const LutAxis x = lut_axis(color.x, p.lut_min.x, p.lut_max.x, n);
    const LutAxis y = lut_axis(color.y, p.lut_min.y, p.lut_max.y, n);
    const LutAxis z = lut_axis(color.z, p.lut_min.z, p.lut_max.z, n);
    device const Vec3* c = lut + (z.index * n + y.index) * n + x.index;
    return lut_trilinear(c[0], c[1], c[n], c[n + 1u], c[n * n], c[n * n + 1u], c[n * n + n], c[n * n + n + 1u],
                         x.fraction, y.fraction, z.fraction);
}

// `film` and `linear` may be the same buffer.
kernel void present(constant PresentParams& p [[buffer(0)]],
                    device const Vec3* film [[buffer(1)]],
                    device Vec3* linear [[buffer(2)]],
                    device metal::uchar4* rgba [[buffer(3)]],
                    device float* sums [[buffer(4)]],
                    device const Vec3* lut [[buffer(5)]],
                    threadgroup float* partial_sums [[threadgroup(0)]],
                    u32 lane [[thread_index_in_threadgroup]],
                    u32 simd_group [[simdgroup_index_in_threadgroup]],
                    u32 simd_groups [[simdgroups_per_threadgroup]],
                    u32 group [[threadgroup_position_in_grid]],
                    u32 i [[thread_position_in_grid]]) {
    const Vec3 c = Vec3(film[i]) / p.samples;
    linear[i] = c;
    Vec3 d = tonemap_agx(c, p.exposure_scale);
    if (p.lut_size > 0u) d = look_up(p, lut, d);
    if (p.grain > 0.0f) d = film_grain(d, p.grain, p.seed, i % p.width, i / p.width, p.height);
    rgba[i] = metal::uchar4(quantize_unorm8(d.x), quantize_unorm8(d.y), quantize_unorm8(d.z), 255);

    // One sum per threadgroup; the host adds them up in double precision.
    const float sum = metal::simd_sum(luminance(c));
    if (metal::simd_is_first()) partial_sums[simd_group] = sum;
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    if (lane != 0u) return;
    float total = 0.0f;
    for (u32 k = 0; k < simd_groups; ++k) total += partial_sums[k];
    sums[group] = total;
}
