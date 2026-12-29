// Last step of both integrators: the scene-linear image, its mean luminance and the 8-bit image for
// display. The look (LUT and grain) is part of the latter only.
#include <metal_stdlib>

#include "hal/metal/metal_types.h"
#include "sora/shared/film.h"
#include "sora/shared/optics.h"
#include "sora/shared/tonemap.h"

using namespace sora;

// Kernels of their own, although it is a single branch: one more in these moves the code of the integrators in the memory of
// the GPU, which cost the path tracer 0.3%.
constant bool kStandard [[function_constant(kConstantStandard)]];

static Vec3 displayed(constant PresentParams& p, Vec3 c) {
    return kStandard ? tonemap_standard(c, p.exposure_scale) : photographic_transform(p.film, c, p.exposure_scale);
}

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
    Vec3 d = displayed(p, c);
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

// --- Optics ----------------------------------------------------------------------------------------
// Only run when the look asks for them, after present(), whose 8-bit image develop() then replaces. The linear
// image is read, never written.

struct Level {
    device const Vec3* pixels;
    u32 w, h;
    u32 width() const { return w; }
    u32 height() const { return h; }
    Vec3 at(int x, int y) const {
        return pixels[u32(metal::clamp(y, 0, int(h) - 1)) * w + u32(metal::clamp(x, 0, int(w) - 1))];
    }
};

// Level k of the glow pyramid, whose levels follow one another in one buffer.
static u32 glow_offset(constant OpticsParams& p, u32 k) {
    u32 offset = 0u;
    for (u32 i = 0u; i < k; ++i) offset += glow_side(p.width, i) * glow_side(p.height, i);
    return offset;
}
static Level glow_level(constant OpticsParams& p, device const Vec3* glow, u32 k) {
    return {glow + glow_offset(p, k), glow_side(p.width, k), glow_side(p.height, k)};
}

kernel void optics_extract(constant OpticsParams& p [[buffer(0)]],
                           device const Vec3* linear [[buffer(1)]],
                           device Vec3* glow [[buffer(2)]],
                           metal::uint2 g [[thread_position_in_grid]]) {
    const Level picture = {linear, p.width, p.height};
    glow[g.y * glow_side(p.width, 0u) + g.x] = glow_extract(picture, g.x, g.y, p.threshold);
}

kernel void optics_down(constant OpticsParams& p [[buffer(0)]],
                        device Vec3* glow [[buffer(2)]],
                        constant u32& k [[buffer(3)]],
                        metal::uint2 g [[thread_position_in_grid]]) {
    glow[glow_offset(p, k) + g.y * glow_side(p.width, k) + g.x] = glow_down(glow_level(p, glow, k - 1u), g.x, g.y);
}

kernel void optics_up(constant OpticsParams& p [[buffer(0)]],
                      device Vec3* glow [[buffer(2)]],
                      constant u32& k [[buffer(3)]],
                      metal::uint2 g [[thread_position_in_grid]]) {
    const u32 i = glow_offset(p, k) + g.y * glow_side(p.width, k) + g.x;
    glow[i] = glow_up(glow_level(p, glow, k + 1u), Vec3(glow[i]), g.x, g.y);
}

kernel void develop(constant PresentParams& p [[buffer(0)]],
                    constant OpticsParams& o [[buffer(1)]],
                    device const Vec3* linear [[buffer(2)]],
                    device const Vec3* glow [[buffer(3)]],
                    device metal::uchar4* rgba [[buffer(4)]],
                    device const Vec3* lut [[buffer(5)]],
                    u32 i [[thread_position_in_grid]]) {
    const Level picture = {linear, o.width, o.height};
    const Level bloom = o.levels > 0u ? glow_level(o, glow, 0u) : picture;
    const Level halo = o.levels > 1u ? glow_level(o, glow, 1u) : bloom;
    const Vec3 c = optics_pixel(o, picture, bloom, halo, i % o.width, i / o.width);
    Vec3 d = displayed(p, c);
    if (p.lut_size > 0u) d = look_up(p, lut, d);
    if (p.grain > 0.0f) d = film_grain(d, p.grain, p.seed, i % p.width, i / p.width, p.height);
    rgba[i] = metal::uchar4(quantize_unorm8(d.x), quantize_unorm8(d.y), quantize_unorm8(d.z), 255);
}
