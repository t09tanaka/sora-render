// Stateless random numbers: every value is a function of (seed, pixel, sample, dimension),
// so results do not depend on queue order, batch size or thread count.
#ifndef SORA_SHARED_RNG_H
#define SORA_SHARED_RNG_H

#include "sora/shared/platform.h"

namespace sora {

SORA_CONSTANT u32 kSamplerPcg = 0u;
SORA_CONSTANT u32 kSamplerSobol = 1u;
SORA_CONSTANT u32 kSamplerBlueNoise = 2u;  // only for sample_2d_pixel()

struct Sample2 {
    float x, y;
};
struct UInt3 {
    u32 x, y, z;
};

// Maps the top 24 bits to [0, 1); the result is always strictly below one.
SORA_HD float unit_float(u32 x) { return (float)(x >> 8) * 5.9604644775390625e-8f; }

// PCG3D (Jarzynski & Olano 2020, "Hash Functions for GPU Rendering").
SORA_HD UInt3 pcg3d(u32 x, u32 y, u32 z) {
    x = x * 1664525u + 1013904223u;
    y = y * 1664525u + 1013904223u;
    z = z * 1664525u + 1013904223u;
    x += y * z;
    y += z * x;
    z += x * y;
    x ^= x >> 16;
    y ^= y >> 16;
    z ^= z >> 16;
    x += y * z;
    y += z * x;
    z += x * y;
    UInt3 r;
    r.x = x;
    r.y = y;
    r.z = z;
    return r;
}

// Hash-based Owen scrambling (Laine & Karras 2011; Burley 2020, "Practical Hash-based Owen
// Scrambling"), using the improved permutation published by Nathan Vegdahl. This is the core of it:
// input and output are bit-reversed, so callers that chain reversals can cancel them.
SORA_HD u32 owen_scramble_reversed(u32 x, u32 seed) {
    x ^= x * 0x3d20adeau;
    x += seed;
    x *= (seed >> 16) | 1u;
    x ^= x * 0x05526c56u;
    x ^= x * 0x53a22864u;
    return x;
}
SORA_HD u32 owen_scramble(u32 x, u32 seed) {
    return reverse_bits32(owen_scramble_reversed(reverse_bits32(x), seed));
}

// Second Sobol dimension, bit-reversed; the first dimension is the bit-reversed index itself.
// Its generator matrix is Pascal's triangle modulo two: read as a polynomial, the index is
// evaluated at (1 + z), and (1 + z)^s = 1 + z^s for s a power of two gives one XOR per level.
SORA_HD u32 sobol_dim1_reversed(u32 index) {
    index ^= (index >> 16) & 0x0000ffffu;
    index ^= (index >> 8) & 0x00ff00ffu;
    index ^= (index >> 4) & 0x0f0f0f0fu;
    index ^= (index >> 2) & 0x33333333u;
    index ^= (index >> 1) & 0x55555555u;
    return index;
}
SORA_HD u32 sobol_dim1(u32 index) { return reverse_bits32(sobol_dim1_reversed(index)); }

// Two uniforms for one 2D decision. `dimension` numbers the decisions along a path. Sobol
// points are padded: each dimension pair is an independently shuffled and scrambled (0,2)
// sequence.
SORA_HD Sample2 sample_2d(u32 sampler, u32 seed, u32 pixel, u32 sample_index, u32 dimension) {
    Sample2 r;
    if (sampler == kSamplerSobol) {
        UInt3 h = pcg3d(pixel, dimension, seed);
        u32 index = owen_scramble(sample_index, h.x);
        r.x = unit_float(reverse_bits32(owen_scramble_reversed(index, h.y)));
        r.y = unit_float(reverse_bits32(owen_scramble_reversed(sobol_dim1_reversed(index), h.z)));
    } else {
        UInt3 k = pcg3d(seed, dimension, 0x9e3779b9u);
        UInt3 h = pcg3d(pixel ^ k.x, sample_index ^ k.y, k.z);
        r.x = unit_float(h.x);
        r.y = unit_float(h.y);
    }
    return r;
}

// Interleaves the low 16 bits of x and y: neighbouring pixels get neighbouring codes at every scale.
SORA_HD u32 morton_part(u32 v) {
    v &= 0xffffu;
    v = (v | (v << 8)) & 0x00ff00ffu;
    v = (v | (v << 4)) & 0x0f0f0f0fu;
    v = (v | (v << 2)) & 0x33333333u;
    return (v | (v << 1)) & 0x55555555u;
}
SORA_HD u32 morton_code(u32 x, u32 y) { return morton_part(x) | (morton_part(y) << 1); }

// The same for one colour of a checkerboard, on which the pixels form a square lattice turned by 45
// degrees. Pixels of the other colour get the codes of a neighbour.
SORA_HD u32 morton_code_checkerboard(u32 x, u32 y) { return morton_code((x + y) >> 1, (x + 0x8000u - y) >> 1); }

// Uniforms for images that will be filtered, for the decision `dimension` of sample `sample_index` of the
// pixel with Morton code `code`. Across the image, all pixels share one scrambled Sobol sequence, visited
// in Morton order (Ahmed & Wonka 2020, "Screen-Space Blue-Noise Diffusion of Monte Carlo Sampling
// Error"), so every aligned block of 2^k pixels is stratified and a spatial filter averages the error away
// faster than independent noise. Over time, a second sequence flips digits of all pixels alike, which
// stratifies the samples of each pixel and leaves the stratification of the image intact.
//
// Both sequences are shuffled and scrambled anew for every dimension. That is essential: if dimensions
// moved in step, as they would with one rotation for all, two decisions of a pixel would stay related
// forever, and integrands that depend on both would converge to a wrong value.
SORA_HD Sample2 sample_2d_screen(u32 seed, u32 code, u32 sample_index, u32 dimension) {
    UInt3 h = pcg3d(dimension, seed, 0x5bd1e995u);
    UInt3 k = pcg3d(dimension, seed, 0x9e3779b9u);
    u32 place = owen_scramble(code, h.x), step = owen_scramble(sample_index, k.x);
    Sample2 r;
    r.x = unit_float(reverse_bits32(owen_scramble_reversed(place, h.y) ^ owen_scramble_reversed(step, k.y)));
    r.y = unit_float(reverse_bits32(owen_scramble_reversed(sobol_dim1_reversed(place), h.z) ^
                                    owen_scramble_reversed(sobol_dim1_reversed(step), k.z)));
    return r;
}

// sample_2d() for the pixel `pixel` of an image `width` wide, by any of the samplers. With kSamplerBlueNoise neighbours
// get samples that complement each other, so that at 1 or 2 samples a filter leaves less noise; each pixel alone converges as with
// kSamplerSobol.
SORA_HD Sample2 sample_2d_pixel(u32 sampler, u32 seed, u32 pixel, u32 width, u32 sample_index, u32 dimension) {
    if (sampler == kSamplerBlueNoise)
        return sample_2d_screen(seed, morton_code(pixel % width, pixel / width), sample_index, dimension);
    return sample_2d(sampler, seed, pixel, sample_index, dimension);
}

// k-th point of an R2 set (Roberts 2018) that starts at `u`: cheap, well spread points around one
// random offset.
SORA_HD Sample2 rotate_r2(Sample2 u, u32 k) {
    float x = u.x + unit_float(k * 0xc13fa9a9u);
    float y = u.y + unit_float(k * 0x91e10da5u);
    Sample2 r;
    r.x = x < 1.0f ? x : x - 1.0f;
    r.y = y < 1.0f ? y : y - 1.0f;
    return r;
}

// k-th point of a set inside a pixel, with a time that belongs to it. The points are a Sobol set whose digits
// are flipped by those of `u`: any aligned run of 2^m of them has one point in each of 2^m rows and one in each
// of 2^m columns, which horizontal and vertical edges need and a rotated lattice does not promise. The time
// advances by the golden ratio, in step with neither coordinate.
struct Sample3 {
    float x, y, z;
};
SORA_HD Sample3 sample_in_pixel(Sample3 u, u32 k) {
    float z = u.z + unit_float(k * 0x9e3779b9u);
    Sample3 r;
    r.x = unit_float(reverse_bits32(k) ^ (u32)(u.x * 4294967296.0f));
    r.y = unit_float(sobol_dim1(k) ^ (u32)(u.y * 4294967296.0f));
    r.z = z < 1.0f ? z : z - 1.0f;
    return r;
}

// The samples of a pixel form two independent chains whose difference measures the noise. A sample is
// known by its chain and its number there; both together name it uniquely over a whole sequence.
struct ChainSample {
    u32 chain, index;
};
// Regular sample `number`, counted over all frames. With one per frame the chains take turns, and
// neighbours on the checkerboard, whose colour is `parity`, are at opposite ones: every frame brings
// news of both chains to every part of the image.
SORA_HD ChainSample regular_sample(u32 number, u32 parity) {
    ChainSample s;
    s.chain = (number + parity) & 1u;
    s.index = number >> 1;
    return s;
}
// Extra sample k of a frame, which may take up to kMaxExtraPerFrame of them. The chains go on taking
// turns where the regular samples stopped; `next_number` would have been the next one of those.
SORA_CONSTANT u32 kFirstExtraIndex = 1u << 24;
SORA_CONSTANT u32 kMaxExtraPerFrame = 64u;
SORA_HD ChainSample extra_sample(u32 frame, u32 next_number, u32 k, u32 parity) {
    ChainSample s;
    s.chain = (next_number + k + parity) & 1u;
    s.index = kFirstExtraIndex + frame * (kMaxExtraPerFrame / 2u) + (k >> 1);
    return s;
}
// Two uniforms for one 2D decision of such a sample in pixel (x, y). No two chains share a sequence. With
// one sample per frame, a chain meets only one colour of the checkerboard at a time, so that is the
// lattice to stratify.
SORA_HD Sample2 sample_2d_chain(u32 seed, u32 x, u32 y, ChainSample s, u32 per_frame, u32 dimension) {
    u32 stream = dimension * 4u + s.chain * 2u;
    if (per_frame == 1u && s.index < kFirstExtraIndex)
        return sample_2d_screen(seed, morton_code_checkerboard(x, y), s.index, stream + ((x + y) & 1u));
    return sample_2d_screen(seed, morton_code(x, y), s.index, stream);
}

}  // namespace sora

#endif
