// Stateless random numbers: every value is a function of (seed, pixel, sample, dimension),
// so results do not depend on queue order, batch size or thread count.
#ifndef SORA_SHARED_RNG_H
#define SORA_SHARED_RNG_H

#include "sora/shared/platform.h"

namespace sora {

SORA_CONSTANT u32 kSamplerPcg = 0u;
SORA_CONSTANT u32 kSamplerSobol = 1u;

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

// Uniforms for images that will be filtered. All pixels share one scrambled Sobol sequence, visited
// in Morton order (Ahmed & Wonka 2020, "Screen-Space Blue-Noise Diffusion of Monte Carlo Sampling
// Error"), so every aligned 2^k pixel block is stratified and a spatial filter averages the error
// away faster than independent noise. Successive samples of a pixel are rotated by the R2 sequence
// (Roberts 2018), which does the same for the temporal average.
SORA_HD Sample2 sample_2d_screen(u32 seed, u32 morton, u32 sample_index, u32 dimension) {
    UInt3 h = pcg3d(dimension, seed, 0x5bd1e995u);
    u32 index = owen_scramble(morton, h.x);
    u32 x = reverse_bits32(owen_scramble_reversed(index, h.y));
    u32 y = reverse_bits32(owen_scramble_reversed(sobol_dim1_reversed(index), h.z));
    Sample2 r;
    r.x = unit_float(x + sample_index * 0xc13fa9a9u);
    r.y = unit_float(y + sample_index * 0x91e10da5u);
    return r;
}

// k-th point of an R2 set that starts at `u`: cheap, well spread points around one random offset.
SORA_HD Sample2 rotate_r2(Sample2 u, u32 k) {
    float x = u.x + unit_float(k * 0xc13fa9a9u);
    float y = u.y + unit_float(k * 0x91e10da5u);
    Sample2 r;
    r.x = x < 1.0f ? x : x - 1.0f;
    r.y = y < 1.0f ? y : y - 1.0f;
    return r;
}

}  // namespace sora

#endif
