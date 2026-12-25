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

SORA_HD u32 reverse_bits32(u32 x) {
    x = (x << 16) | (x >> 16);
    x = ((x & 0x00ff00ffu) << 8) | ((x & 0xff00ff00u) >> 8);
    x = ((x & 0x0f0f0f0fu) << 4) | ((x & 0xf0f0f0f0u) >> 4);
    x = ((x & 0x33333333u) << 2) | ((x & 0xccccccccu) >> 2);
    x = ((x & 0x55555555u) << 1) | ((x & 0xaaaaaaaau) >> 1);
    return x;
}

// Hash-based Owen scrambling (Laine & Karras 2011; Burley 2020, "Practical Hash-based Owen
// Scrambling"), using the improved permutation published by Nathan Vegdahl.
SORA_HD u32 owen_scramble(u32 x, u32 seed) {
    x = reverse_bits32(x);
    x ^= x * 0x3d20adeau;
    x += seed;
    x *= (seed >> 16) | 1u;
    x ^= x * 0x05526c56u;
    x ^= x * 0x53a22864u;
    return reverse_bits32(x);
}

// Second Sobol dimension; the first is the bit-reversed index.
SORA_HD u32 sobol_dim1(u32 index) {
    u32 result = 0u;
    for (u32 v = 0x80000000u; index != 0u; index >>= 1, v ^= v >> 1) {
        if ((index & 1u) != 0u) result ^= v;
    }
    return result;
}

// Two uniforms for one 2D decision. `dimension` numbers the decisions along a path. Sobol
// points are padded: each dimension pair is an independently shuffled and scrambled (0,2)
// sequence.
SORA_HD Sample2 sample_2d(u32 sampler, u32 seed, u32 pixel, u32 sample_index, u32 dimension) {
    Sample2 r;
    if (sampler == kSamplerSobol) {
        UInt3 h = pcg3d(pixel, dimension, seed);
        u32 index = owen_scramble(sample_index, h.x);
        r.x = unit_float(owen_scramble(reverse_bits32(index), h.y));
        r.y = unit_float(owen_scramble(sobol_dim1(index), h.z));
    } else {
        UInt3 k = pcg3d(seed, dimension, 0x9e3779b9u);
        UInt3 h = pcg3d(pixel ^ k.x, sample_index ^ k.y, k.z);
        r.x = unit_float(h.x);
        r.y = unit_float(h.y);
    }
    return r;
}

}  // namespace sora

#endif
