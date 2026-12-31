// Adaptive sampling of the path tracer: which pixels get more samples than others, without moving the mean of any.
//
// Every pixel q first takes the same few samples X_q1 .. X_qm, the pilot. A pixel p then ends up with n_p >= m samples and
// shows their plain mean. That would be biased if p had a say in n_p: a pixel that sees a rare bright path by luck would
// ask for more samples, which water it down, and one that misses it would stop, too dark. So p does not:
//
//     n_p = f({X_q : q in ring(p)}),  p not in ring(p),  decided once, after the pilot.
//
// Random numbers are a hash of (pixel, dimension, seed), so what other pixels have drawn says nothing about X_p, neither
// about the pilot of p nor about the samples it has yet to take. Hence for every n
//
//     E[mean of p | n_p = n] = E[1/n * sum of X_pi over i <= n] = 1/n * n * mu_p = mu_p,
//
// as each point of a scrambled Sobol sequence is uniform by itself, however the points of one pixel depend on each other.
// The mean over n is mu_p as well: no bias, in any pixel, for any f. It takes that
//   - neighbours are independent: not so with kSamplerBlueNoise, which is refused;
//   - nobody looks twice: the later samples of q depend on n_q, and that on the pilot of p, so a second decision for p made
//     with them would let p take part after all.
#ifndef SORA_SHARED_ADAPTIVE_H
#define SORA_SHARED_ADAPTIVE_H

#include "sora/shared/tonemap.h"

namespace sora {

SORA_CONSTANT int kGuideRadius = 3;  // the ring of a pixel is the square of 7 x 7 around it, without itself
// Extra samples come in blocks of this size: multiples of four, or of two after a shorter pilot, which keeps the points of a
// pixel in aligned blocks of their Sobol sequence, and at most about 32 different numbers of them, as each needs waves of
// its own.
SORA_HD u32 adaptive_step(u32 least, u32 most) { return (least < 4u ? 2u : 4u) * ((most - least + 63u) / 64u); }

// How bright a sample would be if it were a pixel, 0 to 1. Noise counts as it is seen that way: a very bright path does not
// draw all samples to itself, and shadows get theirs. Samples that are not finite count as black, as in the film.
SORA_HD float shown_sample(Vec3 radiance, float exposure_scale) {
    if (is_nan_bits(radiance.x) || is_nan_bits(radiance.y) || is_nan_bits(radiance.z) || is_inf_bits(radiance.x) ||
        is_inf_bits(radiance.y) || is_inf_bits(radiance.z))
        return 0.0f;
    return luminance(display_transform(0u, radiance, exposure_scale));
}

// Sums over the ring of a pixel, of the means of its pilots by shown_sample().
struct RingSums {
    float mean, mean2;
};
SORA_HD RingSums add_neighbour(RingSums r, float mean) {
    r.mean += mean;
    r.mean2 += mean * mean;
    return r;
}

// Variance that the samples of a pixel are taken to have, from `neighbours` pilots of `samples` each: as if whatever sets the
// means of neighbours apart were noise. Where the image is flat, it is. Unlike the variance within pixels, it does not count
// what the well spread points of a pixel even out, as they do at edges. And detail counts as well, noisy or not: that is
// where noise does the most harm once a denoiser has to tell the two apart, and where thin edges are easy to miss.
SORA_HD float ring_variance(RingSums r, u32 neighbours, u32 samples) {
    const float n = (float)neighbours, mean = r.mean / n;
    return f_max(r.mean2 / n - mean * mean, 0.0f) * (float)samples;
}

// Samples of a pixel whose samples have the variance `variance`: enough for a standard error of `threshold`, if `most`
// allow that.
SORA_HD u32 adaptive_samples(float variance, float threshold, u32 least, u32 most) {
    const float wanted = variance / (threshold * threshold);  // infinite or NaN for a threshold of zero
    if (wanted <= (float)least) return least;
    if (!(wanted < (float)most)) return most;
    const u32 step = adaptive_step(least, most);
    const u32 samples = least + ((u32)wanted - least) / step * step + step;
    return samples < most ? samples : most;
}

}  // namespace sora

#endif
