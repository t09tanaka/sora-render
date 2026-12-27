// What the Metal kernels need for light samples by way of mirrors, see sora/shared/manifold.h.
#ifndef SORA_HAL_MANIFOLD_TYPES_H
#define SORA_HAL_MANIFOLD_TYPES_H

#include "hal/metal/metal_types.h"
#include "sora/shared/manifold.h"

#if defined(__METAL_VERSION__)
#define SORA_GPU_OUTPUT(type) device type*
#else
#define SORA_GPU_OUTPUT(type) unsigned long long
#endif

namespace sora {

struct GpuMirrors {
    SORA_GPU_POINTER(MirrorNode) nodes;
    SORA_GPU_POINTER(MirrorTriangle) triangles;
    SORA_GPU_POINTER(MirrorInstance) instances;
    SORA_GPU_OUTPUT(MirrorPath) paths;
    SORA_GPU_OUTPUT(MirrorJob) jobs;
    MirrorLights lights;
};
static_assert(sizeof(GpuMirrors) == 56, "GpuMirrors layout");

SORA_CONSTANT u32 kBufMirrors = 29u;
SORA_CONSTANT u32 kMirrorCount = 13u;  // QueueState::mirror_count, for a queue seen as an array

}  // namespace sora

#endif
