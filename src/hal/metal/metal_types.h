// Records and binding slots shared by metal_backend.mm and wavefront.metal only.
#ifndef SORA_HAL_METAL_TYPES_H
#define SORA_HAL_METAL_TYPES_H

#include "sora/shared/wave_types.h"

#if defined(__METAL_VERSION__)
#define SORA_GPU_POINTER(type) device const type*
#else
#define SORA_GPU_POINTER(type) unsigned long long  // MTLBuffer.gpuAddress
#endif

namespace sora {

struct GpuInstance {
    Affine open, close;
    SORA_GPU_POINTER(Vec3) positions;
    SORA_GPU_POINTER(Vec3) normals;  // null for flat shading
    SORA_GPU_POINTER(u32) indices;
    u32 material;
    u32 first_light;
};
static_assert(sizeof(GpuInstance) == 128, "GpuInstance layout");

// Queue lengths and indirect dispatch arguments, rewritten by the GPU for every bounce.
struct QueueState {
    u32 ray_count[2];
    u32 shadow_count;
    u32 pad;
    u32 ray_groups[3];
    u32 shadow_groups[3];
    u32 pad2[2];
};
static_assert(sizeof(QueueState) == 48, "QueueState layout");

struct WaveStats {
    u32 path_rays, shadow_rays;
    u32 nan_count, inf_count;
    u32 time_mismatch_count;
    u32 pad0, pad1, pad2;
};
static_assert(sizeof(WaveStats) == 32, "WaveStats layout");

struct StageParams {
    u32 depth;
    u32 in_queue;  // which of the two ray queues is being consumed
};

SORA_CONSTANT u32 kGroupSize = 64u;

SORA_CONSTANT u32 kBufFrame = 0u;
SORA_CONSTANT u32 kBufWave = 1u;
SORA_CONSTANT u32 kBufStage = 2u;
SORA_CONSTANT u32 kBufTime = 3u;
SORA_CONSTANT u32 kBufThroughput = 4u;
SORA_CONSTANT u32 kBufRadiance = 5u;
SORA_CONSTANT u32 kBufBsdfPdf = 6u;
SORA_CONSTANT u32 kBufRaysIn = 7u;
SORA_CONSTANT u32 kBufRaysOut = 8u;
SORA_CONSTANT u32 kBufHits = 9u;
SORA_CONSTANT u32 kBufShadows = 10u;
SORA_CONSTANT u32 kBufQueues = 11u;
SORA_CONSTANT u32 kBufStats = 12u;
SORA_CONSTANT u32 kBufInstances = 13u;
SORA_CONSTANT u32 kBufMaterials = 14u;
SORA_CONSTANT u32 kBufLights = 15u;
SORA_CONSTANT u32 kBufTlas = 16u;
SORA_CONSTANT u32 kBufFilm = 17u;
SORA_CONSTANT u32 kBufLinear = 18u;
SORA_CONSTANT u32 kBufRgba = 19u;

}  // namespace sora

#endif
