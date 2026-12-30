// Records shared by the Metal host code and its kernels, and the binding slots of wavefront.metal.
#ifndef SORA_HAL_METAL_TYPES_H
#define SORA_HAL_METAL_TYPES_H

#include "sora/shared/texture.h"
#include "sora/shared/wave_types.h"

#if defined(__METAL_VERSION__)
#include <metal_raytracing>
#define SORA_GPU_POINTER(type) device const type*
#define SORA_GPU_OUTPUT(type) device type*
#define SORA_GPU_TEXTURE metal::texture2d<float>
#define SORA_GPU_STILL_TLAS metal::raytracing::acceleration_structure<metal::raytracing::instancing>
#else
#define SORA_GPU_POINTER(type) unsigned long long  // MTLBuffer.gpuAddress
#define SORA_GPU_OUTPUT(type) unsigned long long
#define SORA_GPU_TEXTURE unsigned long long        // MTLTexture.gpuResourceID
#define SORA_GPU_STILL_TLAS unsigned long long     // MTLAccelerationStructure.gpuResourceID
#endif

namespace sora {

// Masks of rays and instances. A ray meets the instances with which it has a bit in common.
SORA_CONSTANT u32 kAllRays = 0xffu;
SORA_CONSTANT u32 kCameraRays = 1u;  // before they have met anything that scatters them
// What an instance is to shadow rays: every instance has one of these bits.
SORA_CONSTANT u32 kOpaqueRays = 2u;  // blocks them wherever they meet it
SORA_CONSTANT u32 kCutoutRays = 4u;  // may have holes, see coverage(), and blocks them elsewhere
SORA_CONSTANT u32 kPaneRays = 8u;    // lets a part of the light through, see is_pane(); may have holes, too

struct GpuInstance {
    Affine open, close;
    SORA_GPU_POINTER(Vec3) positions;
    SORA_GPU_POINTER(Vec3) normals;  // null for flat shading
    SORA_GPU_POINTER(u32) indices;
    SORA_GPU_POINTER(Vec2) uvs;  // null for (0, 0) everywhere
    u32 material;
    u32 first_light;
};
static_assert(sizeof(GpuInstance) == 136, "GpuInstance layout");

// What the texels of an image are, zero for plain numbers.
SORA_CONSTANT u32 kTexelSrgb = 1u;
SORA_CONSTANT u32 kTexelDirection = 2u;  // see direction_texel()
struct GpuTexture {
    SORA_GPU_TEXTURE image;
    SORA_GPU_TEXTURE spread;  // of normal maps with more than one level, starting with that of level 1
    u32 width, height, levels, kind;
};
static_assert(sizeof(GpuTexture) == 32, "GpuTexture layout");

// Queue lengths and indirect dispatch arguments, rewritten by the GPU for every bounce.
struct QueueState {
    u32 ray_count[2];
    u32 shadow_count;    // being filled by the current bounce
    u32 shadow_pending;  // left by the bounce before, being traced
    u32 ray_groups[3];
    u32 shadow_groups[3];
    u32 medium_groups[3];  // of the rays again, for medium()
    u32 mirror_count;  // jobs of trace_mirrors(), all of the current bounce
    u32 mirror_groups[3];
    u32 fog_count;      // shadow rays from the fog of the current bounce, one a path at most
    u32 fog_sun_count;  // FogTask, likewise
    u32 pane_count;     // of the shadow rays being traced, those that have panes to go through
    u32 fog_sun_groups[3];
    u32 pane_groups[3];
    // With kFeatureStillApart, those that may meet something that moves, of the rays and of the shadow rays being traced.
    u32 moving_ray_count, moving_shadow_count;
    u32 moving_ray_groups[3];
    u32 moving_shadow_groups[3];
    u32 pad[2];
};
static_assert(sizeof(QueueState) == 144, "QueueState layout");
// The queues that are filled from more than one thread at once, for a QueueState seen as an array.
SORA_CONSTANT u32 kShadowQueue = 2u;
SORA_CONSTANT u32 kFogQueue = 17u;
SORA_CONSTANT u32 kFogSunQueue = 18u;

// A segment that looks for light in its fog, and what the light that it finds is worth.
struct FogTask {
    Vec3 weight;
    u32 ray;
    float opacity;  // of the fog on it
};
static_assert(sizeof(FogTask) == 20 && sizeof(FogTask) <= sizeof(RayItem), "FogTask layout");

struct WaveStats {
    u32 path_rays, shadow_rays;
    u32 nan_count, inf_count;
    u32 time_mismatch_count;
    u32 light_mismatch_count;  // only with kConstantVerify
    u32 pad0, pad1;
};
static_assert(sizeof(WaveStats) == 32, "WaveStats layout");

// WaveParams, and where the pixels of the wave are listed: first_pixel is a place in there. Null if they follow each other,
// and never looked at without kConstantAdaptive.
struct GpuWave {
    u32 first_pixel, pixel_count;
    u32 first_sample, sample_count;
    SORA_GPU_POINTER(u32) pixels;
};
static_assert(sizeof(GpuWave) == 24, "GpuWave layout");

struct LightNode;    // light_tree.h
struct LightVertex;  // likewise
struct StageParams {
    u32 depth;
    u32 in_queue;  // which of the two ray queues is being consumed
    u32 shadow_segment;  // name of the shadow rays being traced, see hole_random()
    Vec3 pane_low, pane_high;  // a box around all panes, low above high without any
    // Only with kFeatureLightTree.
    SORA_GPU_POINTER(LightNode) light_tree;
    SORA_GPU_POINTER(u32) light_trails;            // by light, see light_tree_pdf()
    SORA_GPU_OUTPUT(LightVertex) light_vertices;  // of every path: the last surface that scattered it
    // Only with kFeatureStillApart.
    SORA_GPU_STILL_TLAS still_tlas;  // of what stands still
    Vec3 moving_low, moving_high;    // a box around everything else
};

// Indices of rays that some kernel is to look at again. They are kept in the queue of rays that shade() is going to fill,
// one list after the other, each with room for every path.
SORA_CONSTANT u32 kPaneList = 0u;           // of shadow rays, for shadow_panes()
SORA_CONSTANT u32 kMovingShadowList = 1u;  // likewise, for shadow_moving()
SORA_CONSTANT u32 kMovingRayList = 2u;     // for intersect_moving()
static_assert(3 * sizeof(u32) <= sizeof(RayItem), "the lists fit into a queue of rays");

SORA_CONSTANT u32 kGroupSize = 64u;
SORA_CONSTANT u32 kMediumGroupSize = 256u;  // more, as its threads share their work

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
SORA_CONSTANT u32 kBufTextures = 18u;
SORA_CONSTANT u32 kBufFog = 19u;
SORA_CONSTANT u32 kBufMedium = 20u;  // of every path: the glass it is in, by its material, or kNoMedium
SORA_CONSTANT u32 kBufStraight = 21u;  // of every path: how far it has gone straight on through panes, see layers.h
SORA_CONSTANT u32 kBufProfiles = 22u;  // EmissionProfile, by material
SORA_CONSTANT u32 kBufSky = 23u;       // SkyLights
SORA_CONSTANT u32 kBufSkyTable = 24u;  // SkyTexel
SORA_CONSTANT u32 kBufCameraMotion = 25u;  // CameraMotion
SORA_CONSTANT u32 kBufCones = 26u;  // of every path: RayCone, only with textures

SORA_CONSTANT u32 kBufAov = 27u;       // of every path: SurfaceAov, only when asked for
SORA_CONSTANT u32 kBufAovFilm = 28u;   // sums of them by pixel
// Of measure_pilot() and resolve_adaptive() alone, in places that they have no other use for.
SORA_CONSTANT u32 kBufPilot = 0u;         // sums of shown_sample() by pixel
SORA_CONSTANT u32 kBufSampleCounts = 0u;  // u32, by pixel
SORA_CONSTANT u32 kBufLightTriangles = 30u;  // LightTriangle, by light; 29 is in manifold_types.h

// Function constants of wavefront.metal: the kFeature* bits of the scene, and whether SurfaceAov is wanted.
SORA_CONSTANT u32 kConstantFeatures = 0u;
SORA_CONSTANT u32 kConstantAov = 1u;
SORA_CONSTANT u32 kConstantBlueNoise = 2u;  // is the sampler kSamplerBlueNoise?
SORA_CONSTANT u32 kConstantVerify = 3u;  // see RenderConfig::verify
SORA_CONSTANT u32 kConstantAdaptive = 4u;  // do some pixels get more samples than others?
SORA_CONSTANT u32 kConstantStandard = 0u;  // of the present shader: is kFilmStandard wanted?

// Display transform (present.metal).
struct PresentParams {
    Vec3 lut_min;
    u32 lut_size;  // entries per axis, zero for none
    Vec3 lut_max;
    float exposure_scale;
    float samples;  // the film holds the sum of this many samples per pixel
    float grain;    // strength, zero for none
    u32 seed;       // of the grain
    u32 width, height;
    u32 film;  // kFilm* of tonemap.h, zero for AgX
    u32 pad0, pad1;
};
static_assert(sizeof(PresentParams) == 64, "PresentParams layout");

}  // namespace sora

#endif
