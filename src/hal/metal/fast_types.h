// Records and binding slots shared by metal_fast.mm and the fast_*.metal kernels.
#ifndef SORA_HAL_FAST_TYPES_H
#define SORA_HAL_FAST_TYPES_H

#if !defined(__METAL_VERSION__)
#include <cstdint>
#endif

#include "hal/metal/metal_types.h"
#include "sora/shared/restir.h"

#if defined(__METAL_VERSION__)
#define SORA_GPU_BUFFER(type) device type*
#else
#define SORA_GPU_BUFFER(type) unsigned long long  // MTLBuffer.gpuAddress
#endif

namespace sora {

// --- G-buffer: the surface behind the centre of each pixel, four planes of 16 bytes -------------

struct SurfacePosition {
    Vec3 position;  // world space
    float depth;    // along the view axis; zero where the ray left the scene
};
struct SurfaceIdentity {
    u32 shading_normal, geometric_normal;  // octahedral, towards the viewer
    u32 instance;
    u32 material;  // kSeenFromFront is set on the front side
};
struct SurfaceMaterial {
    Vec3 albedo;
    u32 roughness_metallic;  // two unorm16
};
struct SurfaceMotion {
    float x, y;            // film position of the same surface point in the previous frame
    float previous_depth;  // its depth there; zero when it has no previous position
    float shutter_t;       // time at which the surface was hit, or kAnyTime if it stands still
};
static_assert(sizeof(SurfacePosition) == 16 && sizeof(SurfaceIdentity) == 16, "G-buffer layout");
static_assert(sizeof(SurfaceMaterial) == 16 && sizeof(SurfaceMotion) == 16, "G-buffer layout");
SORA_CONSTANT u32 kSeenFromFront = 0x80000000u;
SORA_CONSTANT float kAnyTime = -1.0f;

// Where the surface of a pixel was in the previous frame's buffers.
struct Track {
    u32 nearest;    // pixel whose centre is closest, kNoHit when the surface was not visible
    u32 taps;       // which of the four surrounding pixels show the same surface, one bit each
    float samples;  // accumulated there, both chains together
    float wanted;   // samples this pixel needs on top of the regular ones
};

// --- Light transport ----------------------------------------------------------------------------

// Object-to-world transform of an instance one frame ago.
struct PreviousTransform {
    Affine open, close;
    u32 instance;  // its index in the previous frame, kNoHit if it is new or was deformed
};
struct LightMotion {
    Vec3 v0, edge1, edge2;  // change over the shutter interval
};

// Result of one path. Radiance that arrives along the first scattered ray is multiplied by the two
// weights, which split it into the diffuse signal (without albedo) and the specular signal.
struct PathSlot {
    Vec3 diffuse;
    float diffuse_weight;
    Vec3 specular;
    float specular_nearness;  // sum of luminance times nearness() of what is reflected
    Vec3 specular_weight;
    u32 pixel;
    u32 sample;           // number of the sample within the pixel, over the whole sequence
    float first_nearness;  // of the first scattered ray's hit
    Vec3 arrived;          // radiance that came along the first scattered ray
    float shutter_t;       // every ray of the path sees the world at this time
};
static_assert(sizeof(PathSlot) == 72, "PathSlot layout");

struct PathRay {
    Vec3 origin;
    u32 slot;
    Vec3 direction;
    float brdf_pdf;
    Vec3 throughput;  // since the first scattered ray
    u32 key;          // seed of the path's random numbers
};
static_assert(sizeof(PathRay) == 48, "PathRay layout");

// Where a PathRay ended.
struct PathHit {
    float distance;
    u32 instance;  // kNoHit on a miss
    u32 primitive;
    float b1, b2;
    u32 pad0, pad1, pad2;
};
static_assert(sizeof(PathHit) == 32, "PathHit layout");

// A light sample waiting for its visibility; if nothing is in the way, its radiance arrives along the
// first scattered ray of the path in `slot`.
struct ShadowRay {
    Vec3 origin;
    u32 slot;
    Vec3 direction;
    float distance;
    Vec3 radiance;
    float shutter_t;
};
static_assert(sizeof(ShadowRay) == 48, "ShadowRay layout");

struct SlotRange {
    u32 first, count;
};

// --- Denoiser -------------------------------------------------------------------------------------

// The samples form two independent chains, A and B, that never exchange data. Half their difference
// is an unbiased estimate of the noise in their mean, however correlated each chain is in time.
struct ChainPair {
    Vec3 a;
    float count_a;
    Vec3 b;
    float count_b;
};
struct Accumulated {
    ChainPair diffuse, specular;
    float nearness;         // of what the surface reflects, weighted by luminance
    float nearness_weight;
    float pad0, pad1;
};
static_assert(sizeof(Accumulated) == 80, "Accumulated layout");

// One pixel of both signals while they are filtered. The chains stay apart until the end: only what
// both agree on counts as an edge. In half precision, scaled by FastParams::signal_scale so that the
// brightest light of the scene has room above it; the result is assembled in single precision.
struct FilteredSignal {
#if defined(__METAL_VERSION__)
    metal::packed_half3 diffuse_a;
    half diffuse_deviation;  // noise of one chain: root of the variance summed over RGB
    metal::packed_half3 diffuse_b;
    half specular_deviation;
    metal::packed_half3 specular_a;
    half share_a;  // of chain A in the final mean
    metal::packed_half3 specular_b;
    half pad0;
#else
    std::uint16_t bits[16];
#endif
};
static_assert(sizeof(FilteredSignal) == 32, "FilteredSignal layout");

// How hard a pixel is: relative variance that one sample would leave after filtering, for each signal.
// Divided by the variance that is acceptable it gives the number of samples the pixel needs.
struct Demand {
    float diffuse, specular;
};

// Difference between the new and the accumulated diffuse light over one tile, relative to the latter.
struct TileChange {
    float count;      // pixels compared
    float sum;        // of their differences
    float new_noise;  // variance of that sum, judged by the new samples
    float old_noise;  // the same judged by the history, which has met the rare bright paths as well
    float samples;    // new ones per chain, summed over the pixels
    float pad0, pad1, pad2;
};
SORA_CONSTANT u32 kChangeTile = 8u;  // pixels along one side, one threadgroup

struct FilterGuide {
    float depth;  // zero marks pixels that have nothing to filter
    u32 normal;
    u32 surface;  // instance and side; signals never mix across different values
    u32 lobe;     // two unorm16: roughness, and the size of the reflection's own blur, see kMaxLobe
};
SORA_CONSTANT float kMaxLobe = 256.0f;  // pixels

// --- Settings -------------------------------------------------------------------------------------

// Light samples. RIS picks one of many candidates by its unshadowed contribution. One BRDF sample
// competes with the light samples for the same light; its weight must not depend on where the
// candidates come from, so all of them count as kLightShare samples.
SORA_CONSTANT u32 kLightCandidates = 16u;   // of each reservoir at the first hit
SORA_CONSTANT u32 kBounceCandidates = 32u;  // of the extra samples, and at every later hit
SORA_CONSTANT float kLightShare = 32.0f;
SORA_CONSTANT u32 kSpatialNeighbors = 2u;
SORA_CONSTANT float kSpatialRadius = 20.0f;  // pixels
SORA_CONSTANT float kReservoirCap = 20.0f;   // M_max, candidates that a reused reservoir may stand for

// Accumulated samples that the history may stand for, in each chain. Reflections keep almost none:
// they move in ways that motion vectors only approximate.
SORA_CONSTANT float kDiffuseMemory = 32.0f;
SORA_CONSTANT float kSpecularMemory = 1.0f;

// Adaptive sampling. A pixel gets as many samples as bring its relative variance after filtering down
// to kGoodVariance, judged by what the previous frame left there.
SORA_CONSTANT float kGoodVariance = 0.0005f;
SORA_CONSTANT float kMaxExtraSamples = 32.0f;
SORA_CONSTANT u32 kFirstFrameSamples = 64u;  // without any history
SORA_CONSTANT u32 kRevealedSamples = 16u;    // for a surface that has just come into view

// Edge-stopping functions of the wavelet filter.
SORA_CONSTANT u32 kWaveletPasses = 5u;
SORA_CONSTANT float kDiffuseEdge = 3.0f;    // colour difference, in standard deviations of the noise
SORA_CONSTANT float kSpecularEdge = 2.5f;
SORA_CONSTANT float kNormalPower = 64.0f;
SORA_CONSTANT float kPlaneTolerance = 0.005f;  // distance from the tangent plane, relative to the depth
SORA_CONSTANT float kFilteredPixels = 200.0f;  // that the filter averages, roughly

// Primary rays for pixels that show more than one surface.
SORA_CONSTANT u32 kEdgeRays = 8u;
SORA_CONSTANT u32 kMovingEdgeRays = 32u;  // in scenes with motion blur
SORA_CONSTANT u32 kOutlineRays = 128u;    // where the outline of a light passes

// --- Parameters -----------------------------------------------------------------------------------

SORA_CONSTANT u32 kFastTemporalReuse = 1u;
SORA_CONSTANT u32 kFastSpatialReuse = 2u;
SORA_CONSTANT u32 kFastHistory = 4u;  // the buffers of the previous frame are valid
SORA_CONSTANT u32 kFastDenoise = 8u;  // accumulate, filter and take extra samples

struct FastParams {
    CameraBasis camera, previous_camera;
    Vec3 environment;
    float signal_scale;  // from radiance to the units of FilteredSignal
    u32 width, height;
    u32 seed;
    u32 frame;  // within the sequence
    // Numbers of the first regular and the first extra sample of this frame. Even numbers belong to
    // chain A, odd ones to chain B; none is used twice in a sequence.
    u32 first_sample, first_extra;
    u32 spp, max_bounces;
    u32 light_count;
    u32 flags;
    u32 fresh_samples;   // that a pixel without history gets
    u32 extra_capacity;  // path slots for the extra samples of a frame with history
};

struct FastPass {
    // Extra samples of this round. Those of a frame with history fit into one round, next to the
    // regular samples; a first frame takes several rounds and reuses all slots.
    u32 round;
    u32 first_slot;
    u32 earlier;  // extra samples per pixel that earlier rounds have taken
    u32 at_most;  // per pixel in this round

    u32 depth;  // scattering events so far
    u32 in_queue;

    u32 step;    // of the wavelet filter
    u32 source;  // which of the two signal buffers is read
};

struct FastCounters {
    u32 ray_count[2];
    u32 shadow_count;    // being filled by the current bounce
    u32 shadow_pending;  // left by the bounce before, being traced
    u32 ray_groups[3];
    u32 shadow_groups[3];
    u32 extra_count;
    u32 extra_groups[3];
    u32 edge_count;
    u32 edge_groups[3];
    u32 wanted_samples;  // sum of Track::wanted
    u32 path_rays, shadow_rays;
    u32 nan_count, inf_count;
    u32 time_mismatch_count;
    u32 extra_samples;  // over all rounds
    u32 pad0, pad1, pad2;
};
static_assert(sizeof(FastCounters) == 112, "FastCounters layout");
// Kernels see FastCounters as an array of atomics, with these indices.
SORA_CONSTANT u32 kRayCount = 0u;  // and the next one
SORA_CONSTANT u32 kShadowCount = 2u;
SORA_CONSTANT u32 kShadowPending = 3u;
SORA_CONSTANT u32 kExtraCount = 10u;
SORA_CONSTANT u32 kEdgeCount = 14u;
SORA_CONSTANT u32 kWantedSamples = 18u;
SORA_CONSTANT u32 kPathRays = 19u;
SORA_CONSTANT u32 kShadowRays = 20u;
SORA_CONSTANT u32 kNanCount = 21u;
SORA_CONSTANT u32 kInfCount = 22u;
SORA_CONSTANT u32 kTimeMismatchCount = 23u;

struct FastBindings {
    SORA_GPU_POINTER(GpuInstance) instances;
    SORA_GPU_POINTER(PreviousTransform) previous_transforms;
    SORA_GPU_POINTER(Material) materials;
    SORA_GPU_POINTER(LightItem) light_items;
    SORA_GPU_POINTER(LightTriangle) lights;
    SORA_GPU_POINTER(LightMotion) light_motion;

    SORA_GPU_BUFFER(SurfacePosition) positions;
    SORA_GPU_BUFFER(SurfaceIdentity) identities;
    SORA_GPU_BUFFER(SurfaceMaterial) surface_materials;
    SORA_GPU_BUFFER(SurfaceMotion) motion;
    SORA_GPU_BUFFER(Track) tracks;
    SORA_GPU_POINTER(SurfacePosition) previous_positions;
    SORA_GPU_POINTER(SurfaceIdentity) previous_identities;

    SORA_GPU_BUFFER(Reservoir) initial_reservoirs;  // chain A, then chain B
    SORA_GPU_BUFFER(Reservoir) reservoirs;
    SORA_GPU_POINTER(Reservoir) previous_reservoirs;

    SORA_GPU_BUFFER(PathSlot) slots;  // spp per pixel, then the extra samples
    SORA_GPU_BUFFER(SlotRange) extra_ranges;
    SORA_GPU_BUFFER(PathRay) rays[2];
    SORA_GPU_BUFFER(PathHit) hits;
    SORA_GPU_BUFFER(ShadowRay) shadow_rays;

    SORA_GPU_BUFFER(Accumulated) sums;
    SORA_GPU_BUFFER(Accumulated) history;
    SORA_GPU_POINTER(Accumulated) previous_history;
    SORA_GPU_BUFFER(TileChange) tiles;
    SORA_GPU_BUFFER(float) history_limits;  // per tile, in samples per chain
    SORA_GPU_BUFFER(Demand) demand;
    SORA_GPU_POINTER(Demand) previous_demand;
    SORA_GPU_BUFFER(FilterGuide) guides;
    SORA_GPU_BUFFER(FilteredSignal) signals[2];
    SORA_GPU_BUFFER(u32) edges;  // pixels that show more than one surface
    SORA_GPU_BUFFER(u32) marks;
    SORA_GPU_BUFFER(Vec3) linear;
};

SORA_CONSTANT u32 kFastBufParams = 0u;
SORA_CONSTANT u32 kFastBufBindings = 1u;
SORA_CONSTANT u32 kFastBufPass = 2u;
SORA_CONSTANT u32 kFastBufTlas = 3u;
SORA_CONSTANT u32 kFastBufCounters = 4u;

}  // namespace sora

#endif
