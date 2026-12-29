// Records and binding slots shared by metal_fast.mm and the fast_*.metal kernels.
//
// All of this is read and written once or more per pixel and frame, so its size is what the memory bus
// has to carry. Colours are in half precision, scaled by FastParams::signal_scale so that the brightest
// light of the scene has room above it; the image itself is assembled in single precision.
#ifndef SORA_HAL_FAST_TYPES_H
#define SORA_HAL_FAST_TYPES_H

#if !defined(__METAL_VERSION__)
#include <cstdint>
#endif

#include "hal/metal/metal_types.h"
#include "sora/shared/lights.h"
#include "sora/shared/restir.h"

#if defined(__METAL_VERSION__)
#define SORA_GPU_BUFFER(type) device type*
#else
#define SORA_GPU_BUFFER(type) unsigned long long  // MTLBuffer.gpuAddress
#endif

namespace sora {

#if defined(__METAL_VERSION__)
typedef half Half;
typedef metal::ushort u16;
typedef metal::packed_half3 Half3;
typedef metal::half4 Half4;
typedef metal::half2 Half2;
typedef ulong RayCount;
#else  // the host only needs their sizes
typedef std::uint16_t Half;
typedef std::uint16_t u16;
typedef std::uint64_t RayCount;
struct Half3 {
    Half bits[3];
};
struct alignas(8) Half4 {
    Half bits[4];
};
struct alignas(4) Half2 {
    Half bits[2];
};
#endif

// --- G-buffer: the surface behind the centre of each pixel ----------------------------------------

struct SurfacePoint {
    float depth;  // along the view axis, which gives the position; zero where the ray left the scene
    u32 shading_normal, geometric_normal;  // octahedral, towards the viewer
    u32 instance;                          // with kSeenFromFront on the front side
};
static_assert(sizeof(SurfacePoint) == 16, "SurfacePoint layout");
SORA_CONSTANT u32 kSeenFromFront = 0x80000000u;
SORA_CONSTANT u32 kThroughGlass = 0x40000000u;  // only in scenes with glass

// Where the surface of a pixel was one frame ago, and what the pixel needs now.
struct Track {
    float x, y;       // film position in the previous frame
    float shutter_t;  // time at which the surface was hit, or kAnyTime if it stands still
    Half wanted;      // samples for this frame, the regular ones included
    u16 taps;         // which of the four pixels around (x, y) show the same surface, one bit each;
                      // kHasPrevious is set if there is a previous position at all
};
static_assert(sizeof(Track) == 16, "Track layout");
SORA_CONSTANT u32 kDirectionBins = 16u;  // in which the first rays of the paths are sorted
SORA_CONSTANT float kAnyTime = -1.0f;
SORA_CONSTANT u32 kAllTaps = 15u;
SORA_CONSTANT u32 kHasPrevious = 16u;

// --- Light transport ----------------------------------------------------------------------------

// Object-to-world transform of an instance one frame ago.
struct PreviousTransform {
    Affine open, close;
    u32 instance;  // its index in the previous frame, kNoHit if it is new, was deformed or has another normal map
};
struct LightMotion {
    Vec3 v0, edge1, edge2;  // change over the shutter interval
};

// Result of one path. Radiance that arrives along the first scattered ray is multiplied by the two
// weights, which split it into the diffuse signal (without albedo) and the specular signal.
struct PathSlot {
    Half3 diffuse, specular;
    Half3 specular_weight;
    Half3 arrived;  // radiance that came along the first scattered ray
    Half diffuse_weight;
    Half nearness;  // of what that ray hits
};
static_assert(sizeof(PathSlot) == 28, "PathSlot layout");
// Which path a slot holds. This is only stored for extra samples; that of a regular one follows from its place.
struct PathName {
    u32 pixel;
    u32 sample;  // ChainSample, packed
};

struct PathRay {
    Vec3 origin;
    u32 slot;
    u32 direction;  // octahedral
    float brdf_pdf;
    Half3 throughput;  // since the first scattered ray
    u16 medium;        // the glass that the ray is in: one more than the number of its material, zero for none
};
static_assert(sizeof(PathRay) == 32, "PathRay layout");

// Where a ray ended.
struct RayHit {
    float distance;
    u32 instance;  // kNoHit on a miss
    u32 primitive;
    float b1, b2;
};
static_assert(sizeof(RayHit) == 20, "RayHit layout");

// A light sample waiting for its visibility; if nothing is in the way, its radiance arrives along the
// first scattered ray of the path in `slot`.
struct ShadowRay {
    Vec3 origin;
    u32 slot;
    Vec3 to_light;  // all the way
    float shutter_t;
    Half3 radiance;
    Half pad0;
};
static_assert(sizeof(ShadowRay) == 40, "ShadowRay layout");

// The light sample that a path has taken at its first hit. Its radiance is in the slot already.
struct DirectRay {
    Vec3 origin;
    u32 slot;
    Vec3 to_light;  // all the way
};
static_assert(sizeof(DirectRay) == 28, "DirectRay layout");

struct SlotRange {
    u32 first, count;
};

// --- Denoiser -------------------------------------------------------------------------------------

// The samples form two independent chains, A and B, that never exchange data. Half their difference
// is an unbiased estimate of the noise in their mean, however correlated each chain is in time.
struct ChainPair {
    Vec3 a, b;
    float count_a, count_b;
};

// The samples of this frame: their means, which stay in range however many there are, and their numbers.
struct ChainMeans {
    Half3 diffuse_a, diffuse_b, specular_a, specular_b;
    Half count_a, count_b;
};
static_assert(sizeof(ChainMeans) == 28, "ChainMeans layout");

// Means over all frames, for one signal; kNoColor in a chain that has no samples yet. The two signals are looked up
// at different places, and what they are worth in samples decides where to sample next, so all three have planes
// of their own.
struct History {
    Half3 a, b;
};
struct HistoryCounts {
    Half diffuse_a, diffuse_b, specular_a, specular_b;
};
static_assert(sizeof(History) == 12 && sizeof(HistoryCounts) == 8, "History layout");
SORA_CONSTANT float kNoColor = -1.0f;

// Of what a surface reflects: weighted sum of nearness(), and the sum of the weights.
struct Nearness {
    Half sum, weight;
};

// One pixel of both signals while they are filtered: the mean of the two chains, and in w half the
// difference of their brightness. Only what both chains agree on counts as an edge.
struct FilteredSignal {
    Half4 diffuse, specular;
};
static_assert(sizeof(FilteredSignal) == 16, "FilteredSignal layout");

// What the filter has to know about a surface.
struct FilterGuide {
    float depth;  // zero marks pixels that have nothing to filter
    u32 surface;  // octahedral normal, 11 bits per axis, and 10 bits that tell instances and sides apart
};
static_assert(sizeof(FilterGuide) == 8, "FilterGuide layout");
SORA_CONSTANT float kMaxLobe = 256.0f;  // pixels

// The new light of one tile compared with the accumulated one, for one signal; sums over the pixels.
struct SignalChange {
    float level;       // old light
    float difference;  // new minus old
    float squares;     // of the differences
    float old_noise;   // variance that the history expects of the differences
    float step;        // by which the light samples of the previous frame would come out differently now
    float step_squares;
};
struct TileChange {
    SignalChange diffuse, specular;
    float count;    // of pixels
    float samples;  // new ones per chain
};
SORA_CONSTANT u32 kChangeTile = 8u;  // pixels along one side, one threadgroup

// Samples per chain that the history of a tile may still stand for.
struct HistoryLimit {
    float diffuse, specular;
};

// --- Textures, holes, glass, environment maps and fog ---------------------------------------------
//
// Buffers of these records exist only for scenes that use any of this, and kernels that touch them are only
// compiled for such scenes, see kConstantFeatures.

// What a pixel centre shows, where the material of the instance alone does not tell. A ray that meets glass goes on, by
// whichever way takes more of the light, to the first surface that is something else: that is the one in SurfacePoint.
struct PixelLook {
    Half3 base_color;  // textures included, on average over the pixel
#if SORA_LAYERS
    u16 roughness;  // of the surface and, from bit 8, of its coat, in 1 / 255
#else
    Half roughness;
#endif
    Half3 weight;  // part of the light reflected by the surface that arrives at the camera
    u16 glass;     // names the way through glass, zero if there is none on it
    Half3 shown;   // what needs no sampling: emission, the sky behind everything and the uniform light in fog
    u16 events_metallic;  // scattering events on the way, at most kGlassEvents, plus 256 times the metallic in 1 / 255
};
static_assert(sizeof(PixelLook) == 24, "PixelLook layout");
// Where that surface really is. Only for scenes with glass, which bends the way there.
struct SeenPoint {
    Vec3 position;
    u32 to_eye;  // octahedral, back along the last part of the way
    u32 medium;  // around the surface, see PathRay
};
static_assert(sizeof(SeenPoint) == 20, "SeenPoint layout");

// The veil: light that does not come from the surface of a pixel but from what lies in front of it, which is lamps shining
// into fog and whatever glass shows besides that surface. It has its own history and filter.
struct VeilHistory {
    Half4 color;          // mean, and the number of samples that it stands for
    float mean, squares;  // of the brightness of single samples
    float near, pad0;     // one over the distance of what glass shows
};
static_assert(sizeof(VeilHistory) == 24, "VeilHistory layout");

SORA_CONSTANT u32 kGlassEvents = 8u;         // at most so many on the way to the surface of a pixel
SORA_CONSTANT float kPixelTexels = 8.0f;     // lookups along one side of a pixel, at most
SORA_CONSTANT u32 kFogCandidates = 8u;       // light samples in fog, of which one is traced
SORA_CONSTANT u32 kFogCandidatesLater = 4u;  // the same after the first scattering event,
SORA_CONSTANT float kFogShare = 0.25f;       // where only this part of the paths takes any
SORA_CONSTANT u32 kVeilSamples = 1u;         // per pixel and regular sample
SORA_CONSTANT u32 kFirstVeilSamples = 8u;    // without any history
SORA_CONSTANT float kVeilMemory = 32.0f;     // samples
SORA_CONSTANT float kVeilMemoryOfChange = 6.0f;  // while the scene changes, or the camera moves past a glow
SORA_CONSTANT float kVeilReach = 0.05f;      // by which the distances of the same reflection in two frames may differ
SORA_CONSTANT float kVeilEdge = 3.0f;        // brightness difference, in standard deviations of the noise
SORA_CONSTANT float kVeilDepthPower = 12.0f;
SORA_CONSTANT float kRoughnessEdge = 12.0f;  // of the wavelet filter, for reflections in textured surfaces

// --- Settings -------------------------------------------------------------------------------------

// Light samples. RIS picks one of many candidates by its unshadowed contribution. One BRDF sample
// competes with the light samples for the same light; its weight must not depend on where the
// candidates come from, so all of them count as k...LightShare samples.
SORA_CONSTANT u32 kLightCandidates = 16u;  // of each reservoir at the first hit
SORA_CONSTANT u32 kExtraCandidates = 32u;  // of each extra sample there
SORA_CONSTANT float kLightShare = 32.0f;
SORA_CONSTANT u32 kBounceCandidates = 16u;  // at every later hit
SORA_CONSTANT float kBounceLightShare = 16.0f;
SORA_CONSTANT float kSpatialRadiusMin = 6.0f;  // pixels
SORA_CONSTANT float kSpatialRadiusMax = 8.0f;
SORA_CONSTANT float kReservoirCap = 20.0f;  // M_max, candidates that a reused reservoir may stand for

// Scattering events that get a dispatch of their own, before the rest of all paths is traced in one.
SORA_CONSTANT u32 kSingleBounces = 3u;

// Diffuse light only comes from the previous frame if it has travelled at least this far, in pixels of the surface
// that sent it. The filter has blurred it, and in the corner between two surfaces, where each would light the other
// with it, the error would add up from frame to frame.
SORA_CONSTANT float kCachedReach = 16.0f;
// Such light has been scattered any number of times. So it is only taken by paths that may be scattered at least
// this often, for which the difference is small.
SORA_CONSTANT u32 kUncutBounces = 6u;

// Russian roulette never ends a path with a smaller chance than this. The first scattered ray plays it too,
// for light from the diffuse lobe, where the history needs no news. Reflections have a shorter memory.
SORA_CONSTANT float kLeastSurvival = 0.1f;

// Accumulated samples that the diffuse history may stand for, in each chain; see also specular_memory().
SORA_CONSTANT float kDiffuseMemory = 32.0f;
// Reflections in rougher surfaces than this are blurred so much that their history needs no spline.
SORA_CONSTANT float kBlurredLobe = 0.3f;

// Adaptive sampling. A pixel gets as many samples as bring its relative variance after filtering down
// to these, judged by what the previous frame left there. Reflections forget faster and would ask for most of the
// samples, but what they lack shows less.
SORA_CONSTANT float kGoodDiffuse = 0.001f;
SORA_CONSTANT float kGoodSpecular = 0.004f;
SORA_CONSTANT float kMaxExtraSamples = 4.0f;  // next to the regular ones
SORA_CONSTANT u32 kFirstFrameSamples = 64u;  // without any history
SORA_CONSTANT u32 kHiddenFirstSamples = 16u;  // the same if nobody sees that frame
SORA_CONSTANT u32 kRevealedSamples = 4u;     // for a surface that has just come into view
SORA_CONSTANT float kReflectionSamples = 3.0f;  // that the history of a visible reflection should stand for

// After a change of the scene, the new light is compared with the history for this many frames. Until then the
// history may still show the old light somewhere. Paths take light only from pixels where it has been left alone
// for long enough to stand for at least the second number of samples.
SORA_CONSTANT u32 kSettlingFrames = 8u;
SORA_CONSTANT float kUndisturbedSamples = 8.0f;
// Standard deviations by which the two have to differ to pass for a change: over one tile, and less by the
// second number for every ring of tiles around it.
SORA_CONSTANT float kChangeDeviations = 5.0f;
SORA_CONSTANT float kChangeDeviationsPerRing = 0.5f;
// The same for light samples that are taken a second time, where nothing but a change makes a difference. The
// lag that is left counts this many times as much as noise does.
SORA_CONSTANT float kStepDeviations = 1.0f;
SORA_CONSTANT float kLagWeight = 2.0f;

// Edge-stopping functions of the wavelet filter.
SORA_CONSTANT u32 kFinalSignal = 1u;  // buffer that holds the filtered signals in the end, the unfiltered ones are in 0
SORA_CONSTANT u32 kWaveletPasses = 4u;
static_assert(kWaveletPasses % 2u == 0u, "the last pass has to write kFinalSignal");
SORA_CONSTANT float kColorEdge = 1.75f;  // colour difference, in standard deviations of the noise
SORA_CONSTANT float kNormalPower = 64.0f;
SORA_CONSTANT float kPlaneTolerance = 0.005f;  // distance from the tangent plane, relative to the depth
SORA_CONSTANT float kFilteredPixels = 200.0f;  // that the filter averages, roughly

// Primary rays for pixels that show more than one surface.
SORA_CONSTANT u32 kEdgeRays = 4u;
SORA_CONSTANT u32 kLightEdgeRays = 8u;    // next to a light, whose brightness makes every error of the coverage show
SORA_CONSTANT u32 kMovingEdgeRays = 32u;  // in scenes with motion blur
SORA_CONSTANT u32 kOutlineRays = 64u;     // where something covers a part of a light's outline
SORA_CONSTANT u32 kEdgeThreads = 4u;      // that share the rays of a pixel
SORA_CONSTANT u32 kLightSteps = 16u;      // positions of a moving light over the shutter interval
SORA_CONSTANT u32 kLightParts = 8u;       // threads that share a row of a light, in turns of so many pixels:
SORA_CONSTANT u32 kLightPiece = 8u;
SORA_CONSTANT u32 kLightThreads = 65536u;  // that draw lights, roughly; those of one light share its rows

// --- Parameters -----------------------------------------------------------------------------------

SORA_CONSTANT u32 kFastTemporalReuse = 1u;
SORA_CONSTANT u32 kFastSpatialReuse = 2u;
SORA_CONSTANT u32 kFastHistory = 4u;  // the buffers of the previous frame are valid
SORA_CONSTANT u32 kFastDenoise = 8u;  // accumulate, filter and take extra samples
SORA_CONSTANT u32 kFastSettled = 16u;       // nothing but the camera has changed for kSettlingFrames
SORA_CONSTANT u32 kFastSameLights = 32u;    // the reservoirs of the previous frame name the lights as this one does
SORA_CONSTANT u32 kFastKnownLight = 64u;    // paths may take light from what the previous frame shows
SORA_CONSTANT u32 kFastSameAir = 128u;       // neither the fog nor any light has changed since the previous frame

struct FastParams {
    CameraBasis camera, previous_camera;
    Vec3 environment;
    float signal_scale;           // from radiance to the units of the half precision records
    float previous_signal_scale;  // of the history
    u32 width, height;
    u32 seed;
    u32 frame;                  // within the sequence
    u32 first_sample;           // number of this frame's first regular one, over the whole sequence
    u32 previous_first_sample;  // the same for the frame before,
    u32 previous_layers;        // and how many reservoirs its pixels have
    u32 spp, max_bounces;
    u32 light_count;
    u32 light_bands;  // each has kLightParts threads for each light, and for each of its steps if anything moves
    u32 flags;
    u32 fresh_samples;   // that a pixel without history gets
    u32 extra_capacity;  // path slots for the extra samples of a frame with history
    u32 environment_tex;  // or kNoTexture
    u32 veil_samples;
    Fog fog;
    SkyLights sky;  // of which the fast mode takes the sun; it does not aim at the environment map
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

    u32 step;           // of the wavelet filter
    u32 source;         // which of the two signal buffers is read
    float correlation;  // see pass_correlation()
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
    u32 wanted_samples;  // extra ones, over all pixels
    u32 path_rays, shadow_rays;  // since the last scattering event was prepared, see `all_path_rays`
    u32 nan_count, inf_count;
    u32 time_mismatch_count;
    u32 extra_samples;  // over all rounds
    u32 direct_count;  // light samples of the first hits, over one round
    u32 direct_groups[3];
    u32 pad0;
    // Over the whole frame, which may trace more than 2^32. The GPU has no 64-bit atomics to add to these, so the rays are
    // counted above and one thread carries them over in between.
    RayCount all_path_rays, all_shadow_rays;
};
static_assert(sizeof(FastCounters) == 136, "FastCounters layout");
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
SORA_CONSTANT u32 kDirectCount = 25u;

struct FastBindings {
    SORA_GPU_POINTER(GpuInstance) instances;
    SORA_GPU_POINTER(PreviousTransform) previous_transforms;
    SORA_GPU_POINTER(Material) materials;
    SORA_GPU_POINTER(LightItem) light_items;
    SORA_GPU_POINTER(LightTriangle) lights;
    SORA_GPU_POINTER(AliasEntry) light_table;
    SORA_GPU_POINTER(LightMotion) light_motion;

    SORA_GPU_BUFFER(SurfacePoint) surfaces;
    SORA_GPU_POINTER(SurfacePoint) previous_surfaces;
    SORA_GPU_BUFFER(Track) tracks;

    SORA_GPU_BUFFER(PackedReservoir) reservoirs;  // of the first regular sample, then of the second
    SORA_GPU_POINTER(PackedReservoir) previous_reservoirs;
    SORA_GPU_BUFFER(Half2) direct;  // luminance of what the first of them turned out to be worth, for both signals
    SORA_GPU_POINTER(Half2) previous_direct;

    SORA_GPU_BUFFER(PathSlot) slots;  // spp per pixel, then the extra samples
    SORA_GPU_BUFFER(PathName) names;  // of the slots with extra samples
    SORA_GPU_BUFFER(SlotRange) extra_ranges;
    SORA_GPU_BUFFER(PathRay) rays[2];
    SORA_GPU_BUFFER(RayHit) hits;
    SORA_GPU_BUFFER(ShadowRay) shadow_rays;
    SORA_GPU_BUFFER(DirectRay) direct_rays;

    SORA_GPU_BUFFER(ChainMeans) means;
    SORA_GPU_BUFFER(Nearness) sum_nearness;
    SORA_GPU_BUFFER(History) diffuse_history;
    SORA_GPU_BUFFER(History) specular_history;
    SORA_GPU_POINTER(History) previous_diffuse_history;
    SORA_GPU_POINTER(History) previous_specular_history;
    SORA_GPU_BUFFER(HistoryCounts) counts;
    SORA_GPU_POINTER(HistoryCounts) previous_counts;
    SORA_GPU_BUFFER(Nearness) nearness;
    SORA_GPU_POINTER(Nearness) previous_nearness;
    SORA_GPU_BUFFER(TileChange) tiles;
    SORA_GPU_BUFFER(HistoryLimit) history_limits;
    SORA_GPU_POINTER(FilteredSignal) previous_signals;  // paths may end on what the previous frame shows
    SORA_GPU_BUFFER(Half) needed;  // see pack_needed(), for the next frame
    SORA_GPU_POINTER(Half) previous_needed;

    SORA_GPU_BUFFER(FilterGuide) guides;
    SORA_GPU_BUFFER(u32) lobes;  // two unorm16: roughness, and the size of a reflection's own blur, see kMaxLobe
    SORA_GPU_BUFFER(FilteredSignal) signals[2];  // the second one is kept for the next frame
    SORA_GPU_BUFFER(Half2) deviations[2];  // of both signals: root of the variance summed over RGB
    SORA_GPU_BUFFER(Half2) samples;        // of both signals: how many a pixel stands for in the filter

    // Pixels that show more than one surface. While the outlines of lights are drawn, one word for each pixel
    // instead: which points in it a light covers.
    SORA_GPU_BUFFER(u32) edges;
    SORA_GPU_BUFFER(u32) marks;  // of light outlines, see fast_mark_lights()
    SORA_GPU_BUFFER(Vec3) linear;

    SORA_GPU_POINTER(GpuTexture) textures;
    SORA_GPU_BUFFER(PixelLook) looks;
    SORA_GPU_POINTER(PixelLook) previous_looks;
    SORA_GPU_BUFFER(SeenPoint) points;
    SORA_GPU_POINTER(SeenPoint) previous_points;
    // Colour, and the standard deviation of its brightness. At first the light of this frame is in the first one.
    SORA_GPU_BUFFER(Half4) veil[2];
    SORA_GPU_BUFFER(VeilHistory) veil_history;
    SORA_GPU_POINTER(VeilHistory) previous_veil_history;

    SORA_GPU_POINTER(EmissionProfile) profiles;  // by material, read only in scenes with spots or kFeatureHidden
};

SORA_CONSTANT u32 kFastBufParams = 0u;
SORA_CONSTANT u32 kFastBufBindings = 1u;
SORA_CONSTANT u32 kFastBufPass = 2u;
SORA_CONSTANT u32 kFastBufTlas = 3u;
SORA_CONSTANT u32 kFastBufCounters = 4u;

}  // namespace sora

#endif
