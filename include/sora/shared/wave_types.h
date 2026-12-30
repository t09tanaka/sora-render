// Plain-data records exchanged between wavefront stages. Values only: which buffer a record
// lives in is the backend's business. Sizes are locked because they are an ABI between the
// host compiler and the shader compilers.
#ifndef SORA_SHARED_WAVE_TYPES_H
#define SORA_SHARED_WAVE_TYPES_H

#include "sora/shared/layers.h"
#include "sora/shared/volume.h"

namespace sora {

SORA_CONSTANT u32 kMaxWaveRays = 1048576u;
SORA_CONSTANT u32 kNoHit = 0xffffffffu;
SORA_CONSTANT u32 kNoLight = 0xffffffffu;

// Sample dimensions, one per 2D decision. Bounce k uses kDimBounce + k * kDimsPerBounce + i.
SORA_CONSTANT u32 kDimFilm = 0u;
SORA_CONSTANT u32 kDimTime = 1u;
SORA_CONSTANT u32 kDimBounce = 2u;
SORA_CONSTANT u32 kDimsPerBounce = 3u;
SORA_CONSTANT u32 kDimBsdf = 0u;
SORA_CONSTANT u32 kDimLobeAndRoulette = 1u;
SORA_CONSTANT u32 kDimLight = 2u;

// The medium stage has its own dimensions, beyond those of the deepest bounce.
SORA_CONSTANT u32 kDimMedium = 256u;
// Point of the aperture; far above the dimensions of the longest path.
SORA_CONSTANT u32 kDimLens = 512u;
// Level of the textures at the end of segment k: kDimTextures + k.
SORA_CONSTANT u32 kDimTextures = 640u;
// Segment k uses kDimMedium + k * kDimsPerSegment + i, which ends right below kDimLens for the longest path.
SORA_CONSTANT u32 kDimsPerSegment = 4u;
SORA_CONSTANT u32 kDimMediumLight = 0u;
SORA_CONSTANT u32 kDimMediumDistance = 1u;  // and which candidate is taken
SORA_CONSTANT u32 kDimMediumSun = 2u;       // point of its disc
SORA_CONSTANT u32 kDimMediumRoulette = 3u;  // in y; x is the point on the segment for the sun
// Light samples in the fog along the ray from the camera, whose noise shows most, and along all others. Of all of them
// one is traced.
SORA_HD u32 fog_candidates(u32 depth) { return depth == 0u ? 8u : 4u; }
// The sun has shadow rays of its own, or the brighter of the two would take them from the other where it is hidden. They
// are spread over the segment, as shafts of light have edges on it: four from the camera together with that for lamps.
SORA_HD u32 fog_sun_samples(u32 depth, bool lamps) { return depth > 0u ? 1u : lamps ? 3u : 4u; }
// Chance that a segment looks for lamps and the sun in its fog at all, by how much light that may bring. Always from the camera.
SORA_HD float fog_survival(Vec3 throughput, float opacity, u32 depth) {
    return depth == 0u ? 1.0f : f_clamp(3.0f * max_component(throughput) * opacity, 0.05f, 1.0f);
}

SORA_CONSTANT u32 kRouletteStart = 3u;

// What a scene uses beyond opaque, untextured surfaces in clear air. Backends skip the rest.
SORA_CONSTANT u32 kFeatureTextures = 1u;
SORA_CONSTANT u32 kFeatureCutouts = 2u;
SORA_CONSTANT u32 kFeatureGlass = 4u;
SORA_CONSTANT u32 kFeatureEnvironmentMap = 8u;
SORA_CONSTANT u32 kFeatureFog = 16u;
SORA_CONSTANT u32 kFeatureNormalMaps = 32u;
SORA_CONSTANT u32 kFeatureLayers = 64u;  // coat, sheen, anisotropy, multiple scattering or light below the surface
SORA_CONSTANT u32 kFeatureRoughGlass = 128u;
SORA_CONSTANT u32 kFeaturePanes = 256u;
SORA_CONSTANT u32 kFeatureSun = 512u;
SORA_CONSTANT u32 kFeatureSpots = 1024u;  // lamps that do not shine the same in all directions
SORA_CONSTANT u32 kFeatureCameraMotion = 2048u;  // the camera moves while the shutter is open
SORA_CONSTANT u32 kFeatureHidden = 8192u;  // rays from the camera pass through some materials, see set_camera_visible()
// What the fast mode does with kFeatureLayers: it has the first of these, and leaves out the others.
SORA_CONSTANT u32 kFeatureCoating = 16384u;     // coat, sheen, multiple scattering or light below a thick surface
SORA_CONSTANT u32 kFeatureAnisotropy = 32768u;  // stretched highlights
SORA_CONSTANT u32 kFeatureSheets = 65536u;      // light that comes out on the other side
// Not of a scene alone: light samples by way of mirrors are wanted, and there are mirrors and lights for them.
SORA_CONSTANT u32 kFeatureMirrors = 4096u;
// Likewise: lamps are chosen with the tree of light_tree.h, as there are more than one.
SORA_CONSTANT u32 kFeatureLightTree = 131072u;
// For Metal: things move while the shutter is open, but few, and whatever stands still has an acceleration structure of its own.
SORA_CONSTANT u32 kFeatureStillApart = 262144u;

SORA_CONSTANT u32 kNoMedium = 0xffffffffu;  // a path outside of any glass

struct RayItem {
    Vec3 origin;
    float t_max;
    Vec3 direction;
    u32 path_id;
};
static_assert(sizeof(RayItem) == 32, "RayItem layout");

struct HitItem {
    float distance;
    u32 instance;  // kNoHit on a miss
    u32 primitive;
    float b1, b2;
};
static_assert(sizeof(HitItem) == 20, "HitItem layout");

struct ShadowRayItem {
    Vec3 origin;
    float t_max;
    Vec3 direction;
    float shutter_t;
    Vec3 radiance;  // contribution if the light is visible, FP32
    u32 path_id;
};
static_assert(sizeof(ShadowRayItem) == 48, "ShadowRayItem layout");

// One emissive triangle. `pick_pdf` is the discrete probability of choosing it.
struct LightItem {
    u32 instance;
    u32 primitive;
    float pick_pdf;
    float cdf;  // inclusive upper bound
};
static_assert(sizeof(LightItem) == 16, "LightItem layout");

// Alias table (Vose 1991) over the lights' pick_pdf: a uniform slot, then the slot's own light with
// probability `threshold`, else its alias. Constant time per draw for any number of lights.
struct AliasEntry {
    float threshold;
    u32 alias;
};
static_assert(sizeof(AliasEntry) == 8, "AliasEntry layout");

struct FrameParams {
    CameraBasis camera;
    Vec3 environment;
    float exposure_scale;
    u32 width, height;
    u32 seed, sampler;
    u32 max_bounces;
    u32 light_count;
    u32 total_spp;
    u32 environment_tex;  // or kNoTexture
    Lens lens;
    LensOptics optics;
    float cone_scale;  // share of the footprint of a pixel that a sample stands for in textures, zero for a point
};
static_assert(sizeof(FrameParams) == 132, "FrameParams layout");

// One batch: `pixel_count * sample_count` paths, path_id = pixel * sample_count + sample.
struct WaveParams {
    u32 first_pixel, pixel_count;
    u32 first_sample, sample_count;
};
static_assert(sizeof(WaveParams) == 16, "WaveParams layout");

SORA_HD u32 wave_pixel(WaveParams w, u32 path_id) { return w.first_pixel + path_id / w.sample_count; }
SORA_HD u32 wave_sample(WaveParams w, u32 path_id) { return w.first_sample + path_id % w.sample_count; }

struct SurfaceNormals {
    Vec3 geometric;
    Vec3 shading;
    bool front;
};

// Orients both normals towards the viewer (contract section 1). A shading normal without a direction is NaN here, for
// which only the negated comparison is true.
SORA_HD SurfaceNormals orient_normals(Vec3 ng, Vec3 ns, Vec3 wo) {
    SurfaceNormals r;
    r.front = dot(ng, wo) > 0.0f;
    r.geometric = r.front ? ng : -ng;
    r.shading = dot(ns, r.geometric) < 0.0f ? -ns : ns;
    if (!(dot(r.shading, wo) > 0.0f)) r.shading = r.geometric;
    return r;
}

// What a denoiser is told about the first surface that a path meets, and the mean of it over the paths of a pixel.
// Both are zero where a path meets nothing. The normal is the one that shades, in world space; a mean of several is
// not of unit length. Glass and mirrors are not looked through: they are described by their own colour.
struct SurfaceAov {
    Vec3 albedo;
    Vec3 normal;
};
static_assert(sizeof(SurfaceAov) == 24, "SurfaceAov layout");

SORA_HD SurfaceAov no_aov() {
    SurfaceAov a;
    a.albedo = vec3(0.0f);
    a.normal = vec3(0.0f);
    return a;
}

// `material` with its textures applied; `shading` as it is used for this hit.
SORA_HD SurfaceAov surface_aov(Material material, Vec3 shading) {
    SurfaceAov a;
    a.albedo = vec3(f_clamp(material.base_color.x, 0.0f, 1.0f), f_clamp(material.base_color.y, 0.0f, 1.0f),
                    f_clamp(material.base_color.z, 0.0f, 1.0f));
    a.normal = shading;
    return a;
}

SORA_HD bool is_finite_aov(SurfaceAov a) {
    const float v[6] = {a.albedo.x, a.albedo.y, a.albedo.z, a.normal.x, a.normal.y, a.normal.z};
    for (u32 k = 0; k < 6; ++k)
        if (is_nan_bits(v[k]) || is_inf_bits(v[k])) return false;
    return true;
}

// Unbiased survival probability; depth counts scattering events so far.
SORA_HD float roulette_survival(Vec3 throughput, u32 depth) {
    if (depth < kRouletteStart) return 1.0f;
    return f_clamp(max_component(throughput), 0.05f, 1.0f);
}

}  // namespace sora

#endif
