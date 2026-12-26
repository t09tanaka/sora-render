// Reservoir resampling for direct light: weighted selection among many cheap candidates (Talbot et
// al. 2005) and reuse across frames and pixels (Bitterli et al. 2020) with the pairwise MIS weights
// of Lin et al. 2022, "Generalized Resampled Importance Sampling".
//
// A light sample is (light, b1, b2). Densities are taken over dA / area of the light's triangle and
// the area is part of the target, so weights stay valid when a light moves or deforms.
// Visibility is never part of a target or of a stored weight: a light hidden from one pixel may
// light its neighbour. Shadow rays only decide whether the final sample is used.
#ifndef SORA_SHARED_RESTIR_H
#define SORA_SHARED_RESTIR_H

#include "sora/shared/wave_types.h"

namespace sora {

// An emissive triangle in world space together with its slot of the alias table (Vose 1991).
struct LightTriangle {
    Vec3 v0;
    float pick_pdf;  // discrete probability of choosing this light
    Vec3 edge1;
    float alias_threshold;
    Vec3 edge2;
    u32 alias;
    Vec3 emission;
    float area;
};
static_assert(sizeof(LightTriangle) == 64, "LightTriangle layout");

// Full 32-bit fields on purpose: packed barycentrics move samples on large lights, and packed
// radiance or weights overflow on bright ones.
struct Reservoir {
    u32 light;        // index into the light list, kNoLight when empty
    float b1, b2;     // barycentrics of the point on the light
    float weight;     // W, the unbiased contribution weight
    float target;     // target of the sample at the pixel that owns the reservoir
    float count;      // M, the number of candidates it stands for
    float shutter_t;  // time of the owner's path
    u32 pad0;
};
static_assert(sizeof(Reservoir) == 32, "Reservoir layout");

SORA_HD Reservoir empty_reservoir(float shutter_t) {
    Reservoir r;
    r.light = kNoLight;
    r.b1 = r.b2 = r.weight = r.target = r.count = 0.0f;
    r.shutter_t = shutter_t;
    r.pad0 = 0u;
    return r;
}

// Slot of the alias table that `u` falls into and the position inside it. The light is the slot
// itself when `fraction` is below the slot's threshold, else the slot's alias.
struct LightSlot {
    u32 index;
    float fraction;
};
SORA_HD LightSlot light_slot(float u, u32 light_count) {
    float scaled = u * (float)light_count;
    LightSlot s;
    s.index = (u32)scaled;
    if (s.index >= light_count) s.index = light_count - 1u;
    s.fraction = scaled - (float)s.index;
    return s;
}

// A surface point prepared for evaluating many lights.
struct ShadingPoint {
    Vec3 origin;  // of rays that leave the point, already off the surface
    Vec3 normal;  // geometric, towards the viewer
    Frame basis;  // around the shading normal
    Material material;
    BrdfPoint brdf;
};

SORA_HD ShadingPoint shading_point(Vec3 position, Vec3 ng, Vec3 ns, Vec3 wo, Material material) {
    ShadingPoint x;
    x.origin = offset_origin(position, ng);
    x.normal = ng;
    x.basis = make_frame(ns);
    x.material = material;
    x.brdf = brdf_point(material, to_local(x.basis, wo));
    return x;
}

struct LightContribution {
    float diffuse;   // contribution = (base_color * diffuse + specular) * emission * W * visibility
    Vec3 specular;
    float target;    // luminance of that without W and visibility
    Vec3 direction;  // from the surface point to the light point
    float distance;
};

// Contribution of one light point. `candidates` light samples compete with one BRDF sample for the
// same light; their power-heuristic share is part of the value, and light_share_of_brdf() is the
// rest. The two shares add up to one for every direction, so nothing is lost or counted twice.
SORA_HD LightContribution light_contribution(ShadingPoint x, LightTriangle l, float b1, float b2, float candidates) {
    LightContribution r;
    r.diffuse = 0.0f;
    r.specular = vec3(0.0f);
    r.target = 0.0f;
    Vec3 normal = cross(l.edge1, l.edge2) * (0.5f / l.area);
    Vec3 to_light = offset_origin(l.v0 + l.edge1 * b1 + l.edge2 * b2, normal) - x.origin;
    float distance2 = dot(to_light, to_light);
    r.distance = f_sqrt(distance2);
    r.direction = to_light / r.distance;
    float cos_light = -dot(normal, r.direction);
    Vec3 wi = to_local(x.basis, r.direction);
    if (!(cos_light > 0.0f && wi.z > 0.0f && dot(x.normal, r.direction) > 0.0f)) return r;
    BrdfTerms f = eval_brdf_terms(x.material, x.brdf, wi);
    float light_pdf = l.pick_pdf * distance2 / (cos_light * l.area);
    float scale = wi.z * cos_light * l.area / distance2 * mis_power(candidates * light_pdf, f.pdf);
    r.diffuse = f.diffuse * scale;
    r.specular = f.specular * scale;
    r.target = luminance((x.material.base_color * r.diffuse + r.specular) * l.emission);
    return r;
}

// Weight of light that a BRDF-sampled ray found by itself; `light_pdf` is the solid-angle density
// of one light candidate for the same direction.
SORA_HD float light_share_of_brdf(float brdf_pdf, float light_pdf, float candidates) {
    return mis_power(brdf_pdf, candidates * light_pdf);
}

// Streaming weighted selection. One uniform serves all decisions: it is stretched back to [0, 1)
// after each, which keeps the selection as well stratified as the uniform itself.
struct Selection {
    float sum;  // of all weights so far
    float u;
    bool taken;  // the last item replaced the selected one
};
SORA_HD Selection begin_selection(float u) {
    Selection s;
    s.sum = 0.0f;
    s.u = u;
    s.taken = false;
    return s;
}
SORA_HD Selection select(Selection s, float weight) {
    s.taken = false;
    if (!(weight > 0.0f)) return s;
    s.sum += weight;
    float p = weight / s.sum;
    s.taken = s.u < p;
    s.u = f_clamp(s.taken ? s.u / p : (s.u - p) / (1.0f - p), 0.0f, 0.99999994f);
    return s;
}
SORA_HD float contribution_weight(float weight_sum, float selected_target) {
    return selected_target > 0.0f ? weight_sum / selected_target : 0.0f;
}

// Balance heuristic between two reservoirs with counts already multiplied into the targets.
SORA_HD float mis_balance(float mine, float other) { return mine > 0.0f ? mine / (mine + other) : 0.0f; }

// Pairwise MIS between the pixel's own (canonical) reservoir and n neighbours. For any sample,
// mis_neighbor() over all neighbours plus the sum of mis_canonical_term() is exactly one. A rejected
// neighbour takes part with count zero, which hands its share to the canonical sample.
SORA_HD float mis_neighbor(float neighbor_count, float target_at_neighbor, float canonical_count,
                           float target_at_canonical, float n) {
    float a = neighbor_count * target_at_neighbor;
    float b = canonical_count * target_at_canonical / n;
    return a > 0.0f ? a / ((a + b) * n) : 0.0f;
}
SORA_HD float mis_canonical_term(float neighbor_count, float target_at_neighbor, float canonical_count,
                                 float target_at_canonical, float n) {
    float a = neighbor_count * target_at_neighbor;
    float b = canonical_count * target_at_canonical / n;
    return a > 0.0f ? b / ((a + b) * n) : 1.0f / n;
}

}  // namespace sora

#endif
