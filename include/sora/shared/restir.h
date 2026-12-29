// Reservoir resampling for direct light: weighted selection among many cheap candidates (Talbot et al.
// 2005) and reuse across frames and pixels (Bitterli et al. 2020), kept unbiased by the MIS weights of Lin
// et al. 2022, "Generalized Resampled Importance Sampling".
//
// A light sample is (light, b1, b2). Densities are taken over dA / area of the light's triangle and
// the area is part of the target, so weights stay valid when a light moves or deforms.
// Visibility is never part of a target or of a stored weight: a light hidden from one pixel may
// light its neighbour. Shadow rays only decide whether the final sample is used.
#ifndef SORA_SHARED_RESTIR_H
#define SORA_SHARED_RESTIR_H

#include "sora/shared/wave_types.h"

namespace sora {

// An emissive triangle in world space, with everything that does not depend on the point it lights.
struct LightTriangle {
    Vec3 v0;  // a little in front of the surface, where shadow rays may end without touching it
    float pick_pdf;  // discrete probability of choosing this light
    Vec3 edge1, edge2;
    Vec3 area_normal;  // of the bright side, as long as the triangle is large
    Vec3 emission;
};
static_assert(sizeof(LightTriangle) == 64, "LightTriangle layout");

SORA_HD Vec3 triangle_area_normal(Vec3 edge1, Vec3 edge2) { return cross(edge1, edge2) * 0.5f; }

SORA_HD LightTriangle light_triangle(Vec3 v0, Vec3 edge1, Vec3 edge2, Vec3 emission, float pick_pdf) {
    LightTriangle l;
    l.area_normal = triangle_area_normal(edge1, edge2);
    float area = length(l.area_normal);
    // Far from the origin positions are coarser; the corner that is farthest decides for all.
    float reach = f_max(max_magnitude(v0), f_max(max_magnitude(v0 + edge1), max_magnitude(v0 + edge2)));
    l.v0 = area > 0.0f ? v0 + l.area_normal * (ray_offset(reach) / area) : v0;
    l.pick_pdf = pick_pdf;
    l.edge1 = edge1;
    l.edge2 = edge2;
    l.emission = emission;
    return l;
}
// First corner of the triangle itself.
SORA_HD Vec3 light_corner(LightTriangle l) {
    float reach = f_max(max_magnitude(l.v0), f_max(max_magnitude(l.v0 + l.edge1), max_magnitude(l.v0 + l.edge2)));
    float area = length(l.area_normal);
    return area > 0.0f ? l.v0 - l.area_normal * (ray_offset(reach) / area) : l.v0;
}

struct Reservoir {
    u32 light;        // index into the light list, kNoLight when empty
    float b1, b2;     // barycentrics of the point on the light
    float weight;     // W, the unbiased contribution weight
    float target;     // target of the sample at the pixel that owns the reservoir
    float count;      // M, the number of candidates it stands for
};
SORA_HD Reservoir empty_reservoir() {
    Reservoir r;
    r.light = kNoLight;
    r.b1 = r.b2 = r.weight = r.target = r.count = 0.0f;
    return r;
}

// How reservoirs are stored. Barycentrics, weight and target keep all their bits on purpose: rounded
// barycentrics move samples on large lights, and short floats overflow on bright ones. Counts are whole
// numbers up to kMaxReservoirCount and share a word with the index of the light.
struct PackedReservoir {
    u32 light_count;
    float b1, b2, weight, target;
};
static_assert(sizeof(PackedReservoir) == 20, "PackedReservoir layout");
SORA_CONSTANT u32 kNoPackedLight = 0xffffffu;  // more lights than this do not fit
SORA_CONSTANT float kMaxReservoirCount = 255.0f;

SORA_HD PackedReservoir pack_reservoir(Reservoir r) {
    PackedReservoir p;
    p.light_count = (r.light == kNoLight ? kNoPackedLight : r.light) | (u32)r.count << 24;
    p.b1 = r.b1;
    p.b2 = r.b2;
    p.weight = r.weight;
    p.target = r.target;
    return p;
}
SORA_HD Reservoir unpack_reservoir(PackedReservoir p) {
    Reservoir r;
    r.light = (p.light_count & 0xffffffu) == kNoPackedLight ? kNoLight : p.light_count & 0xffffffu;
    r.b1 = p.b1;
    r.b2 = p.b2;
    r.weight = p.weight;
    r.target = p.target;
    r.count = (float)(p.light_count >> 24);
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

// Reflections get at least this share of the scattered rays. They are filtered apart from the diffuse
// light, so their noise counts on its own, however little light they carry.
SORA_CONSTANT float kLeastReflected = 0.08f;

SORA_HD ShadingPoint shading_point(Vec3 position, Vec3 ng, Vec3 ns, Vec3 wo, Material material) {
    ShadingPoint x;
    x.origin = offset_origin(position, ng);
    x.normal = ng;
    x.basis = make_frame(ns);
    x.material = material;
    x.brdf = brdf_point(material, to_local(x.basis, wo), kLeastReflected);
    return x;
}

struct LightContribution {
    float diffuse;   // contribution = (diffuse_tint() * diffuse + specular) * emission * W * visibility
    Vec3 specular;
    float target;    // luminance of that without W and visibility
    Vec3 direction;  // from the surface point to the light point
    float distance;
};

SORA_HD Vec3 diffuse_tint(ShadingPoint x) { return x.material.base_color; }

// Contribution of one light point. `candidates` light samples compete with one BRDF sample for the
// same light; their power-heuristic share is part of the value, and light_share_of_brdf() is the
// rest. The two shares add up to one for every direction, so nothing is lost or counted twice.
template <class Point>  // ShadingPoint, or LayeredPoint of layered_point.h
SORA_HD LightContribution light_contribution(Point x, LightTriangle l, float b1, float b2, float candidates) {
    LightContribution r;
    r.diffuse = 0.0f;
    r.specular = vec3(0.0f);
    r.target = 0.0f;
    Vec3 to_light = l.v0 + l.edge1 * b1 + l.edge2 * b2 - x.origin;
    float distance2 = dot(to_light, to_light);
    r.distance = f_sqrt(distance2);
    r.direction = to_light / r.distance;
    float facing = -dot(l.area_normal, r.direction);  // area times cosine
    Vec3 wi = to_local(x.basis, r.direction);
    if (!(facing > 0.0f && wi.z > 0.0f && dot(x.normal, r.direction) > 0.0f)) return r;
    BrdfTerms f = eval_brdf_terms(x.material, x.brdf, wi);
    float light_pdf = l.pick_pdf * distance2 / facing;
    float scale = wi.z * facing / distance2 * mis_power(candidates * light_pdf, f.pdf);
    r.diffuse = f.diffuse * scale;
    r.specular = f.specular * scale;
    r.target = luminance((diffuse_tint(x) * r.diffuse + r.specular) * l.emission);
    return r;
}

// Roughly the luminance of light_contribution(), for a fraction of the work: the shadowing of microfacets
// follows an approximation (Hammon 2017), the Fresnel term is that of the viewing direction, and colours
// are reduced to luminances beforehand. Reservoirs choose by this. Any function would do that is positive
// wherever the contribution is; the better it resembles that, the less noise is left.
struct TargetPoint {
    Vec3 origin, normal, shading_normal, to_eye;
    float diffuse, specular;  // luminances of the two parts of the BRDF
    float cos_eye, alpha, p_spec;
};
SORA_HD TargetPoint target_point(ShadingPoint x) {
    TargetPoint p;
    p.origin = x.origin;
    p.normal = x.normal;
    p.shading_normal = x.basis.n;
    p.to_eye = to_world(x.basis, x.brdf.wo);
    p.diffuse = luminance(x.material.base_color) * x.brdf.diffuse;
    p.specular = luminance(fresnel_specular(x.material, x.brdf.wo.z));
    p.cos_eye = f_max(x.brdf.wo.z, 1e-3f);
    p.alpha = x.brdf.alpha;
    p.p_spec = x.brdf.p_spec;
    return p;
}
SORA_HD float light_target(TargetPoint x, LightTriangle l, float b1, float b2, float candidates) {
    Vec3 to_light = l.v0 + l.edge1 * b1 + l.edge2 * b2 - x.origin;
    float distance2 = dot(to_light, to_light), scale = 1.0f / f_sqrt(distance2);
    float facing = -dot(l.area_normal, to_light) * scale, cosine = dot(x.shading_normal, to_light) * scale;
    if (!(facing > 0.0f && cosine > 0.0f && dot(x.normal, to_light) > 0.0f)) return 0.0f;
    Vec3 h = x.to_eye + to_light * scale;
    float up = x.cos_eye + cosine, a2 = x.alpha * x.alpha;
    float narrow = up * up / dot(h, h) * (a2 - 1.0f) + 1.0f;
    float d = a2 * kInvPi / f_max(narrow * narrow, 1e-12f);
    float visibility = 0.5f / f_lerp(2.0f * cosine * x.cos_eye, up, x.alpha);
    float brdf_pdf = (1.0f - x.p_spec) * cosine * kInvPi + x.p_spec * d / (4.0f * x.cos_eye);
    float light_pdf = candidates * l.pick_pdf * distance2 / facing, ratio = brdf_pdf / light_pdf;
    return (x.diffuse + x.specular * d * visibility) * luminance(l.emission) * cosine * facing /
           (distance2 * (1.0f + ratio * ratio));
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
// The same for quotients that may be infinite, because a density is too small for a float. One of them would spoil the sum and
// with it the sample that is selected already.
SORA_HD Selection select_finite(Selection s, float weight) {
    s.taken = false;
    return is_inf_bits(weight) ? s : select(s, weight);
}
SORA_HD float contribution_weight(float weight_sum, float selected_target) {
    return selected_target > 0.0f ? weight_sum / selected_target : 0.0f;
}

// Share of a sample in the balance heuristic between two reservoirs that could both have produced it. The
// arguments are the densities of both, up to a common factor: target there times count.
SORA_HD float mis_balance(float mine, float other) { return mine > 0.0f ? mine / (mine + other) : 0.0f; }

}  // namespace sora

#endif
