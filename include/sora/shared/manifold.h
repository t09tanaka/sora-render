// Light samples by way of a mirror, curved or flat: from a rough surface to the points of glossy triangles that reflect a small lamp
// or the sun towards it. Definition: docs/RENDERING_CONTRACT.md section 2.3.
//
// A triangle with interpolated normals reflects the light where the half vector h of the two directions is parallel to its
// normal n. Slopes are taken against the mean normal of the triangle, the `axis`. For a rough mirror the slope of h is that
// of n plus an offset, drawn like the slopes of its microfacets; the offset only tilts n, so there is one equation for both.
// Every solution on every triangle is found, and the density of each is known, so that it can be weighed exactly against
// scattered rays that find the same path.
#ifndef SORA_SHARED_MANIFOLD_H
#define SORA_SHARED_MANIFOLD_H

#include "sora/shared/lights.h"
#include "sora/shared/restir.h"

namespace sora {

// --- Records ---------------------------------------------------------------------------------

// In world space. Point and normal at the barycentrics (b1, b2) are v0 + e1 b1 + e2 b2 and n0 + n1 b1 + n2 b2, the latter of
// any length.
struct CurvedTriangle {
    Vec3 v0, e1, e2;
    Vec3 n0, n1, n2;
};
static_assert(sizeof(CurvedTriangle) == 72, "CurvedTriangle layout");

struct MirrorTriangle {
    CurvedTriangle shape;
    float width;  // see mirror_width()
    u32 instance, primitive;
};
static_assert(sizeof(MirrorTriangle) == 84, "MirrorTriangle layout");

// Node of a tree over them, in depth-first order: the first child follows, `skip` is what comes after all children.
struct MirrorNode {
    Vec3 low;
    u32 skip;
    Vec3 high;
    u32 first;  // triangle of a leaf
    Vec3 normal_low;
    u32 count;  // zero for inner nodes
    Vec3 normal_high;
    float width;  // the largest inside
};
static_assert(sizeof(MirrorNode) == 64, "MirrorNode layout");

struct MirrorInstance {
    float width;         // zero if it is no mirror
    float lamp_radius2;  // squared, of a sphere around it; zero if it is no lamp
};
static_assert(sizeof(MirrorInstance) == 8, "MirrorInstance layout");

// Which light the samples go to: chances of lamps and the sun. `ratio` is that over the chances of
// SkyLights, the same for both, times kMirrorChance.
struct MirrorLights {
    float lamp_share, sun_share;
    float ratio;
    u32 node_count;  // zero if there is nothing to do
};
static_assert(sizeof(MirrorLights) == 16, "MirrorLights layout");

// Of a path. `density` belongs to the last scattering, on a mirror: see mirror_density(). Times the density of light samples
// it is the chance of the whole path as a sample of this kind over that as scattered rays.
struct MirrorPath {
    Vec3 density;
    u32 receiver;  // one if the last surface has taken samples of this kind
};
static_assert(sizeof(MirrorPath) == 16, "MirrorPath layout");

// A surface that looks for light in mirrors. Of its material only what textures and normal maps change is here.
struct MirrorJob {
    Vec3 origin, geometric, shading, wo;
    Vec3 throughput;
    Vec3 base_color;
    float roughness, metallic, clearcoat_roughness;
    u32 material, path_id;
};
static_assert(sizeof(MirrorJob) == 92, "MirrorJob layout");

// Dimensions of the segment k: kDimMirror + k * kDimsPerMirror + i. Beyond those of kDimSkyTable.
SORA_CONSTANT u32 kDimMirror = 1152u;
SORA_CONSTANT u32 kDimsPerMirror = 4u;
SORA_CONSTANT u32 kDimMirrorLight = 0u;
SORA_CONSTANT u32 kDimMirrorSlope = 1u;
SORA_CONSTANT u32 kDimMirrorChoice = 2u;  // x: lamps or the sun; y: which solution is traced
SORA_CONSTANT u32 kDimMirrorChance = 3u;
// Share of the surfaces that look for mirrors. One search costs as much as several paths but finds nearly all there is, so
// it is worth more to have more paths. The rest counts for as much as if it had searched, with a density that much lower.
SORA_CONSTANT float kMirrorChance = 0.25f;
// Rays for the decisions at holes: the way to the mirror, and the one from there to the light. As for scattered rays, a hole
// that lets the first pass says nothing about the second. All numbers below are taken: 8 for each of 65 depths.
SORA_HD u32 to_mirror_segment(u32 depth) { return depth * 8u + 7u; }
SORA_HD u32 from_mirror_segment(u32 depth) { return 1024u + depth; }

// --- Who takes part --------------------------------------------------------------------------

SORA_CONSTANT float kLargestMirrorWidth = 0.04f;  // roughness 0.2
SORA_CONSTANT float kLargestSunChord2 = 1e-3f;    // 3.6 degrees
// Squared radius of a lamp over its squared distance from the mirror: 2e-3 sr. Scattered rays find larger ones well enough.
SORA_CONSTANT float kLargestLamp = 6.4e-4f;

// Width of the narrowest lobe of a material that reflects well enough: its GGX alpha, or below zero for smooth glass. Zero
// if it is no mirror, or if its normal or its lobe is not the same all over a triangle.
SORA_CONSTANT float kSmoothMirror = -1.0f;
SORA_HD float mirror_width(Material m) {
    if (m.base_color_tex != kNoTexture || m.roughness_tex != kNoTexture || m.metallic_tex != kNoTexture ||
        m.normal_tex != kNoTexture || m.opacity < 1.0f || m.alpha_cutoff > 0.0f || m.thin != 0u || m.anisotropy > 0.0f)
        return 0.0f;
    if (m.transmission > 0.0f && !rough_glass(m)) return kSmoothMirror;
    float width = 1.0f;
    if (m.transmission > 0.0f) width = ggx_alpha(m.transmission_roughness);
    if (m.transmission < 1.0f) {  // there is an opaque part, with lobes of its own
        if (m.clearcoat > 0.0f) width = f_min(width, ggx_alpha(m.clearcoat_roughness));
        if (m.metallic > 0.0f || m.specular > 0.0f) width = f_min(width, ggx_alpha(m.roughness));
    }
    return width <= kLargestMirrorWidth ? width : 0.0f;
}
// Is it rough enough that aiming beats what it scatters by itself? `m` with its textures.
SORA_HD bool mirror_receiver(Material m) {
    return m.transmission <= 0.0f && m.anisotropy <= 0.0f && (m.roughness >= 0.3f || m.metallic < 0.5f);
}
SORA_HD bool small_lamp(MirrorInstance lamp, float distance) {
    return lamp.lamp_radius2 > 0.0f && lamp.lamp_radius2 < kLargestLamp * distance * distance;
}

SORA_HD Vec3 mirror_axis(CurvedTriangle t) { return normalize(t.n0 * 3.0f + t.n1 + t.n2); }
// False for slivers and for triangles whose normals turn too far. Does not depend on the length of the normals.
SORA_HD bool usable_mirror(CurvedTriangle t) {
    Vec3 up = cross(t.e1, t.e2), axis = mirror_axis(t), a = t.n0, b = t.n0 + t.n1, c = t.n0 + t.n2;
    return dot(up, up) > 0.0f && dot(up, a) > 0.0f && dot(up, b) > 0.0f && dot(up, c) > 0.0f &&
           dot(axis, a) > 0.5f * length(a) && dot(axis, b) > 0.5f * length(b) && dot(axis, c) > 0.5f * length(c);
}

// Did smooth glass reflect about this normal? Its samples fall back on another where this one leads below the surface.
SORA_HD bool mirrors_at(Vec3 n, Vec3 wo, Vec3 wi) {
    Vec3 difference = n * (2.0f * dot(n, wo)) - wo - wi;
    return dot(difference, difference) < 1e-8f;
}

// --- Densities -------------------------------------------------------------------------------

// Offsets of the slope: those of GGX without the very longest. Its tails are long: a sun that they reflect is still a
// bright dot in the image if only scattered rays find it.
SORA_CONSTANT float kMirrorSlopes = 0.9999f;  // share that is kept
SORA_HD Sample2 sample_mirror_slope(Sample2 u) {  // for the width one
    float x = u.x * kMirrorSlopes, r = f_sqrt(x / (1.0f - x)), phi = 2.0f * kPi * u.y;
    Sample2 s;
    s.x = r * f_cos(phi);
    s.y = r * f_sin(phi);
    return s;
}
SORA_HD float mirror_slope_pdf(float x, float y, float width) {
    float a2 = width * width, s2 = x * x + y * y;
    if (s2 >= a2 * (kMirrorSlopes / (1.0f - kMirrorSlopes))) return 0.0f;
    return a2 * kInvPi / (kMirrorSlopes * (a2 + s2) * (a2 + s2));
}

// Density, over the solid angle at `from`, of the samples of this kind that meet the mirror at (b1, b2) and go on along
// `wi`, for a density of one of light samples over the solid angle at the mirror. For a rough mirror it is over the
// directions at both. The way to the light bends the more the closer it is, so this is a polynomial in the inverse of its
// distance, see mirror_density_at(). Zero where there are none.
SORA_HD Vec3 mirror_density(CurvedTriangle t, float b1, float b2, Vec3 from, Vec3 wi, float width) {
    Vec3 none = vec3(0.0f);
    Vec3 up = cross(t.e1, t.e2), n = t.n0 + t.n1 * b1 + t.n2 * b2, axis = mirror_axis(t);
    Vec3 to_eye = from - (t.v0 + t.e1 * b1 + t.e2 * b2);
    float distance2 = dot(to_eye, to_eye), distance = f_sqrt(distance2), above = dot(up, to_eye) / distance;
    Vec3 wo = to_eye / distance, h = wo + wi;
    float hz = dot(h, axis), nz = dot(n, axis);
    if (!(above > 1e-3f * length(up)) || !(dot(up, wi) > 0.0f) || !(dot(n, wo) > 0.0f) || !(dot(n, wi) > 0.0f) ||
        !(hz > 0.0f) || !(nz > 0.0f))
        return none;
    Frame f = make_frame(axis);
    float hx = dot(h, f.s) / hz, hy = dot(h, f.t) / hz, nx = dot(n, f.s) / nz, ny = dot(n, f.t) / nz;
    float scale;
    if (width > 0.0f) {
        scale = mirror_slope_pdf(hx - nx, hy - ny, width);
    } else {  // slope of h over the direction of the light
        float size = length(h), cosine = hz / size;
        scale = 2.0f * size * cosine * cosine * cosine;
    }
    // Change of the offset along the edges: `a` by the way to `from` and the normal, `b` by the way to the light.
    Vec3 da = (t.e1 - wo * dot(wo, t.e1)) / -distance, db = (t.e2 - wo * dot(wo, t.e2)) / -distance;
    Vec3 la = wi * dot(wi, t.e1) - t.e1, lb = wi * dot(wi, t.e2) - t.e2;
    float a1x = (dot(da, f.s) - hx * dot(da, axis)) / hz - (dot(t.n1, f.s) - nx * dot(t.n1, axis)) / nz;
    float a1y = (dot(da, f.t) - hy * dot(da, axis)) / hz - (dot(t.n1, f.t) - ny * dot(t.n1, axis)) / nz;
    float a2x = (dot(db, f.s) - hx * dot(db, axis)) / hz - (dot(t.n2, f.s) - nx * dot(t.n2, axis)) / nz;
    float a2y = (dot(db, f.t) - hy * dot(db, axis)) / hz - (dot(t.n2, f.t) - ny * dot(t.n2, axis)) / nz;
    float b1x = (dot(la, f.s) - hx * dot(la, axis)) / hz, b1y = (dot(la, f.t) - hy * dot(la, axis)) / hz;
    float b2x = (dot(lb, f.s) - hx * dot(lb, axis)) / hz, b2y = (dot(lb, f.t) - hy * dot(lb, axis)) / hz;
    scale *= distance2 / above;  // from the triangle to the solid angle
    return vec3(a1x * a2y - a1y * a2x, a1x * b2y - a1y * b2x + b1x * a2y - b1y * a2x, b1x * b2y - b1y * b2x) * scale;
}
// `closeness` is one over the distance from the mirror to the light, zero for the sun.
SORA_HD float mirror_density_at(Vec3 density, float closeness) {
    return f_min(f_abs(density.x + closeness * (density.y + closeness * density.z)), 1e18f);
}
// The weight mis_power() of a path once there is a third way to find it, `odds` times as likely as the one at hand.
SORA_HD float mis_with_mirrors(float weight, float odds) {
    if (!(odds > 0.0f)) return weight;
    return weight > 0.0f ? 1.0f / (1.0f / weight + odds * odds) : 0.0f;
}
// Factor on the light of a solution: the integrand is this times `value_1`, the scattering on the mirror. `odds` is the
// density of the sample over `pdf_0`, that of the scattered ray to the mirror. There, light samples have the density
// `light_pdf` and scattered rays `pdf_1`. For smooth glass, value_1 and pdf_1 are both the chance to be reflected.
SORA_HD float mirror_weight(float odds, float pdf_0, float light_pdf, float pdf_1) {
    float sum = odds * odds + light_pdf * light_pdf + pdf_1 * pdf_1;
    return sum > 0.0f && !is_inf_bits(sum) ? odds / (sum * pdf_0) : 0.0f;
}

// --- Finding the solutions -------------------------------------------------------------------

struct MirrorQuery {
    Vec3 from;
    Vec3 light;  // a point, or the direction towards the sun
    bool far;
};

// A triangle whose normals are tilted by an offset of the slope, and what the search needs over and over: the two directions
// that its equation is for, lengths, and how far from parallel the edges are to the changes of the normal.
struct MirrorPatch {
    CurvedTriangle t;
    Vec3 s1, s2;
    float e1, e2, n1, n2;
    float twist11, twist12, twist21, twist22;  // |edge x change|
};
SORA_HD MirrorPatch mirror_patch(CurvedTriangle t, float x, float y) {
    MirrorPatch p;
    Vec3 axis = mirror_axis(t);
    Frame f = make_frame(axis);
    Vec3 tilt = f.s * x + f.t * y;
    t.n0 = t.n0 + tilt * dot(t.n0, axis);
    t.n1 = t.n1 + tilt * dot(t.n1, axis);
    t.n2 = t.n2 + tilt * dot(t.n2, axis);
    p.t = t;
    p.s1 = f.s;
    p.s2 = f.t;
    p.e1 = length(t.e1);
    p.e2 = length(t.e2);
    p.n1 = length(t.n1);
    p.n2 = length(t.n2);
    p.twist11 = length(cross(t.e1, t.n1));
    p.twist12 = length(cross(t.e1, t.n2));
    p.twist21 = length(cross(t.e2, t.n1));
    p.twist22 = length(cross(t.e2, t.n2));
    return p;
}

struct Span {
    float low, high;
};
SORA_HD Span span(float a, float b) {
    Span s;
    s.low = a;
    s.high = b;
    return s;
}
SORA_HD Span operator*(Span a, Span b) {
    float p = a.low * b.low, q = a.low * b.high, r = a.high * b.low, s = a.high * b.high;
    return span(f_min(f_min(p, q), f_min(r, s)), f_max(f_max(p, q), f_max(r, s)));
}
SORA_HD Span square(Span a) {
    float p = a.low * a.low, q = a.high * a.high;
    return span(a.low > 0.0f || a.high < 0.0f ? f_min(p, q) : 0.0f, f_max(p, q));
}
// x / sqrt(x^2 + rest), which grows with x. Every variable counts once, so nothing is lost but rounding.
SORA_HD float unit_part(float x, float rest) {
    float size2 = x * x + rest;
    return size2 > 0.0f ? x * rough_inverse_sqrt(size2) : 1.0f;
}
SORA_HD Span unit_span(Span x, Span rest) {
    return span(x.low < 0.0f ? unit_part(x.low, rest.low) : x.low > 0.0f ? unit_part(x.low, rest.high) : 0.0f,
                x.high > 0.0f ? unit_part(x.high, rest.low) : x.high < 0.0f ? unit_part(x.high, rest.high) : 0.0f);
}
struct Spans {
    Vec3 low, high;
};
// Directions from the points of a box to `p`.
SORA_HD Spans directions_from(Vec3 low, Vec3 high, Vec3 p) {
    Span x = span(p.x - high.x, p.x - low.x), y = span(p.y - high.y, p.y - low.y), z = span(p.z - high.z, p.z - low.z);
    Span x2 = square(x), y2 = square(y), z2 = square(z);
    Span dx = unit_span(x, span(y2.low + z2.low, y2.high + z2.high));
    Span dy = unit_span(y, span(x2.low + z2.low, x2.high + z2.high));
    Span dz = unit_span(z, span(x2.low + y2.low, x2.high + y2.high));
    Spans s;
    s.low = vec3(dx.low, dy.low, dz.low);
    s.high = vec3(dx.high, dy.high, dz.high);
    return s;
}
SORA_HD bool may_vanish(Span a, Span b, Span c, Span d) {  // a b - c d
    Span p = a * b, q = c * d;
    return p.low - q.high <= 1e-5f && p.high - q.low >= -1e-5f;
}

// Can a triangle below the node reflect the light towards the surface with the normal `ng`? All half vectors in the box are
// held against all normals: neither may their cross product be sure to differ from zero, nor their dot product to be
// negative. `slope` is the length of the offset for the width one.
SORA_HD bool may_reflect(MirrorNode node, MirrorQuery q, Vec3 ng, float slope) {
    Vec3 corner = vec3(ng.x > 0.0f ? node.high.x : node.low.x, ng.y > 0.0f ? node.high.y : node.low.y,
                       ng.z > 0.0f ? node.high.z : node.low.z);
    if (dot(ng, corner - q.from) <= 0.0f) return false;
    Spans h = directions_from(node.low, node.high, q.from);
    if (q.far) {
        h.low = h.low + q.light;
        h.high = h.high + q.light;
    } else {
        Spans l = directions_from(node.low, node.high, q.light);
        h.low = h.low + l.low;
        h.high = h.high + l.high;
    }
    float tilt = f_max(node.width, 0.0f) * slope;
    Span hx = span(h.low.x, h.high.x), hy = span(h.low.y, h.high.y), hz = span(h.low.z, h.high.z);
    Span nx = span(node.normal_low.x - tilt, node.normal_high.x + tilt);
    Span ny = span(node.normal_low.y - tilt, node.normal_high.y + tilt);
    Span nz = span(node.normal_low.z - tilt, node.normal_high.z + tilt);
    if (!may_vanish(hy, nz, hz, ny) || !may_vanish(hz, nx, hx, nz) || !may_vanish(hx, ny, hy, nx)) return false;
    return (hx * nx).high + (hy * ny).high + (hz * nz).high > 0.0f;
}
// The same for the sides of one triangle.
SORA_HD bool faces_light(CurvedTriangle t, MirrorQuery q, Vec3 ng) {
    Vec3 up = cross(t.e1, t.e2), from = t.v0 - q.from;
    if (dot(up, from) >= 0.0f || dot(up, q.far ? q.light : q.light - t.v0) <= 0.0f) return false;
    float height = dot(ng, from);
    return height > 0.0f || height + dot(ng, t.e1) > 0.0f || height + dot(ng, t.e2) > 0.0f;
}

// Two components of h x n at a point, for h of any length, and their changes along b1 and b2.
struct MirrorResidual {
    float x, y;
    float x1, x2, y1, y2;
    float to_eye, to_light;  // distances
    float eye1, eye2, light1, light2;  // their changes, negated
};
SORA_HD MirrorResidual mirror_residual(MirrorPatch patch, MirrorQuery q, float b1, float b2) {
    CurvedTriangle t = patch.t;
    Vec3 p = t.v0 + t.e1 * b1 + t.e2 * b2, n = t.n0 + t.n1 * b1 + t.n2 * b2, d = q.from - p, h, h1, h2;
    MirrorResidual r;
    float eye2 = dot(d, d), inverse = rough_inverse_sqrt(eye2);
    r.to_eye = eye2 * inverse;
    r.eye1 = dot(d, t.e1) * inverse;
    r.eye2 = dot(d, t.e2) * inverse;
    r.to_light = r.light1 = r.light2 = 0.0f;
    if (q.far) {
        h = d + q.light * r.to_eye;
        h1 = q.light * -r.eye1 - t.e1;
        h2 = q.light * -r.eye2 - t.e2;
    } else {
        Vec3 l = q.light - p;
        float light2 = dot(l, l);
        inverse = rough_inverse_sqrt(light2);
        r.to_light = light2 * inverse;
        r.light1 = dot(l, t.e1) * inverse;
        r.light2 = dot(l, t.e2) * inverse;
        float both = r.to_eye + r.to_light;
        h = d * r.to_light + l * r.to_eye;
        h1 = t.e1 * -both - d * r.light1 - l * r.eye1;
        h2 = t.e2 * -both - d * r.light2 - l * r.eye2;
    }
    Vec3 c = cross(h, n), c1 = cross(h1, n) + cross(h, t.n1), c2 = cross(h2, n) + cross(h, t.n2);
    r.x = dot(c, patch.s1);
    r.y = dot(c, patch.s2);
    r.x1 = dot(c1, patch.s1);
    r.x2 = dot(c2, patch.s1);
    r.y1 = dot(c1, patch.s2);
    r.y2 = dot(c2, patch.s2);
    return r;
}

// How far that is from linear: bounds of its second derivatives within `radius` of the point, where normals are no longer
// than `n`. The normals of most surfaces change along the edges, so the products of the two are kept apart.
struct Bend {
    float d11, d12, d22;
    bool bounded;
};
SORA_HD Bend mirror_bend(MirrorPatch p, MirrorQuery q, MirrorResidual r, float n, float radius) {
    float eye = r.to_eye - radius, light = r.to_light - radius;
    Bend b;
    b.bounded = eye > 0.0f && (q.far || light > 0.0f);
    b.d11 = b.d12 = b.d22 = 0.0f;
    if (!b.bounded) return b;
    float inverse_eye = rough_inverse(eye), turn = radius * inverse_eye;  // of the direction to the eye
    float eye1 = f_min(f_abs(r.eye1) + p.e1 * turn, p.e1), eye2 = f_min(f_abs(r.eye2) + p.e2 * turn, p.e2);
    float edges = 1.0f, along1 = eye1, along2 = eye2, second = n * inverse_eye;  // of h
    if (!q.far) {
        float eye_high = r.to_eye + radius, light_high = r.to_light + radius;
        float inverse_light = rough_inverse(light);
        turn = radius * inverse_light;
        edges = eye_high + light_high;
        along1 = eye1 * light_high + f_min(f_abs(r.light1) + p.e1 * turn, p.e1) * eye_high;
        along2 = eye2 * light_high + f_min(f_abs(r.light2) + p.e2 * turn, p.e2) * eye_high;
        second = n * (4.0f + eye_high * inverse_light + light_high * inverse_eye);
    }
    b.d11 = second * p.e1 * p.e1 + 2.0f * (edges * p.twist11 + along1 * p.n1);
    b.d12 = second * p.e1 * p.e2 + edges * (p.twist12 + p.twist21) + along1 * p.n2 + along2 * p.n1;
    b.d22 = second * p.e2 * p.e2 + 2.0f * (edges * p.twist22 + along2 * p.n2);
    return b;
}

// The search halves the square of barycentrics where it has to, b1 and b2 in turns, without a stack: `node` is a one
// followed by the halves taken so far, zero at the end. Start with one.
SORA_CONSTANT u32 kMirrorDepth = 18u;
SORA_HD u32 next_part(u32 node) {
    while ((node & 1u) != 0u) node >>= 1u;
    return node == 0u ? 0u : node | 1u;
}

struct MirrorSolution {
    u32 node;  // where to go on
    float b1, b2;
    bool found;
    float low1, low2, high1, high2;  // of the part
};
// On a triangle whose normal is the same everywhere, there is a formula. For the sun, the way to the eye has one direction.
// For a lamp, the mirror lies on a line in the plane of the eye, the lamp and the normal; along it, the equal angles are a
// quadratic equation. `node` is one and two for its solutions.
SORA_HD MirrorSolution flat_mirror(MirrorPatch patch, MirrorQuery q, u32 node) {
    CurvedTriangle t = patch.t;
    MirrorSolution s;
    s.found = false;
    s.node = q.far || node == 2u ? 0u : 2u;
    Vec3 up = cross(t.e1, t.e2), n = normalize(t.n0), on;
    float height = dot(up, q.from - t.v0);
    if (q.far) {
        Vec3 way = n * (2.0f * dot(n, q.light)) - q.light;
        float slope = dot(up, way);
        if (!(slope > 0.0f)) return s;
        on = q.from - way * (height / slope);
    } else {
        Vec3 across = q.light - q.from;
        float rise = dot(across, n), steep = dot(up, n);
        across = across - n * rise;
        float a = length(across);
        if (!(a > 0.0f && steep > 0.0f)) return s;
        across = across / a;
        // Heights of the eye and the lamp over the mirror at x are h0 + h1 x and that plus `rise`.
        float h0 = height / steep, h1 = dot(up, across) / steep;
        float square = 2.0f * h1, linear = 2.0f * h0 + rise - a * h1, constant_ = -a * h0;
        float root = linear * linear - 4.0f * square * constant_;
        if (!(root >= 0.0f)) return s;
        root = -0.5f * (linear + (linear < 0.0f ? -f_sqrt(root) : f_sqrt(root)));
        float x = node == 2u ? root / square : constant_ / root;
        if (!(x >= 0.0f && x <= a && h0 + h1 * x > 0.0f && h0 + h1 * x + rise > 0.0f)) return s;
        on = q.from + across * x - n * (h0 + h1 * x);
    }
    on = on - t.v0;
    float size2 = dot(up, up);
    s.b1 = dot(up, cross(on, t.e2)) / size2;
    s.b2 = dot(up, cross(t.e1, on)) / size2;
    s.low1 = s.low2 = 0.0f;
    s.high1 = s.high2 = 1.0f;
    s.found = s.b1 >= -1e-3f && s.b2 >= -1e-3f && s.b1 + s.b2 <= 1.001f;
    return s;
}

// Looks at one part of a triangle with tilted normals. In it the residual is linear up to a known error (an affine form).
// That rules out most parts at once. Krawczyk's operator does the rest: where the derivative changes by less than
// itself over the part and what is around it, there is one solution at most, and Newton's method finds it from the solution
// of the linear part. Taking in some of what is
// around the part (Rump's inflation) settles solutions on the border between two parts; they belong to the upper one.
// `found` only says that there may be a solution, for settle_mirror() to tell.
SORA_HD MirrorSolution next_mirror(MirrorPatch p, MirrorQuery q, u32 node) {
    if (p.n1 == 0.0f && p.n2 == 0.0f) return flat_mirror(p, q, node);
    MirrorSolution s;
    s.found = false;
    s.node = next_part(node);
    u32 depth = (float_bits((float)node) >> 23) - 127u;
    float low1 = 0.0f, low2 = 0.0f, half1 = 0.5f, half2 = 0.5f;
    for (u32 k = 0u; k < depth; ++k) {
        bool upper = ((node >> (depth - 1u - k)) & 1u) != 0u;
        if ((k & 1u) == 0u) {
            if (upper) low1 += half1;
            half1 *= 0.5f;
        } else {
            if (upper) low2 += half2;
            half2 *= 0.5f;
        }
    }
    if (low1 + low2 >= 1.0f) return s;
    float m1 = low1 + half1, m2 = low2 + half2;
    MirrorResidual r = mirror_residual(p, q, m1, m2);
    Vec3 middle = p.t.n0 + p.t.n1 * m1 + p.t.n2 * m2;
    float n = dot(middle, middle);
    n = n * rough_inverse_sqrt(n) + 1.5f * (p.n1 * half1 + p.n2 * half2);
    Bend bend = mirror_bend(p, q, r, n, 1.5f * (p.e1 * half1 + p.e2 * half2));
    float d1 = 0.0f, d2 = 0.0f;
    bool last = depth >= kMirrorDepth, settled = false;
    if (bend.bounded) {
        float error = 0.5f * (bend.d11 * half1 * half1 + bend.d22 * half2 * half2) + bend.d12 * half1 * half2 +
                      1e-6f * n * (q.far ? 2.0f * r.to_eye : 2.0f * r.to_eye * r.to_light);
        if (f_abs(r.x) > f_abs(r.x1) * half1 + f_abs(r.x2) * half2 + error ||
            f_abs(r.y) > f_abs(r.y1) * half1 + f_abs(r.y2) * half2 + error)
            return s;
        float det = r.x1 * r.y2 - r.x2 * r.y1;
        if (det != 0.0f) {
            float inverse = f_abs(det) > 1e-30f ? rough_inverse(det) : 1e30f;
            // Lengths of the rows of the inverse, and a little more for rounding.
            float square1 = r.y2 * r.y2 + r.x2 * r.x2, square2 = r.y1 * r.y1 + r.x1 * r.x1;
            float row1 = 1.00001f * square1 * rough_inverse_sqrt(square1) * f_abs(inverse);
            float row2 = 1.00001f * square2 * rough_inverse_sqrt(square2) * f_abs(inverse);
            d1 = (r.x2 * r.y - r.y2 * r.x) * inverse;
            d2 = (r.y1 * r.x - r.x1 * r.y) * inverse;
            float around1 = row1 * error, around2 = row2 * error;
            if (f_abs(d1) > half1 + around1 || f_abs(d2) > half2 + around2 || m1 + d1 + m2 + d2 - around1 - around2 > 1.0f)
                return s;
            // Change of the derivative over the part and its surroundings, in units of the half widths.
            float change = 1.5f * ((bend.d11 * half1 + bend.d12 * half2) * half1 + (bend.d12 * half1 + bend.d22 * half2) * half2);
            settled = row1 * change < 0.6f * half1 && row2 * change < 0.6f * half2;
        }
    }
    if (!settled && !last) {
        s.node = node << 1u;
        return s;
    }
    s.found = true;
    s.b1 = m1 + f_clamp(d1, -half1, half1);
    s.b2 = m2 + f_clamp(d2, -half2, half2);
    s.low1 = low1;
    s.low2 = low2;
    s.high1 = low1 + 2.0f * half1;
    s.high2 = low2 + 2.0f * half2;
    return s;
}
// Newton's method, and is the solution in the part and in the triangle?
SORA_HD MirrorSolution settle_mirror(MirrorPatch p, MirrorQuery q, MirrorSolution s) {
    s.found = false;
    float step = 1.0f;
    for (u32 k = 0u; k < 6u && step > 3e-5f; ++k) {
        MirrorResidual r = mirror_residual(p, q, s.b1, s.b2);
        float det = r.x1 * r.y2 - r.x2 * r.y1;
        if (det == 0.0f) return s;
        float d1 = (r.x2 * r.y - r.y2 * r.x) / det, d2 = (r.y1 * r.x - r.x1 * r.y) / det;
        s.b1 += d1;
        s.b2 += d2;
        step = f_max(f_abs(d1), f_abs(d2));
    }
    s.found = step < 1e-3f && s.b1 >= s.low1 && s.b1 < s.high1 && s.b2 >= s.low2 && s.b2 < s.high2 && s.b1 + s.b2 < 1.0f;
    return s;
}

}  // namespace sora

#endif
