// Choosing one of many lamps by what it may bring to a place: a binary tree over all of them, whose nodes know where
// their lamps are, which way those face and how much light they have (Conty Estevez & Kulla 2018, "Importance Sampling of
// Many Lights with Adaptive Tree Splitting"). Definition: docs/RENDERING_CONTRACT.md section 2.4.
//
// Every lamp keeps a chance above zero, however little the tree thinks of it, so estimates stay unbiased even where it is
// wrong. The tree is made by src/core/light_tree.cpp. Backends pass something with a member `LightNode node(u32) const`.
#ifndef SORA_SHARED_LIGHT_TREE_H
#define SORA_SHARED_LIGHT_TREE_H

#include "sora/shared/layers.h"

namespace sora {

struct LightNode {
    Vec3 low;     // a box around the lamps for as long as the shutter is open
    float power;  // share of all light; for a single lamp its LightItem::pick_pdf
    Vec3 high;
    float cos_normals;  // all normals are within this angle of the axis; -1 if they may point anywhere
    Vec3 axis;
    float cos_edge;  // no lamp shines farther away from its normal than this angle
    u32 child;       // the first of two nodes side by side, or kLightLeaf and the index of the only lamp
};
static_assert(sizeof(LightNode) == 52, "LightNode layout");
SORA_CONSTANT u32 kLightLeaf = 0x80000000u;

// Least chance of either half of a node, and the most levels of a tree. The product of all of them is a normal float.
SORA_CONSTANT float kLeastLightShare = 1.0f / 16.0f;
SORA_CONSTANT u32 kLightTreeDepth = 30u;

// What light is wanted for.
struct LightQuery {
    Vec3 origin;
    u32 kind;
    Vec3 direction;  // of a segment, or the normal of a surface
    float t_max;     // of a segment
    float g;         // of the fog around it, see phase_hg()
    Vec3 view;       // of a surface: towards where its light goes
    float width2;    // of its highlight, the square of a GGX width
    float gloss;     // zero without a highlight, otherwise how much that counts beside the matt part, below one
};
SORA_CONSTANT u32 kLightAtPoint = 0u;       // from all sides
SORA_CONSTANT u32 kLightOnSurface = 1u;     // from the side of the normal
SORA_CONSTANT u32 kLightAlongSegment = 2u;  // for fog, over all points of a segment together

SORA_HD LightQuery light_at_point(Vec3 point) {
    LightQuery q;
    q.origin = point;
    q.kind = kLightAtPoint;
    q.direction = vec3(0.0f);
    q.t_max = 0.0f;
    q.g = 0.0f;
    q.view = vec3(0.0f);
    q.width2 = 1.0f;
    q.gloss = 0.0f;
    return q;
}
SORA_HD LightQuery light_on_surface(Vec3 point, Vec3 normal) {
    LightQuery q = light_at_point(point);
    q.kind = kLightOnSurface;
    q.direction = normal;
    return q;
}
SORA_HD LightQuery light_along_segment(Vec3 origin, Vec3 direction, float t_max, float g) {
    LightQuery q = light_at_point(origin);
    q.kind = kLightAlongSegment;
    q.direction = direction;
    q.g = g;
    q.t_max = f_min(t_max, 1e15f);  // the square of it is a number
    return q;
}

// Where a surface asks for light, which has to be the same for two: the light sample that is taken there, and the lamp that
// the ray which leaves from there may hit, whose weight needs the chance that the light sample had to choose that lamp. So
// a path keeps this until then, through panes as well.
struct LightVertex {
    Vec3 point;
    Vec3 normal;  // the one that shades, on the side that the path came from; zero for light from both sides
    Vec3 view;    // these three as in LightQuery
    float width2, gloss;
};
static_assert(sizeof(LightVertex) == 44, "LightVertex layout");

// Highlights count as if they were at least this wide. Scattered rays find the lamps in narrower ones better anyway.
SORA_CONSTANT float kLeastHighlight = 0.05f;

// `view` is the direction towards the surface before. `m` has its textures applied.
SORA_HD LightVertex light_vertex(Vec3 point, Vec3 normal, Vec3 view, Material m, bool both_sides) {
    LightVertex v;
    v.point = point;
    v.normal = both_sides ? vec3(0.0f) : normal;
    v.view = view;
    v.width2 = 1.0f;
    v.gloss = 0.0f;
    if (both_sides) return v;
    float cos_o = f_max(dot(normal, view), 0.01f), coat = coat_fresnel(m, cos_o);
    float mirrored = luminance(fresnel_specular(m, cos_o));
    // One highlight stands for both, that of the coat if there is much of it.
    float width = f_max(ggx_alpha(coat > mirrored ? m.clearcoat_roughness : m.roughness), kLeastHighlight);
    mirrored = (mirrored + coat) * rough_inverse(4.0f * cos_o);
    float matt = (1.0f - m.metallic) * luminance(m.base_color) * kInvPi + 1e-3f;
    v.width2 = width * width;
    v.gloss = mirrored * rough_inverse(mirrored + matt);
    return v;
}
SORA_HD LightQuery light_query(LightVertex v) {
    if (!(dot(v.normal, v.normal) > 0.0f)) return light_at_point(v.point);
    LightQuery q = light_on_surface(v.point, v.normal);
    q.view = v.view;
    q.width2 = v.width2;
    q.gloss = v.gloss;
    return q;
}

// Cosine of the angle a - b, or of zero where b is the larger one. Both are between zero and pi.
SORA_HD float cos_less(float cos_a, float cos_b) {
    if (cos_a >= cos_b) return 1.0f;
    return cos_a * cos_b + f_sqrt(f_max(1.0f - cos_a * cos_a, 0.0f) * f_max(1.0f - cos_b * cos_b, 0.0f));
}

// The most light that a lamp in a node may send towards the query, as a cosine: none is farther from the direction
// `cosine` to the middle of the node than its size allows. `near2` is the squared distance to that.
SORA_HD float most_facing(float cosine, float cos_normals, float radius2, float near2) {
    if (!(near2 > radius2) || cos_normals <= -1.0f) return 1.0f;
    return cos_less(cos_less(f_clamp(cosine, -1.0f, 1.0f), cos_normals), f_sqrt(1.0f - radius2 / near2));
}

// How much light the lamps of a node may bring, up to a factor that is the same for all nodes. That is the light of a
// small lamp in the middle of the box: one that faces along the axis, as far as all of them do and the box is far away,
// and for the rest one that shines the same to all sides. Nothing here has to be exact, and rounding may differ between
// targets, as the density goes by the same numbers as the choice.
SORA_HD float light_importance(LightNode n, LightQuery q) {
    Vec3 half_size = (n.high - n.low) * 0.5f, to = n.low + half_size - q.origin;
    float radius2 = f_max(dot(half_size, half_size), 1e-12f);
    float near2, facing, even;  // squared distance; light of either kind of lamp
    if (q.kind == kLightAlongSegment) {
        // Over the segment, the inverse squared distance adds up to an angle over a distance (Kulla & Fajardo 2012).
        // With the cosine at a lamp there is a closed form as well. Angles at the lamp count from the closest point of
        // the line, and are only used by their sines and cosines.
        float along = dot(to, q.direction), begin = -along, end = q.t_max - along;
        Vec3 across = to - q.direction * along;
        float across2 = dot(across, across), d2 = across2 + 0.1f * radius2, over_d = rough_inverse_sqrt(d2), d = d2 * over_d;
        float to_begin = rough_inverse_sqrt(d2 + begin * begin), to_end = rough_inverse_sqrt(d2 + end * end);
        float sin0 = begin * to_begin, cos0 = d * to_begin, sin1 = end * to_end, cos1 = d * to_end;
        // The chord in place of the angle, which costs less.
        float sine = sin1 * cos0 - cos1 * sin0, less = 1.0f - cos0 * cos1 - sin0 * sin1;
        even = f_sqrt(sine * sine + less * less) * over_d;
        // The cosine at the lamp is p cos + s sin. It is the derivative of p sin - s cos, and changes its sign once at most.
        float p = -dot(n.axis, across) * over_d, s = dot(n.axis, q.direction), most = f_sqrt(p * p + s * s);
        bool lit0 = p * cos0 + s * sin0 > 0.0f, lit1 = p * cos1 + s * sin1 > 0.0f;
        float from = lit0 ? p * sin0 - s * cos0 : -most, until = lit1 ? p * sin1 - s * cos1 : most;
        facing = lit0 || lit1 ? f_max(until - from, 0.0f) * over_d : 0.0f;
        // The phase function in the middle of the angle.
        float middle = sin0 + sin1, width = cos0 + cos1;
        middle *= rough_inverse_sqrt(f_max(middle * middle + width * width, 1e-30f));
        float phase = rough_inverse_sqrt(1.0f + q.g * q.g + 2.0f * q.g * middle);
        phase = phase * phase * phase;
        facing *= phase;
        even *= phase;
        float closest = f_clamp(0.0f, begin, end);
        near2 = across2 + closest * closest;
        if (n.cos_edge > 0.0f) {  // spots only
            // The axis comes closest to a point inside, or else to one of the ends.
            p = -dot(n.axis, across);
            float cosine = f_max((p + s * begin) * rough_inverse_sqrt(f_max(across2 + begin * begin, 1e-30f)),
                                 (p + s * end) * rough_inverse_sqrt(f_max(across2 + end * end, 1e-30f)));
            if (p > 0.0f && s * across2 > begin * p && s * across2 < end * p) cosine = f_sqrt(p * p / across2 + s * s);
            if (most_facing(cosine, n.cos_normals, radius2, near2) <= n.cos_edge) return 0.0f;
        }
    } else {
        near2 = dot(to, to);
        float over = rough_inverse_sqrt(f_max(near2, 1e-30f)), cosine = -dot(n.axis, to) * over;
        if (n.cos_edge > 0.0f && most_facing(cosine, n.cos_normals, radius2, near2) <= n.cos_edge) return 0.0f;
        // Half the angle under which the box is seen, as its sine.
        float size = f_min(radius2 * rough_inverse_sqrt(radius2) * over, 1.0f);
        even = rough_inverse(f_max(near2, radius2));
        if (q.kind == kLightOnSurface) {
            // Of the box, some part may be above the horizon where its middle is not.
            float above = dot(q.direction, to) * over, seen = f_clamp(above + size, 0.0f, 1.0f);
            if (q.gloss > 0.0f) {
                // The density of microfacets that mirror the middle of the box, blurred by the size of that. The half
                // vector turns half as far as the light.
                Vec3 h = to * over + q.view;
                float along = dot(q.direction, h), along2 = f_max(along * along, 1e-6f);
                float across2 = f_max(dot(h, h) - along2, 0.0f), width2 = q.width2 + 0.25f * size * size;
                float share = width2 * along2 * rough_inverse(width2 * along2 + across2);
                float highlight = above + size > 0.0f ? share * share * kInvPi * rough_inverse(width2) : 0.0f;
                seen = f_lerp(seen, highlight, q.gloss);
            }
            even *= seen;
        }
        facing = even * f_max(cosine, 0.0f);
        return n.power * f_lerp(facing, 0.25f * even, f_max(0.5f - 0.5f * n.cos_normals, size));
    }
    float spread = f_max(0.5f - 0.5f * n.cos_normals, f_min(f_sqrt(radius2 / f_max(near2, radius2)), 1.0f));
    return n.power * f_lerp(facing, 0.25f * even, spread);
}

// Chance of the first of two nodes side by side. Both sampling and its density go by this and nothing else.
SORA_HD float first_light_share(LightNode first, LightNode second, LightQuery q) {
    float a = light_importance(first, q), b = light_importance(second, q);
    if (!(a + b > 0.0f) || is_inf_bits(a + b)) {
        a = first.power;
        b = second.power;
    }
    float share = a / (a + b);
    if (!(share >= 0.0f)) share = 0.5f;  // no power at all
    return f_clamp(share, kLeastLightShare, 1.0f - kLeastLightShare);
}

struct LightPick {
    u32 light;
    float pdf;  // above zero
    float u;    // as good as new
};
template <class Nodes>
SORA_HD LightPick sample_light_tree(Nodes nodes, LightQuery q, float u) {
    LightPick pick;
    pick.pdf = 1.0f;
    u32 child = nodes.node(0u).child;
    while ((child & kLightLeaf) == 0u) {
        LightNode first = nodes.node(child), second = nodes.node(child + 1u);
        float share = first_light_share(first, second, q);
        if (u < share) {
            u = u / share;
            pick.pdf *= share;
            child = first.child;
        } else {
            u = (u - share) / (1.0f - share);
            pick.pdf *= 1.0f - share;
            child = second.child;
        }
        u = f_clamp(u, 0.0f, 0.99999994f);
    }
    pick.light = child & ~kLightLeaf;
    pick.u = u;
    return pick;
}

// The `pdf` with which sample_light_tree() chooses a lamp, down to the last bit. `trail` is that of the lamp: one bit for
// every level from the root on, lowest first, set for the second of two nodes.
template <class Nodes>
SORA_HD float light_tree_pdf(Nodes nodes, LightQuery q, u32 trail) {
    float pdf = 1.0f;
    u32 child = nodes.node(0u).child;
    while ((child & kLightLeaf) == 0u) {
        LightNode first = nodes.node(child), second = nodes.node(child + 1u);
        float share = first_light_share(first, second, q);
        bool other = (trail & 1u) != 0u;
        pdf *= other ? 1.0f - share : share;
        child = other ? second.child : first.child;
        trail >>= 1u;
    }
    return pdf;
}

}  // namespace sora

#endif
