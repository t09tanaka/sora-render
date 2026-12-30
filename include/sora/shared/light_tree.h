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
    Vec3 middle;   // of a sphere around the lamps for as long as the shutter is open
    float radius;  // above zero
    Vec3 axis;
    float power;        // share of all light; for a single lamp its LightItem::pick_pdf
    float cos_normals;  // all normals are within this angle of the axis; -1 if they may point anywhere
    float cos_edge;     // no lamp shines farther away from its normal than this angle
    u32 child;          // the first of two nodes side by side, or kLightLeaf and the index of the only lamp
};
static_assert(sizeof(LightNode) == 44, "LightNode layout");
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

// A small lamp in the middle of a node as a query sees it, all but the way that it faces.
struct LightView {
    Vec3 from;    // of length one, from the lamp to the query; for a segment to the closest point of its line
    float sin0, cos0, sin1, cos1;  // of the angles at the lamp from there to both ends of a segment
    float even;   // light of a lamp that shines the same to all sides, but for `scale`
    float scale;  // all that does not depend on the lamp
    float size;   // of the node, as the sine of half the angle under which it is seen
};

SORA_HD LightView view_light(LightNode n, LightQuery q) {
    LightView v;
    Vec3 to = n.middle - q.origin;
    float radius2 = n.radius * n.radius, near2;
    if (q.kind == kLightAlongSegment) {
        // Over the segment, the inverse squared distance adds up to an angle over a distance (Kulla & Fajardo 2012).
        float along = dot(to, q.direction), begin = -along, end = q.t_max - along;
        Vec3 across = to - q.direction * along;
        float across2 = dot(across, across), d2 = across2 + 0.1f * radius2, over_d = rough_inverse_sqrt(d2), d = d2 * over_d;
        float to_begin = rough_inverse_sqrt(d2 + begin * begin), to_end = rough_inverse_sqrt(d2 + end * end);
        v.sin0 = begin * to_begin;
        v.cos0 = d * to_begin;
        v.sin1 = end * to_end;
        v.cos1 = d * to_end;
        v.from = across * -over_d;
        // The chord in place of the angle, which costs less.
        float sine = v.sin1 * v.cos0 - v.cos1 * v.sin0, less = 1.0f - v.cos0 * v.cos1 - v.sin0 * v.sin1;
        v.even = rough_sqrt(sine * sine + less * less);
        // The phase function in the middle of the angle.
        float middle = v.sin0 + v.sin1, width = v.cos0 + v.cos1;
        middle *= rough_inverse_sqrt(f_max(middle * middle + width * width, 1e-30f));
        float phase = rough_inverse_sqrt(1.0f + q.g * q.g + 2.0f * q.g * middle);
        v.scale = over_d * (phase * phase * phase);
        float closest = f_clamp(0.0f, begin, end);
        near2 = across2 + closest * closest;
        v.size = f_min(n.radius * rough_inverse_sqrt(f_max(near2, radius2)), 1.0f);
        if (n.cos_edge > 0.0f) {  // spots only
            // The axis comes closest to a point inside, or else to one of the ends.
            float p = -dot(n.axis, across), s = dot(n.axis, q.direction);
            float cosine = f_max((p + s * begin) * rough_inverse_sqrt(f_max(across2 + begin * begin, 1e-30f)),
                                 (p + s * end) * rough_inverse_sqrt(f_max(across2 + end * end, 1e-30f)));
            if (p > 0.0f && s * across2 > begin * p && s * across2 < end * p) cosine = f_sqrt(p * p / across2 + s * s);
            if (most_facing(cosine, n.cos_normals, radius2, near2) <= n.cos_edge) v.scale = 0.0f;
        }
        return v;
    }
    near2 = dot(to, to);
    float over = rough_inverse_sqrt(f_max(near2, 1e-30f));
    v.sin0 = v.cos0 = v.sin1 = v.cos1 = 0.0f;
    v.from = to * -over;
    v.even = 1.0f;
    v.size = f_min(n.radius * over, 1.0f);
    v.scale = rough_inverse(f_max(near2, radius2));
    if (n.cos_edge > 0.0f && most_facing(dot(n.axis, v.from), n.cos_normals, radius2, near2) <= n.cos_edge) v.scale = 0.0f;
    if (q.kind == kLightOnSurface) {
        // Of the node, some part may be above the horizon where its middle is not.
        float above = -dot(q.direction, v.from), seen = f_clamp(above + v.size, 0.0f, 1.0f);
        if (q.gloss > 0.0f) {
            // The density of microfacets that mirror the middle of the node, blurred by the size of that. The half
            // vector turns half as far as the light.
            Vec3 h = q.view - v.from;
            float along = dot(q.direction, h), along2 = f_max(along * along, 1e-6f);
            float across2 = f_max(dot(h, h) - along2, 0.0f), width2 = q.width2 + 0.25f * v.size * v.size;
            float share = width2 * along2 * rough_inverse(width2 * along2 + across2);
            float highlight = above + v.size > 0.0f ? share * share * kInvPi * rough_inverse(width2) : 0.0f;
            seen = f_lerp(seen, highlight, q.gloss);
        }
        v.scale *= seen;
    }
    return v;
}

// Light of the lamps of a node by the way that they face, but for the scale of the view.
SORA_HD float facing_light(LightNode n, LightQuery q, LightView v) {
    float p = dot(n.axis, v.from), facing;
    if (q.kind == kLightAlongSegment) {
        // With the cosine at a lamp there is a closed form as well. That cosine is p cos + s sin, the derivative of
        // p sin - s cos, and changes its sign once at most.
        float s = dot(n.axis, q.direction), most = rough_sqrt(p * p + s * s);
        bool lit0 = p * v.cos0 + s * v.sin0 > 0.0f, lit1 = p * v.cos1 + s * v.sin1 > 0.0f;
        float from = lit0 ? p * v.sin0 - s * v.cos0 : -most, until = lit1 ? p * v.sin1 - s * v.cos1 : most;
        facing = lit0 || lit1 ? f_max(until - from, 0.0f) : 0.0f;
    } else {
        facing = f_max(p, 0.0f);
    }
    return n.power * f_lerp(facing, 0.25f * v.even, f_max(0.5f - 0.5f * n.cos_normals, v.size));
}

// How much light the lamps of a node may bring, up to a factor that is the same for all nodes. That is the light of a
// small lamp in the middle of the node: one that faces along the axis, as far as all of them do and the node is far away,
// and for the rest one that shines the same to all sides. Nothing here has to be exact, and rounding may differ between
// targets, as the density goes by the same numbers as the choice.
SORA_HD float light_importance(LightNode n, LightQuery q) {
    LightView v = view_light(n, q);
    return facing_light(n, q, v) * v.scale;
}

// A node that is seen under a smaller angle than this, as the sine of half of it, is far away: all of its lamps look the
// same but for the way that they face, so one view does for everything below. Most levels of a tree are inside of single
// lamps with many triangles, and most of the work of a level is that view.
SORA_CONSTANT float kFarLight = 0.2f;

// Whether a node is that far away. `v` is the view of the node.
SORA_HD bool is_far_light(LightNode n, LightQuery q, LightView v) {
    float limit = kFarLight;
    if (q.kind == kLightOnSurface && q.gloss > 0.0f) limit *= f_min(4.0f * rough_sqrt(q.width2), 1.0f);
    // Nodes that hold nothing but spots are asked one by one whether any of those shines this way at all. Below one with
    // other lamps as well, spots count by the way that they face, like the rest.
    return v.size < limit && !(n.cos_edge > 0.0f);
}

// Chance of the first of two nodes side by side that bring this much light. Both sampling and its density go by this and
// nothing else.
SORA_HD float first_light_share(LightNode first, LightNode second, float a, float b) {
    if (!(a + b > 0.0f) || is_inf_bits(a + b)) {
        a = first.power;
        b = second.power;
    }
    float share = a * rough_inverse(a + b);
    if (!(share >= 0.0f)) share = 0.5f;  // no power at all
    return f_clamp(share, kLeastLightShare, 1.0f - kLeastLightShare);
}

// The way down the tree: how far it has come, by which chances, and the number that goes on choosing.
struct LightWalk {
    u32 child;
    float pdf, u;
};
SORA_HD LightWalk walk_on(LightWalk w, LightNode first, LightNode second, float share) {
    bool other = !(w.u < share);
    float chance = other ? 1.0f - share : share;
    w.u = f_clamp((other ? w.u - share : w.u) * rough_inverse(chance), 0.0f, 0.99999994f);
    w.pdf *= chance;
    w.child = other ? second.child : first.child;
    return w;
}
// The same where the way is known, see light_tree_pdf().
SORA_HD LightWalk walk_along(LightWalk w, LightNode first, LightNode second, float share, bool other) {
    w.pdf *= other ? 1.0f - share : share;
    w.child = other ? second.child : first.child;
    return w;
}

struct LightPick {
    u32 light;
    float pdf;  // above zero
    float u;    // as good as new
};
// The second loop is for what is below a node that is far away: most levels are there, and have much less to do.
template <class Nodes>
SORA_HD LightPick sample_light_tree(Nodes nodes, LightQuery q, float u) {
    LightWalk w;
    w.child = nodes.node(0u).child;
    w.pdf = 1.0f;
    w.u = u;
    LightView view;
    bool far = false;
    while (!far && (w.child & kLightLeaf) == 0u) {
        LightNode first = nodes.node(w.child), second = nodes.node(w.child + 1u);
        LightView one = view_light(first, q), two = view_light(second, q);
        float share = first_light_share(first, second, facing_light(first, q, one) * one.scale, facing_light(second, q, two) * two.scale);
        bool other = !(w.u < share);
        w = walk_on(w, first, second, share);
        far = other ? is_far_light(second, q, two) : is_far_light(first, q, one);
        if (far) view = other ? two : one;
    }
    while ((w.child & kLightLeaf) == 0u) {
        LightNode first = nodes.node(w.child), second = nodes.node(w.child + 1u);
        w = walk_on(w, first, second, first_light_share(first, second, facing_light(first, q, view), facing_light(second, q, view)));
    }
    LightPick pick;
    pick.light = w.child & ~kLightLeaf;
    pick.pdf = w.pdf;
    pick.u = w.u;
    return pick;
}

// The `pdf` with which sample_light_tree() chooses a lamp, down to the last bit. `trail` is that of the lamp: one bit for
// every level from the root on, lowest first, set for the second of two nodes.
template <class Nodes>
SORA_HD float light_tree_pdf(Nodes nodes, LightQuery q, u32 trail) {
    LightWalk w;
    w.child = nodes.node(0u).child;
    w.pdf = 1.0f;
    w.u = 0.0f;
    LightView view;
    bool far = false;
    while (!far && (w.child & kLightLeaf) == 0u) {
        LightNode first = nodes.node(w.child), second = nodes.node(w.child + 1u);
        LightView one = view_light(first, q), two = view_light(second, q);
        float share = first_light_share(first, second, facing_light(first, q, one) * one.scale, facing_light(second, q, two) * two.scale);
        bool other = (trail & 1u) != 0u;
        w = walk_along(w, first, second, share, other);
        far = other ? is_far_light(second, q, two) : is_far_light(first, q, one);
        if (far) view = other ? two : one;
        trail >>= 1u;
    }
    while ((w.child & kLightLeaf) == 0u) {
        LightNode first = nodes.node(w.child), second = nodes.node(w.child + 1u);
        w = walk_along(w, first, second, first_light_share(first, second, facing_light(first, q, view), facing_light(second, q, view)),
                       (trail & 1u) != 0u);
        trail >>= 1u;
    }
    return w.pdf;
}

}  // namespace sora

#endif
