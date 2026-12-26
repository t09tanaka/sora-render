// Three-component vector with the same 12-byte layout in every target language.
#ifndef SORA_SHARED_VEC_H
#define SORA_SHARED_VEC_H

#include "sora/shared/platform.h"

namespace sora {

struct Vec3 {
    float x, y, z;
};
static_assert(sizeof(Vec3) == 12, "Vec3 must be tightly packed on every target");

// Texture coordinates.
struct Vec2 {
    float x, y;
};
static_assert(sizeof(Vec2) == 8, "Vec2 must be tightly packed on every target");

SORA_HD Vec2 vec2(float x, float y) {
    Vec2 v;
    v.x = x;
    v.y = y;
    return v;
}
SORA_HD Vec2 operator+(Vec2 a, Vec2 b) { return vec2(a.x + b.x, a.y + b.y); }
SORA_HD Vec2 operator*(Vec2 a, float s) { return vec2(a.x * s, a.y * s); }

SORA_HD Vec3 vec3(float x, float y, float z) {
    Vec3 v;
    v.x = x;
    v.y = y;
    v.z = z;
    return v;
}
SORA_HD Vec3 vec3(float s) { return vec3(s, s, s); }

SORA_HD Vec3 operator+(Vec3 a, Vec3 b) { return vec3(a.x + b.x, a.y + b.y, a.z + b.z); }
SORA_HD Vec3 operator-(Vec3 a, Vec3 b) { return vec3(a.x - b.x, a.y - b.y, a.z - b.z); }
SORA_HD Vec3 operator*(Vec3 a, Vec3 b) { return vec3(a.x * b.x, a.y * b.y, a.z * b.z); }
SORA_HD Vec3 operator*(Vec3 a, float s) { return vec3(a.x * s, a.y * s, a.z * s); }
SORA_HD Vec3 operator*(float s, Vec3 a) { return a * s; }
SORA_HD Vec3 operator/(Vec3 a, float s) { return a * (1.0f / s); }
SORA_HD Vec3 operator-(Vec3 a) { return vec3(-a.x, -a.y, -a.z); }

// Element-wise float comparison: -0 equals 0, NaN equals nothing.
SORA_HD bool operator==(Vec3 a, Vec3 b) { return a.x == b.x && a.y == b.y && a.z == b.z; }

SORA_HD float dot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
SORA_HD Vec3 cross(Vec3 a, Vec3 b) {
    return vec3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
SORA_HD float length(Vec3 a) { return f_sqrt(dot(a, a)); }
SORA_HD Vec3 normalize(Vec3 a) { return a / length(a); }
SORA_HD Vec3 lerp(Vec3 a, Vec3 b, float t) { return a + (b - a) * t; }
SORA_HD float max_component(Vec3 a) { return f_max(a.x, f_max(a.y, a.z)); }
SORA_HD float luminance(Vec3 c) { return 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z; }
SORA_HD bool is_black(Vec3 c) { return c.x <= 0.0f && c.y <= 0.0f && c.z <= 0.0f; }

// Affine transform stored as its four columns: three basis vectors and a translation.
struct Affine {
    Vec3 c0, c1, c2, t;
};
static_assert(sizeof(Affine) == 48, "Affine must match a packed 4x3 matrix");

SORA_HD bool operator==(Affine a, Affine b) { return a.c0 == b.c0 && a.c1 == b.c1 && a.c2 == b.c2 && a.t == b.t; }

SORA_HD Affine lerp(Affine a, Affine b, float t) {
    Affine r;
    r.c0 = lerp(a.c0, b.c0, t);
    r.c1 = lerp(a.c1, b.c1, t);
    r.c2 = lerp(a.c2, b.c2, t);
    r.t = lerp(a.t, b.t, t);
    return r;
}
SORA_HD Vec3 transform_vector(Affine m, Vec3 v) { return m.c0 * v.x + m.c1 * v.y + m.c2 * v.z; }
SORA_HD Vec3 transform_point(Affine m, Vec3 p) { return transform_vector(m, p) + m.t; }
// Cofactor matrix, i.e. the inverse transpose up to scale. The result is not normalised.
SORA_HD Vec3 transform_normal(Affine m, Vec3 n) {
    return cross(m.c1, m.c2) * n.x + cross(m.c2, m.c0) * n.y + cross(m.c0, m.c1) * n.z;
}

// Orthonormal basis around a unit normal (Duff et al. 2017, "Building an Orthonormal Basis,
// Revisited").
struct Frame {
    Vec3 s, t, n;
};
SORA_HD Frame make_frame(Vec3 n) {
    float sign = n.z >= 0.0f ? 1.0f : -1.0f;
    float a = -1.0f / (sign + n.z);
    float b = n.x * n.y * a;
    Frame f;
    f.s = vec3(1.0f + sign * n.x * n.x * a, sign * b, -sign * n.x);
    f.t = vec3(b, sign + n.y * n.y * a, -n.y);
    f.n = n;
    return f;
}
SORA_HD Vec3 to_local(Frame f, Vec3 v) { return vec3(dot(v, f.s), dot(v, f.t), dot(v, f.n)); }
SORA_HD Vec3 to_world(Frame f, Vec3 v) { return f.s * v.x + f.t * v.y + f.n * v.z; }

// Moves a ray origin off the surface it starts on.
SORA_HD float max_magnitude(Vec3 p) { return f_max(f_abs(p.x), f_max(f_abs(p.y), f_abs(p.z))); }
SORA_HD float ray_offset(float magnitude) { return 1e-4f * f_max(1.0f, magnitude); }
SORA_HD Vec3 offset_origin(Vec3 p, Vec3 ng) { return p + ng * ray_offset(max_magnitude(p)); }

}  // namespace sora

#endif
