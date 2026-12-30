// What a surface may be beyond the BRDF of brdf.h and the smooth glass of surface.h: normal maps, a clear coat, sheen,
// stretched highlights, light below the surface, rough glass, and panes that let shadow rays through. Definition:
// docs/RENDERING_CONTRACT.md sections 3.4 to 3.8. Only scenes that use any of it come here, see kFeature*.
#ifndef SORA_SHARED_LAYERS_H
#define SORA_SHARED_LAYERS_H

#include "sora/shared/surface.h"

namespace sora {

// --- Tangents and normal maps ----------------------------------------------------------------

// Directions in which u and v grow on a triangle. Not normalised.
struct Tangents {
    Vec3 u, v;
    bool valid;  // not where the texture coordinates span no area
};

// From two edges of the triangle and the differences of the texture coordinates along them.
SORA_HD Tangents surface_tangents(Vec3 edge1, Vec3 edge2, Vec2 uv1, Vec2 uv2) {
    float det = uv1.x * uv2.y - uv2.x * uv1.y;
    float scale = (f_abs(uv1.x) + f_abs(uv1.y)) * (f_abs(uv2.x) + f_abs(uv2.y));
    float sign = det < 0.0f ? -1.0f : 1.0f;
    Tangents t;
    t.u = (edge1 * uv2.y - edge2 * uv1.y) * sign;
    t.v = (edge2 * uv1.x - edge1 * uv2.x) * sign;
    t.valid = f_abs(det) > 1e-6f * scale && dot(t.u, t.u) > 0.0f && dot(t.v, t.v) > 0.0f;
    return t;
}

// Orthonormal frame around `n` with s along u, and t on the side of v. Mirrored images make it left-handed.
SORA_HD Frame surface_frame(Vec3 n, Tangents t) {
    if (!t.valid) return make_frame(n);
    Vec3 s = t.u - n * dot(n, t.u);
    float size2 = dot(s, s);
    if (!(size2 > 1e-8f * dot(t.u, t.u))) return make_frame(n);
    Frame f;
    f.n = n;
    f.s = s / f_sqrt(size2);
    f.t = cross(n, f.s);
    if (dot(f.t, t.v) < 0.0f) f.t = -f.t;
    return f;
}

// The normal closest to `n` whose mirror direction of `wo` stays above the surface. Without this, bumps seen at a
// grazing angle would reflect into the surface and turn black.
SORA_HD Vec3 safe_normal(Vec3 ng, Vec3 n, Vec3 wo) {
    float cosine = dot(n, wo);
    if (cosine <= 0.0f) {
        n = normalize(n + wo * (0.01f - cosine));
        cosine = dot(n, wo);
    }
    float cos_o = dot(ng, wo), height = 2.0f * cosine * dot(n, ng) - cos_o, least = f_min(0.9f * cos_o, 0.01f);
    if (height >= least) return n;
    // Half way between `wo` and the mirror direction raised by `lift`. The latter may be nearly opposite to `wo`, so the
    // two are added in a form in which they do not cancel out.
    float lift = least - height, stretch = lift * (2.0f * height + lift);
    float excess = stretch / (f_sqrt(1.0f + stretch) + 1.0f);
    Vec3 safe = normalize(n * (2.0f * cosine) + ng * lift + wo * excess);
    return dot(safe, wo) > 0.0f && dot(safe, ng) > 0.0f ? safe : ng;  // rounding, at the most grazing angles
}

// Shading normal under a normal map. All normals are on the side of `wo`; `value` is the texel. Where there are no
// tangents, the normal stays as it is.
SORA_HD Vec3 mapped_normal(Vec3 ng, Vec3 ns, Vec3 wo, Tangents t, Vec3 value, float strength) {
    if (!t.valid) return ns;
    Frame f = surface_frame(ns, t);
    float x = (2.0f * value.x - 1.0f) * strength, y = (2.0f * value.y - 1.0f) * strength;
    float z = f_max(2.0f * value.z - 1.0f, 1e-3f);
    return safe_normal(ng, normalize(f.s * x + f.t * y + f.n * z), wo);
}

// --- Anisotropic GGX -------------------------------------------------------------------------

struct Widths {
    float x, y;
};
SORA_HD Widths ggx_widths(Material m) {
    float aspect = f_sqrt(1.0f - 0.9f * m.anisotropy), a = m.roughness * m.roughness;
    Widths w;
    w.x = f_max(a / aspect, 0.002f);
    w.y = f_max(a * aspect, 0.002f);
    return w;
}
SORA_HD float ggx_d(Vec3 h, Widths a) {
    if (h.z <= 0.0f) return 0.0f;
    float x = h.x / a.x, y = h.y / a.y, d = x * x + y * y + h.z * h.z;
    return kInvPi / (a.x * a.y * d * d);
}
SORA_HD float ggx_lambda(Vec3 w, Widths a) {
    float x = a.x * w.x, y = a.y * w.y;
    return 0.5f * (f_sqrt(1.0f + (x * x + y * y) / (w.z * w.z)) - 1.0f);
}
// As sample_ggx_vndf(Vec3, float, Sample2) in brdf.h.
SORA_HD Vec3 sample_ggx_vndf(Vec3 wo, Widths a, Sample2 u) {
    Vec3 vh = normalize(vec3(a.x * wo.x, a.y * wo.y, wo.z));
    // The hemisphere of the stretched space is that of width one.
    Vec3 nh = sample_ggx_vndf(vh, 1.0f, u);
    return normalize(vec3(a.x * nh.x, a.y * nh.y, f_max(1e-6f, nh.z)));
}

// Directional albedo of the GGX lobe without its Fresnel term, for the width `a`: a fit to numerical integrals, raised
// a little so that it is never too low, and too high by 2.5% at most. What is given back then never exceeds what was
// lost.
SORA_HD float ggx_albedo(float cosine, float a) {
    float t = cosine / (cosine + a);
    float c0 = 0.050863f + a * (-0.18171f + a * (0.29142f - a * 0.14005f));
    float c1 = -0.52195f + a * (1.8103f + a * (1.3609f + a * 0.34837f));
    float c2 = 3.1785f + a * (-4.2783f + a * (-0.18906f - a * 3.0549f));
    float c3 = -2.848f + a * (1.5396f + a * (11.495f - a * 2.5323f));
    float lost = (1.0f - t) * (c0 + t * (c1 + t * (c2 + t * c3)));
    return f_clamp(1.0f - lost + 0.007f, 0.05f, 1.0f);
}
// Factor on the specular lobe that stands for light scattered more than once between microfacets (Turquin 2019,
// "Practical multiple scattering compensation for microfacet models").
SORA_HD Vec3 multiscatter_gain(Material m, float cos_o, Widths a) {
    if (m.multiscatter <= 0.0f) return vec3(1.0f);
    float r = (m.ior - 1.0f) / (m.ior + 1.0f);
    Vec3 f0 = lerp(vec3(m.specular * r * r), m.base_color, m.metallic);
    float e = ggx_albedo(cos_o, f_min(a.x, a.y));
    return vec3(1.0f) + f0 * (m.multiscatter * (1.0f - e) / e);
}

// --- Opaque layers ---------------------------------------------------------------------------

// Unlike BrdfEval, with the cosine, and for directions on either side of the surface.
struct ScatterEval {
    Vec3 value;
    float pdf;
    float filter_pdf;  // see BrdfSample
};

SORA_HD float coat_fresnel(Material m, float cosine) {
    return m.clearcoat * (0.04f + 0.96f * schlick_weight(cosine));
}
// The rim of cloth: with the lobe 10 / pi rim(cos_o) rim(cos_i), exactly rim(cos_o) of the light is reflected.
SORA_HD float sheen_rim(float cosine) {
    float x = f_clamp(1.0f - cosine, 0.0f, 1.0f);
    return x * x * x;
}
// Diffuse light that has spread below a thick surface: flatter than Lambert, with the same albedo in every direction.
SORA_HD float softened(float cos_i) { return 0.6f * (3.0f - 2.0f * cos_i); }

SORA_HD bool lets_light_through(Material m) { return m.thin != 0u && m.subsurface > 0.0f; }

// Chances of the lobes, from their approximate albedos. None that carries light gets less than a tenth before they are
// made to add up to one.
struct LobeChances {
    float coat, specular, diffuse, back;
};
SORA_HD LobeChances lobe_chances(Material m, float cos_o) {
    float under_coat = 1.0f - coat_fresnel(m, cos_o), rim = m.sheen * sheen_rim(cos_o);
    float base = under_coat * (1.0f - rim);
    float below = base * (1.0f - m.metallic) * (1.0f - fresnel_dielectric(m, cos_o));
    float inside = below * m.subsurface * luminance(m.subsurface_color);
    bool sheet = lets_light_through(m);
    LobeChances p;
    p.coat = 1.0f - under_coat;
    p.specular = base * luminance(fresnel_specular(m, cos_o));
    p.diffuse = below * (1.0f - m.subsurface) * luminance(m.base_color) + (sheet ? 0.0f : inside) + under_coat * rim;
    p.back = sheet ? inside : 0.0f;
    float least = 0.1f * (p.coat + p.specular + p.diffuse + p.back);
    if (p.coat > 0.0f) p.coat = f_max(p.coat, least);
    if (p.specular > 0.0f) p.specular = f_max(p.specular, least);
    if (p.diffuse > 0.0f) p.diffuse = f_max(p.diffuse, least);
    if (p.back > 0.0f) p.back = f_max(p.back, least);
    float sum = p.coat + p.specular + p.diffuse + p.back;
    float scale = sum > 0.0f ? 1.0f / sum : 0.0f;
    p.coat *= scale;
    p.specular *= scale;
    p.diffuse *= scale;
    p.back *= scale;
    return p;
}

SORA_HD ScatterEval eval_layers(Material m, Vec3 wo, Vec3 wi) {
    ScatterEval e;
    e.value = vec3(0.0f);
    e.pdf = e.filter_pdf = 0.0f;
    if (wo.z <= 0.0f || wi.z == 0.0f) return e;
    LobeChances p = lobe_chances(m, wo.z);
    float cos_i = f_abs(wi.z);
    float under_coat = (1.0f - coat_fresnel(m, wo.z)) * (1.0f - coat_fresnel(m, cos_i));
    float rim_o = sheen_rim(wo.z), rim_i = sheen_rim(cos_i);
    float base = under_coat * (1.0f - m.sheen * rim_o) * (1.0f - m.sheen * rim_i);
    float diffuse = base * (1.0f - m.metallic) * (1.0f - fresnel_dielectric(m, wo.z)) *
                    (1.0f - fresnel_dielectric(m, cos_i)) * cos_i * kInvPi;
    if (wi.z < 0.0f) {
        if (p.back <= 0.0f) return e;
        e.value = m.subsurface_color * (m.subsurface * diffuse);
        e.pdf = e.filter_pdf = p.back * cos_i * kInvPi;
        return e;
    }
    if (p.diffuse > 0.0f) {
        Vec3 albedo = m.base_color * (1.0f - m.subsurface);
        if (!lets_light_through(m)) albedo = albedo + m.subsurface_color * (m.subsurface * softened(cos_i));
        e.value = albedo * diffuse + vec3(under_coat * m.sheen * 10.0f * rim_o * rim_i * cos_i * kInvPi);
        e.pdf = e.filter_pdf = p.diffuse * cos_i * kInvPi;
    }
    Vec3 h = normalize(wo + wi);
    float cos_h = dot(wo, h);
    if (p.specular > 0.0f) {
        Widths a = ggx_widths(m);
        float density = ggx_d(h, a), d = density / (4.0f * wo.z), lambda_o = ggx_lambda(wo, a);
        e.value = e.value + fresnel_specular(m, cos_h) * multiscatter_gain(m, wo.z, a) *
                                (base * d / (1.0f + lambda_o + ggx_lambda(wi, a)));
        e.pdf += p.specular * ggx_reflection_pdf(wo, f_min(a.x, a.y), density, lambda_o);
        e.filter_pdf += p.specular * d / (1.0f + lambda_o);
    }
    if (p.coat > 0.0f) {
        float a = ggx_alpha(m.clearcoat_roughness);
        float density = ggx_d(h, a), d = density / (4.0f * wo.z), lambda_o = ggx_lambda(wo, a);
        e.value = e.value + vec3(coat_fresnel(m, cos_h) * d / (1.0f + lambda_o + ggx_lambda(wi, a)));
        e.pdf += p.coat * ggx_reflection_pdf(wo, a, density, lambda_o);
        e.filter_pdf += p.coat * d / (1.0f + lambda_o);
    }
    return e;
}

// Microfacets may send light to the wrong side of the surface. Another lobe may well go there, but such a sample is not
// one of its own, so it does not count.
SORA_HD Vec3 only_above(Vec3 wi) { return wi.z > 0.0f ? wi : vec3(0.0f); }

// A direction with the density of eval_layers(), or zero for none.
SORA_HD Vec3 sample_layers(Material m, Vec3 wo, float u_lobe, Sample2 u) {
    LobeChances p = lobe_chances(m, wo.z);
    if (u_lobe < p.diffuse + p.back) {
        Vec3 wi = sample_cosine_hemisphere(u);
        return u_lobe < p.back ? vec3(wi.x, wi.y, -wi.z) : wi;
    }
    Widths a = ggx_widths(m);
    if (!(p.specular > 0.0f && u_lobe < p.diffuse + p.back + p.specular))
        a.x = a.y = ggx_alpha(p.coat > 0.0f ? m.clearcoat_roughness : m.roughness);
    return only_above(sample_ggx_reflection(wo, a.x, a.y, u));
}

// --- Rough glass -----------------------------------------------------------------------------

// Glass with nearly the index of what is around it bends nothing, whatever its surface looks like, and counts as smooth.
SORA_HD bool rough_glass(Material m) {
    return m.transmission > 0.0f && m.transmission_roughness > 0.0f && f_abs(m.ior - 1.0f) > 0.01f;
}

// GGX microfacets of smooth glass (Walter et al. 2007). `eta` as in fresnel_refraction(). Radiance inside is divided by
// ior^2, as in smooth glass, so refraction has no factor for that.
SORA_HD ScatterEval eval_rough_glass(Material m, Vec3 wo, Vec3 wi, float eta) {
    ScatterEval e;
    e.value = vec3(0.0f);
    e.pdf = e.filter_pdf = 0.0f;
    if (wo.z <= 0.0f || wi.z == 0.0f) return e;
    bool reflected = wi.z > 0.0f;
    Vec3 h = reflected ? wo + wi : wo * eta + wi;
    float size2 = dot(h, h);
    if (!(size2 > 0.0f)) return e;
    h = h * ((h.z < 0.0f ? -1.0f : 1.0f) / f_sqrt(size2));
    float cos_o = f_min(dot(wo, h), 1.0f), cos_i = dot(wi, h);
    if (cos_o <= 0.0f || (reflected ? cos_i <= 0.0f : cos_i >= 0.0f)) return e;
    float a = ggx_alpha(m.transmission_roughness);
    float lambda_o = ggx_lambda(wo, a), lambda_i = ggx_lambda(wi, a);
    float visible = ggx_d(h, a) / ((1.0f + lambda_o) * wo.z);  // density of h is this times cos_o
    float reflectance = fresnel_refraction(cos_o, eta).reflectance;
    if (reflected) {
        e.pdf = reflectance * visible * 0.25f;
        e.value = vec3(e.pdf * (1.0f + lambda_o) / (1.0f + lambda_o + lambda_i));
    } else {
        float j = eta * cos_o + cos_i;
        e.pdf = (1.0f - reflectance) * visible * cos_o * -cos_i / (j * j);
        e.value = m.base_color * (e.pdf / (1.0f + lambda_i));
    }
    e.filter_pdf = e.pdf;
    return e;
}

// A direction with the density of eval_rough_glass(), or zero for none.
SORA_HD Vec3 sample_rough_glass(Material m, Vec3 wo, float eta, float u_lobe, Sample2 u) {
    GlassSample s = sample_glass(sample_ggx_vndf(wo, ggx_alpha(m.transmission_roughness), u), wo, eta, u_lobe);
    return (s.wi.z < 0.0f) == s.refracted ? s.wi : vec3(0.0f);
}

// --- All of a surface but its smooth glass ---------------------------------------------------

SORA_HD bool crosses(Material m) { return lets_light_through(m) || rough_glass(m); }

SORA_HD ScatterEval eval_surface(Material m, Vec3 wo, Vec3 wi, float eta) {
    ScatterEval e = eval_layers(m, wo, wi);
    float opaque = 1.0f - m.transmission;
    e.value = e.value * opaque;
    e.pdf *= opaque;
    e.filter_pdf *= opaque;
    if (rough_glass(m)) {
        ScatterEval g = eval_rough_glass(m, wo, wi, eta);
        e.value = e.value + g.value * m.transmission;
        e.pdf += g.pdf * m.transmission;
        e.filter_pdf += g.filter_pdf * m.transmission;
    }
    return e;
}

// `u_lobe` below `transmission` stands for glass, which has to be rough then. The weight is that of a path that drew
// `u_lobe` from [0, 1).
SORA_HD BrdfSample sample_surface(Material m, Vec3 wo, float eta, float u_lobe, Sample2 u) {
    BrdfSample s;
    s.wi = vec3(0.0f, 0.0f, 1.0f);
    s.weight = vec3(0.0f);
    s.pdf = s.filter_pdf = 0.0f;
    if (wo.z <= 0.0f) return s;
    s.wi = u_lobe < m.transmission
               ? sample_rough_glass(m, wo, eta, u_lobe / m.transmission, u)
               : sample_layers(m, wo, (u_lobe - m.transmission) / (1.0f - m.transmission), u);
    ScatterEval e = eval_surface(m, wo, s.wi, eta);
    if (!(e.pdf > 0.0f)) return s;
    s.pdf = e.pdf;
    s.filter_pdf = e.filter_pdf;
    // Where the smooth glass has been chosen instead, the caller deals with it, so only the rest is weighed here.
    s.weight = e.value / e.pdf;
    return s;
}

// --- Panes -----------------------------------------------------------------------------------

// Smooth glass with parallel faces: light leaves it in the direction in which it came. Shadow rays go straight through,
// which leaves out the small step to the side that refraction makes within the glass.
SORA_HD bool is_pane(Material m) {
    return m.thin != 0u && m.transmission > 0.0f && m.normal_tex == kNoTexture && !rough_glass(m);
}

// A shadow ray on its way through panes.
SORA_CONSTANT u32 kMaxPaneFaces = 32u;
struct PaneCrossing {
    Vec3 transmittance;
    float entered;  // distance at which it went into the glass, negative outside
};
SORA_HD PaneCrossing begin_crossing() {
    PaneCrossing c;
    c.transmittance = vec3(1.0f);
    c.entered = -1.0f;
    return c;
}
// `cosine` is that of the ray outside, on both faces. Anything but going in at the front and out at the back is dark.
SORA_HD PaneCrossing cross_face(PaneCrossing c, Material m, float distance, float cosine, bool front) {
    Refraction r = fresnel_refraction(f_min(cosine, 1.0f), 1.0f / m.ior);
    if (!is_pane(m) || front != (c.entered < 0.0f) || r.cos_t <= 0.0f) {
        c.transmittance = vec3(0.0f);
        return c;
    }
    c.transmittance = c.transmittance * m.base_color * (m.transmission * (1.0f - r.reflectance));
    if (front) {
        c.entered = distance;
    } else {
        c.transmittance = c.transmittance * absorb(m.absorption, (distance - c.entered) * cosine / r.cos_t);
        c.entered = -1.0f;
    }
    return c;
}
SORA_HD Vec3 end_crossing(PaneCrossing c) { return c.entered < 0.0f ? c.transmittance : vec3(0.0f); }

// Lamps seen through panes are found by light samples as well as by scattered rays, whose weights need the density with
// which the ray left the last surface that scattered it, and its length since then. The latter is negative if light
// samples could not have taken the same way: from the camera, from inside glass, or after a mirror that they do not go by.
SORA_CONSTANT float kNoStraightWay = -1.0f;

}  // namespace sora

#endif
