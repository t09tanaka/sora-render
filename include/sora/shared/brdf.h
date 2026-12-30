// Opaque PBR surface: Lambert diffuse under a GGX specular lobe. Definition and conventions:
// docs/RENDERING_CONTRACT.md section 3. Directions are local, with the shading normal at +z.
// What textures, holes and glass add to it: surface.h; coats, fibres and light below the surface: layers.h.
#ifndef SORA_SHARED_BRDF_H
#define SORA_SHARED_BRDF_H

#include "sora/shared/sampling.h"

namespace sora {

SORA_CONSTANT u32 kNoTexture = 0xffffffffu;

// The defaults are neutral: an opaque, untextured surface without any of the layers in layers.h.
struct Material {
    Vec3 base_color;
    float roughness;
    Vec3 emission;
    float metallic;
    float specular;
    float ior;
    float transmission;      // share of the surface that is smooth glass
    float opacity = 1.0f;    // share of the surface that is there at all, times the alpha of base_color_tex
    Vec3 absorption;         // inside of glass, per unit of length
    float alpha_cutoff;      // above zero: whatever is less opaque than this is a hole, the rest is solid
    u32 base_color_tex = kNoTexture;  // each multiplies its value: RGB,
    u32 roughness_tex = kNoTexture;   // green channel,
    u32 metallic_tex = kNoTexture;    // blue channel, both as in the combined images of glTF,
    u32 emission_tex = kNoTexture;    // RGB
    u32 normal_tex = kNoTexture;      // directions in tangent space, from [0, 1] to [-1, 1]
    float normal_strength = 1.0f;     // scales the slope of normal_tex
    float clearcoat;                  // share of the surface under a clear film with an index of 1.5
    float clearcoat_roughness = 0.05f;
    float subsurface;                 // share of the diffuse light that travels below the surface
    Vec3 subsurface_color = vec3(1.0f);  // and the albedo of that
    float sheen;                      // soft white rim of cloth and fur
    float anisotropy;                 // stretches highlights along +u, across fibres that run along v
    float multiscatter;               // share of the light lost between microfacets that is given back
    float transmission_roughness;     // of glass; zero is smooth
    u32 thin;                         // one for sheets: leaves let light through, panes do not block lamps
};
static_assert(sizeof(Material) == 132, "Material layout");
SORA_HD bool operator==(Material a, Material b) {
    return a.base_color == b.base_color && a.roughness == b.roughness && a.emission == b.emission &&
           a.metallic == b.metallic && a.specular == b.specular && a.ior == b.ior &&
           a.transmission == b.transmission && a.opacity == b.opacity && a.absorption == b.absorption &&
           a.alpha_cutoff == b.alpha_cutoff && a.base_color_tex == b.base_color_tex &&
           a.roughness_tex == b.roughness_tex && a.metallic_tex == b.metallic_tex &&
           a.emission_tex == b.emission_tex && a.normal_tex == b.normal_tex &&
           a.normal_strength == b.normal_strength && a.clearcoat == b.clearcoat &&
           a.clearcoat_roughness == b.clearcoat_roughness && a.subsurface == b.subsurface &&
           a.subsurface_color == b.subsurface_color && a.sheen == b.sheen && a.anisotropy == b.anisotropy &&
           a.multiscatter == b.multiscatter && a.transmission_roughness == b.transmission_roughness && a.thin == b.thin;
}

struct BrdfEval {
    Vec3 f;            // BRDF value, without the cosine
    float pdf;         // solid-angle density of sample_brdf() for this direction
    float filter_pdf;  // see BrdfSample
};

struct BrdfSample {
    Vec3 wi;
    Vec3 weight;  // f * cos / pdf
    float pdf;    // zero when the sample is invalid
    // The density that texture filters take for the width of the lobe, see bounce_spread(). It belongs to the image that
    // is estimated, not to the estimator: that of drawing visible normals from all of them, sample_ggx_vndf(), whatever
    // draws wi. A sampler that takes another density for `pdf` leaves this one as it is, or textures would be blurred
    // differently.
    float filter_pdf;
};

SORA_HD float ggx_alpha(float roughness) { return f_max(roughness * roughness, 0.002f); }

SORA_HD float schlick_weight(float cosine) {
    float m = f_clamp(1.0f - cosine, 0.0f, 1.0f);
    float m2 = m * m;
    return m2 * m2 * m;
}

SORA_HD float fresnel_dielectric(Material m, float cosine) {
    float r = (m.ior - 1.0f) / (m.ior + 1.0f);
    float r0 = r * r;
    return m.specular * (r0 + (1.0f - r0) * schlick_weight(cosine));
}

SORA_HD Vec3 fresnel_specular(Material m, float cosine) {
    Vec3 conductor = m.base_color + (vec3(1.0f) - m.base_color) * schlick_weight(cosine);
    return lerp(vec3(fresnel_dielectric(m, cosine)), conductor, m.metallic);
}

// GGX normal distribution (Walter et al. 2007). (1 - z^2) comes from x and y so that it keeps
// its precision for narrow lobes.
SORA_HD float ggx_d(Vec3 h, float alpha) {
    if (h.z <= 0.0f) return 0.0f;
    float a2 = alpha * alpha;
    float d = h.x * h.x + h.y * h.y + a2 * h.z * h.z;
    return a2 * kInvPi / (d * d);
}

// Smith Lambda for GGX (Heitz 2014).
SORA_HD float ggx_lambda(Vec3 w, float alpha) {
    float c2 = w.z * w.z;
    float t2 = (w.x * w.x + w.y * w.y) / c2;
    return 0.5f * (f_sqrt(1.0f + alpha * alpha * t2) - 1.0f);
}

// Visible-normal sampling (Heitz 2018, "Sampling the GGX Distribution of Visible Normals").
SORA_HD Vec3 sample_ggx_vndf(Vec3 wo, float alpha, Sample2 u) {
    Vec3 vh = normalize(vec3(alpha * wo.x, alpha * wo.y, wo.z));
    float len2 = vh.x * vh.x + vh.y * vh.y;
    Vec3 t1 = len2 > 0.0f ? vec3(-vh.y, vh.x, 0.0f) / f_sqrt(len2) : vec3(1.0f, 0.0f, 0.0f);
    Vec3 t2 = cross(vh, t1);
    float r = f_sqrt(u.x);
    float phi = 2.0f * kPi * u.y;
    float p1 = r * f_cos(phi);
    float p2 = r * f_sin(phi);
    float s = 0.5f * (1.0f + vh.z);
    p2 = (1.0f - s) * f_sqrt(f_max(0.0f, 1.0f - p1 * p1)) + s * p2;
    Vec3 nh = t1 * p1 + t2 * p2 + vh * f_sqrt(f_max(0.0f, 1.0f - p1 * p1 - p2 * p2));
    return normalize(vec3(alpha * nh.x, alpha * nh.y, f_max(1e-6f, nh.z)));
}

// The same for a mirror direction, from a smaller part of the sphere: normals that would send light below the surface are
// left out as far as a spherical cap can tell (Eto & Tokuyoshi 2023, "Bounded VNDF Sampling for Smith-GGX Reflections").
// The cap begins at the height -k vh.z, where vh is `wo` in the stretched space; without the bound k would be one.
SORA_HD float ggx_bound(Vec3 wo, float alpha) {
    float a = f_min(alpha, 1.0f), s = 1.0f + f_sqrt(wo.x * wo.x + wo.y * wo.y), a2 = a * a, s2 = s * s;
    return (1.0f - a2) * s2 / (s2 + a2 * wo.z * wo.z);
}
// `alpha_x` and `alpha_y` may differ; the bound goes by the smaller one.
SORA_HD Vec3 sample_ggx_reflection(Vec3 wo, float alpha_x, float alpha_y, Sample2 u) {
    Vec3 vh = normalize(vec3(alpha_x * wo.x, alpha_y * wo.y, wo.z));
    float b = ggx_bound(wo, f_min(alpha_x, alpha_y)) * vh.z;
    float phi = 2.0f * kPi * u.y;
    // The distance from the pole of the cap, 1 - z, keeps its precision close to it.
    float down = u.x * (1.0f + b), r = f_sqrt(f_clamp(down * (2.0f - down), 0.0f, 1.0f));
    Vec3 h = vec3(r * f_cos(phi), r * f_sin(phi), 1.0f - down) + vh;
    h = normalize(vec3(alpha_x * h.x, alpha_y * h.y, f_max(h.z, 1e-6f)));
    return normalize(h * (2.0f * dot(wo, h)) - wo);
}
// Its density where that of the half vector is `d`. `lambda` is that of `wo`, see ggx_lambda(), and `alpha` the smaller
// width. With k = 1 this is d / (4 wo.z (1 + lambda)), the density by way of sample_ggx_vndf().
SORA_HD float ggx_reflection_pdf(Vec3 wo, float alpha, float d, float lambda) {
    return d / (2.0f * wo.z * (ggx_bound(wo, alpha) + 1.0f + 2.0f * lambda));
}

// Probability of choosing the specular lobe, from the two lobes' approximate albedos, but at least `least`.
SORA_CONSTANT float kLeastSpecular = 0.1f;
SORA_HD float specular_probability(Material m, float cos_o, float least) {
    float spec = luminance(fresnel_specular(m, cos_o));
    float diff = (1.0f - m.metallic) * luminance(m.base_color) *
                 (1.0f - fresnel_dielectric(m, cos_o));
    if (spec <= 0.0f) return 0.0f;
    if (diff <= 0.0f) return 1.0f;
    return f_clamp(spec / (spec + diff), least, 0.9f);
}
SORA_HD float specular_probability(Material m, float cos_o) { return specular_probability(m, cos_o, kLeastSpecular); }

SORA_HD BrdfEval eval_brdf(Material m, Vec3 wo, Vec3 wi) {
    BrdfEval r;
    r.f = vec3(0.0f);
    r.pdf = r.filter_pdf = 0.0f;
    if (wo.z <= 0.0f || wi.z <= 0.0f) return r;

    float p_spec = specular_probability(m, wo.z);
    if (m.metallic < 1.0f) {
        float t = (1.0f - m.metallic) * (1.0f - fresnel_dielectric(m, wi.z)) *
                  (1.0f - fresnel_dielectric(m, wo.z));
        r.f = m.base_color * (kInvPi * t);
        r.pdf = r.filter_pdf = (1.0f - p_spec) * wi.z * kInvPi;
    }
    if (p_spec > 0.0f) {
        float alpha = ggx_alpha(m.roughness);
        Vec3 h = normalize(wo + wi);
        float d = ggx_d(h, alpha);
        float lambda_o = ggx_lambda(wo, alpha);
        float g2 = 1.0f / (1.0f + lambda_o + ggx_lambda(wi, alpha));
        r.f = r.f + fresnel_specular(m, dot(wo, h)) * (d * g2 / (4.0f * wo.z * wi.z));
        r.pdf += p_spec * ggx_reflection_pdf(wo, alpha, d, lambda_o);
        // D_v(h) / (4 wo.h) = G1(wo) D(h) / (4 cos_o)
        r.filter_pdf += p_spec * d / ((1.0f + lambda_o) * 4.0f * wo.z);
    }
    return r;
}

SORA_HD BrdfSample sample_brdf(Material m, Vec3 wo, float u_lobe, Sample2 u) {
    BrdfSample s;
    s.wi = vec3(0.0f, 0.0f, 1.0f);
    s.weight = vec3(0.0f);
    s.pdf = s.filter_pdf = 0.0f;
    if (wo.z <= 0.0f) return s;
    if (u_lobe < specular_probability(m, wo.z)) {
        float alpha = ggx_alpha(m.roughness);
        s.wi = sample_ggx_reflection(wo, alpha, alpha, u);
    } else {
        s.wi = sample_cosine_hemisphere(u);
    }
    if (s.wi.z <= 0.0f) return s;
    BrdfEval e = eval_brdf(m, wo, s.wi);
    if (e.pdf <= 0.0f) return s;
    s.pdf = e.pdf;
    s.filter_pdf = e.filter_pdf;
    s.weight = e.f * (s.wi.z / e.pdf);
    return s;
}

// The same BRDF split as f = base_color * diffuse + specular, with everything that depends only on
// wo evaluated once. Used where one point is lit by many candidates and where the two parts are
// filtered separately.
struct BrdfPoint {
    Vec3 wo;
    float alpha;
    float lambda_o;
    float diffuse;  // (1 - metallic) (1 - Fd(cos_o)) / pi
    float p_spec;
};

struct BrdfTerms {
    float diffuse;
    Vec3 specular;
    float pdf;  // of sample_direction(); that is BrdfEval::filter_pdf where the chances of the lobes are the same
};

SORA_HD BrdfPoint brdf_point(Material m, Vec3 wo, float least_specular) {
    BrdfPoint b;
    b.wo = wo;
    b.alpha = ggx_alpha(m.roughness);
    b.lambda_o = wo.z > 0.0f ? ggx_lambda(wo, b.alpha) : 0.0f;
    b.diffuse = (1.0f - m.metallic) * (1.0f - fresnel_dielectric(m, wo.z)) * kInvPi;
    b.p_spec = specular_probability(m, wo.z, least_specular);
    return b;
}

// Direction of a scattered ray, distributed with the density that eval_brdf_terms() returns.
SORA_HD Vec3 sample_direction(BrdfPoint b, float u_lobe, Sample2 u) {
    if (u_lobe >= b.p_spec) return sample_cosine_hemisphere(u);
    Vec3 h = sample_ggx_vndf(b.wo, b.alpha, u);
    return normalize(h * (2.0f * dot(b.wo, h)) - b.wo);
}

SORA_HD BrdfTerms eval_brdf_terms(Material m, BrdfPoint b, Vec3 wi) {
    BrdfTerms r;
    r.diffuse = 0.0f;
    r.specular = vec3(0.0f);
    r.pdf = 0.0f;
    if (b.wo.z <= 0.0f || wi.z <= 0.0f) return r;
    if (m.metallic < 1.0f) {
        r.diffuse = b.diffuse * (1.0f - fresnel_dielectric(m, wi.z));
        r.pdf = (1.0f - b.p_spec) * wi.z * kInvPi;
    }
    if (b.p_spec > 0.0f) {
        Vec3 h = normalize(b.wo + wi);
        float d = ggx_d(h, b.alpha);
        float g2 = 1.0f / (1.0f + b.lambda_o + ggx_lambda(wi, b.alpha));
        r.specular = fresnel_specular(m, dot(b.wo, h)) * (d * g2 / (4.0f * b.wo.z * wi.z));
        r.pdf += b.p_spec * d / ((1.0f + b.lambda_o) * 4.0f * b.wo.z);
    }
    return r;
}

// Density of the scattered rays that are left when only a share `survival` of those from the diffuse lobe
// is traced: `pdf` is the density of all of them in a direction with the cosine `cos_i`.
SORA_HD float thinned_pdf(BrdfPoint b, float pdf, float cos_i, float survival) {
    return pdf - (1.0f - survival) * (1.0f - b.p_spec) * cos_i * kInvPi;
}

// How much each part of the BRDF changes with the viewing direction alone. Signals are divided by
// these before they are filtered across pixels and frames and multiplied back afterwards, so that a
// turning view does not leave old brightness behind. Whatever the approximation, nothing is lost.
//
// The diffuse part is exact.
SORA_HD float diffuse_transmission(Material m, float cos_o) {
    return f_max((1.0f - m.metallic) * (1.0f - fresnel_dielectric(m, cos_o)), 1e-3f);
}
// Directional albedo of the specular lobe: an analytic fit of the split-sum integral (Karis 2014,
// "Physically Based Shading on Mobile").
SORA_HD Vec3 specular_albedo(Material m, float cos_o) {
    float r0 = (m.ior - 1.0f) / (m.ior + 1.0f);
    Vec3 f0 = lerp(vec3(m.specular * r0 * r0), m.base_color, m.metallic);
    float f90 = f_lerp(m.specular, 1.0f, m.metallic);
    float x = 1.0f - m.roughness;
    float y = 0.0425f - 0.0275f * m.roughness;
    float a004 = f_min(x * x, f_pow(2.0f, -9.28f * cos_o)) * x + y;
    float a = -1.04f * a004 + 1.04f - 0.572f * m.roughness;
    float b = 1.04f * a004 - 0.04f + 0.022f * m.roughness;
    Vec3 e = f0 * a + vec3(f90 * f_max(b, 0.0f));
    return vec3(f_max(e.x, 1e-3f), f_max(e.y, 1e-3f), f_max(e.z, 1e-3f));
}

}  // namespace sora

#endif
