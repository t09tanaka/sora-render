// The layers of layers.h as the fast mode needs them: split into a diffuse and a reflected part, which are filtered apart
// from each other, with everything that depends only on `wo` evaluated once. These are the counterparts of BrdfPoint,
// ShadingPoint and TargetPoint, by overloads of the same functions, so that the same kernels work with either. Left out
// are anisotropy and what thin sheets let through. Definition: docs/RENDERING_CONTRACT.md section 8.
#ifndef SORA_SHARED_LAYERED_POINT_H
#define SORA_SHARED_LAYERED_POINT_H

#include "sora/shared/restir.h"

namespace sora {

// Share of the diffuse light that travels below the surface and comes back on the same side.
SORA_HD float light_below(Material m) { return m.thin != 0u ? 0.0f : m.subsurface; }

// Colour of all diffuse light. The two parts of it depend on the direction of the light in different ways, so where their
// colours differ, this is right on average over all directions only.
SORA_HD Vec3 layered_diffuse_color(Material m) {
    float below = light_below(m);
    return m.base_color * (1.0f - below) + m.subsurface_color * below;
}
// Part of the light that passes the coat and the sheen on its way in or out.
SORA_HD float under_layers(Material m, float cosine) {
    return (1.0f - coat_fresnel(m, cosine)) * (1.0f - m.sheen * sheen_rim(cosine));
}
SORA_HD Vec3 layered_gain(Material m, float cos_o) {
    Widths a;
    a.x = a.y = ggx_alpha(m.roughness);
    return multiscatter_gain(m, cos_o, a);
}

// As diffuse_transmission() and specular_albedo() in brdf.h.
SORA_HD float layered_diffuse_transmission(Material m, float cos_o) {
    return f_max(under_layers(m, cos_o) * (1.0f - m.metallic) * (1.0f - fresnel_dielectric(m, cos_o)), 1e-3f);
}
struct ReflectedParts {
    Vec3 base;
    float coat, sheen;
};
SORA_HD ReflectedParts reflected_parts(Material m, float cos_o) {
    Material film = m;
    film.base_color = vec3(0.0f);
    film.roughness = m.clearcoat_roughness;
    film.metallic = 0.0f;
    film.specular = 1.0f;
    film.ior = 1.5f;
    ReflectedParts p;
    p.base = specular_albedo(m, cos_o) * layered_gain(m, cos_o) * under_layers(m, cos_o);
    p.coat = m.clearcoat > 0.0f ? m.clearcoat * specular_albedo(film, cos_o).x : 0.0f;
    p.sheen = (1.0f - coat_fresnel(m, cos_o)) * m.sheen * sheen_rim(cos_o);
    return p;
}
SORA_HD Vec3 layered_specular_albedo(Material m, float cos_o) {
    ReflectedParts p = reflected_parts(m, cos_o);
    Vec3 e = p.base + vec3(p.coat + p.sheen);
    return vec3(f_max(e.x, 1e-3f), f_max(e.y, 1e-3f), f_max(e.z, 1e-3f));
}
// The roughness by which the filter treats all that is reflected. A sharp coat shows most, so it decides as soon as it
// takes a fair part of it; sheen is as soft as a reflection can be.
SORA_HD float layered_roughness(Material m, float cos_o) {
    ReflectedParts p = reflected_parts(m, cos_o);
    float base = luminance(p.base), soft = p.sheen / f_max(base + p.sheen, 1e-6f);
    float roughness = f_lerp(m.roughness, 1.0f, soft);
    float coat = f_clamp(p.coat / f_max(0.3f * (base + p.sheen + p.coat), 1e-6f), 0.0f, 1.0f);
    return f_lerp(roughness, f_min(roughness, m.clearcoat_roughness), coat);
}
SORA_HD bool has_layer(Material m) { return m.clearcoat > 0.0f || m.sheen > 0.0f; }

struct LayeredBrdf {
    Vec3 wo;
    float alpha, lambda_o;            // of the specular lobe of the base
    float coat_alpha, coat_lambda_o;  // and of that of the coat
    float diffuse;                    // as in BrdfPoint, below the layers
    float below;                      // part of the diffuse light that comes from below the surface
    float sheen;                      // 10 / pi rim(cos_o) under the coat
    Vec3 base;                        // factor on the specular lobe of the base
    float p_spec;                     // chance of either specular lobe
    float p_coat;                     // and that it is the one of the coat
    float reflected;                  // albedo of both, roughly
};

SORA_HD float chance_of_reflection(float reflected, float diffuse, float least) {
    if (reflected <= 0.0f) return 0.0f;
    if (diffuse <= 0.0f) return 1.0f;
    return f_clamp(reflected / (reflected + diffuse), least, 0.9f);
}

SORA_HD LayeredBrdf layered_brdf(Material m, Vec3 wo, float least_specular) {
    LayeredBrdf b;
    b.wo = wo;
    b.alpha = ggx_alpha(m.roughness);
    b.coat_alpha = ggx_alpha(m.clearcoat_roughness);
    b.lambda_o = wo.z > 0.0f ? ggx_lambda(wo, b.alpha) : 0.0f;
    b.coat_lambda_o = wo.z > 0.0f ? ggx_lambda(wo, b.coat_alpha) : 0.0f;
    float under_coat = 1.0f - coat_fresnel(m, wo.z), rim = m.sheen * sheen_rim(wo.z);
    float under = under_coat * (1.0f - rim);
    float transmitted = under * (1.0f - m.metallic) * (1.0f - fresnel_dielectric(m, wo.z));
    Vec3 color = layered_diffuse_color(m);
    float level = luminance(color);
    b.diffuse = transmitted * kInvPi;
    b.below = level > 0.0f ? f_min(light_below(m) * luminance(m.subsurface_color) / level, 1.0f) : 0.0f;
    b.sheen = 10.0f * kInvPi * under_coat * rim;
    b.base = layered_gain(m, wo.z) * under;
    float base = luminance(fresnel_specular(m, wo.z) * b.base), coat = 1.0f - under_coat;
    b.reflected = base + coat;
    b.p_spec = chance_of_reflection(b.reflected, transmitted * level + under_coat * rim, least_specular);
    b.p_coat = coat <= 0.0f ? 0.0f : base <= 0.0f ? 1.0f : f_clamp(coat / b.reflected, 0.1f, 0.9f);
    return b;
}
// What is left for a path that has got its diffuse light already.
SORA_HD LayeredBrdf without_diffuse(LayeredBrdf b) {
    b.diffuse = 0.0f;
    b.p_spec = chance_of_reflection(b.reflected, 0.1f * kPi * b.sheen, 0.1f);
    return b;
}

SORA_HD Vec3 sample_direction(LayeredBrdf b, float u_lobe, Sample2 u) {
    if (u_lobe >= b.p_spec) return sample_cosine_hemisphere(u);
    Vec3 h = sample_ggx_vndf(b.wo, u_lobe < b.p_spec * b.p_coat ? b.coat_alpha : b.alpha, u);
    return normalize(h * (2.0f * dot(b.wo, h)) - b.wo);
}

// contribution = layered_diffuse_color() * diffuse + specular. Sheen is part of the latter, as it has a colour of its own.
SORA_HD BrdfTerms eval_brdf_terms(Material m, LayeredBrdf b, Vec3 wi) {
    BrdfTerms r;
    r.diffuse = 0.0f;
    r.specular = vec3(0.0f);
    r.pdf = 0.0f;
    if (b.wo.z <= 0.0f || wi.z <= 0.0f) return r;
    float under_coat = 1.0f - coat_fresnel(m, wi.z), rim = sheen_rim(wi.z), under = under_coat * (1.0f - m.sheen * rim);
    r.diffuse = b.diffuse * under * (1.0f - fresnel_dielectric(m, wi.z)) * f_lerp(1.0f, softened(wi.z), b.below);
    r.specular = vec3(b.sheen * under_coat * rim);
    r.pdf = (1.0f - b.p_spec) * wi.z * kInvPi;
    if (b.p_spec <= 0.0f) return r;
    Vec3 h = normalize(b.wo + wi);
    float cos_h = dot(b.wo, h), facing = 4.0f * b.wo.z;
    if (b.p_coat < 1.0f) {
        float d = ggx_d(h, b.alpha) / facing;
        r.specular = r.specular + fresnel_specular(m, cos_h) * b.base *
                                      (under * d / ((1.0f + b.lambda_o + ggx_lambda(wi, b.alpha)) * wi.z));
        r.pdf += b.p_spec * (1.0f - b.p_coat) * d / (1.0f + b.lambda_o);
    }
    if (b.p_coat > 0.0f) {
        float d = ggx_d(h, b.coat_alpha) / facing;
        r.specular = r.specular + vec3(coat_fresnel(m, cos_h) * d /
                                       ((1.0f + b.coat_lambda_o + ggx_lambda(wi, b.coat_alpha)) * wi.z));
        r.pdf += b.p_spec * b.p_coat * d / (1.0f + b.coat_lambda_o);
    }
    return r;
}

SORA_HD float thinned_pdf(LayeredBrdf b, float pdf, float cos_i, float survival) {
    return pdf - (1.0f - survival) * (1.0f - b.p_spec) * cos_i * kInvPi;
}

struct LayeredPoint {
    Vec3 origin;
    Vec3 normal;
    Frame basis;
    Material material;
    LayeredBrdf brdf;
};
SORA_HD LayeredPoint layered_point(Vec3 position, Vec3 ng, Vec3 ns, Vec3 wo, Material material) {
    LayeredPoint x;
    x.origin = offset_origin(position, ng);
    x.normal = ng;
    x.basis = make_frame(ns);
    x.material = material;
    x.brdf = layered_brdf(material, to_local(x.basis, wo), kLeastReflected);
    return x;
}
SORA_HD Vec3 diffuse_tint(LayeredPoint x) { return layered_diffuse_color(x.material); }

// See target_point() and light_target() in restir.h.
struct LayeredTarget {
    Vec3 origin, normal, shading_normal, to_eye;
    float diffuse, below, sheen, specular, coat;
    float cos_eye, alpha, coat_alpha, p_spec, p_coat;
};
SORA_HD LayeredTarget target_point(LayeredPoint x) {
    LayeredTarget p;
    p.origin = x.origin;
    p.normal = x.normal;
    p.shading_normal = x.basis.n;
    p.to_eye = to_world(x.basis, x.brdf.wo);
    p.diffuse = luminance(diffuse_tint(x)) * x.brdf.diffuse;
    p.below = x.brdf.below;
    p.sheen = x.brdf.sheen;
    p.specular = luminance(fresnel_specular(x.material, x.brdf.wo.z) * x.brdf.base);
    p.coat = coat_fresnel(x.material, x.brdf.wo.z);
    p.cos_eye = f_max(x.brdf.wo.z, 1e-3f);
    p.alpha = x.brdf.alpha;
    p.coat_alpha = x.brdf.coat_alpha;
    p.p_spec = x.brdf.p_spec;
    p.p_coat = x.brdf.p_coat;
    return p;
}
SORA_HD float light_target(LayeredTarget x, LightTriangle l, float b1, float b2, float candidates) {
    Vec3 to_light = l.v0 + l.edge1 * b1 + l.edge2 * b2 - x.origin;
    float distance2 = dot(to_light, to_light), scale = 1.0f / f_sqrt(distance2);
    float facing = -dot(l.area_normal, to_light) * scale, cosine = dot(x.shading_normal, to_light) * scale;
    if (!(facing > 0.0f && cosine > 0.0f && dot(x.normal, to_light) > 0.0f)) return 0.0f;
    Vec3 h = x.to_eye + to_light * scale;
    float up = x.cos_eye + cosine, cos2 = up * up / dot(h, h), both = 2.0f * cosine * x.cos_eye;
    float a2 = x.alpha * x.alpha, narrow = cos2 * (a2 - 1.0f) + 1.0f;
    float d = a2 * kInvPi / f_max(narrow * narrow, 1e-12f);
    float c2 = x.coat_alpha * x.coat_alpha, coat_narrow = cos2 * (c2 - 1.0f) + 1.0f;
    float coat_d = c2 * kInvPi / f_max(coat_narrow * coat_narrow, 1e-12f);
    float value = x.diffuse * f_lerp(1.0f, softened(cosine), x.below) + x.sheen * sheen_rim(cosine) +
                  x.specular * d * 0.5f / f_lerp(both, up, x.alpha) + x.coat * coat_d * 0.5f / f_lerp(both, up, x.coat_alpha);
    float brdf_pdf = (1.0f - x.p_spec) * cosine * kInvPi +
                     x.p_spec * f_lerp(d, coat_d, x.p_coat) / (4.0f * x.cos_eye);
    float light_pdf = candidates * l.pick_pdf * distance2 / facing, ratio = brdf_pdf / light_pdf;
    return value * luminance(l.emission) * cosine * facing / (distance2 * (1.0f + ratio * ratio));
}

}  // namespace sora

#endif
