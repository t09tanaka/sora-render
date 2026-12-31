// Compile-only check that the shared headers are valid CUDA device code. Needs no CUDA toolkit.
#ifndef __CUDA__
#error "compile this file with -x cuda"
#endif
#include "sora/shared/adaptive.h"
#include "sora/shared/temporal.h"
#include "sora/shared/coverage.h"
#include "sora/shared/film.h"
#include "sora/shared/filter.h"
#include "sora/shared/light_tree.h"
#include "sora/shared/lights.h"
#include "sora/shared/manifold.h"
#include "sora/shared/layered_point.h"
#include "sora/shared/restir.h"
#include "sora/shared/shutter.h"
#include "sora/shared/texture.h"
#include "sora/shared/tonemap.h"

__attribute__((device)) float use_shared_headers(sora::Material m, sora::Vec3 wo, sora::u32 i) {
    const sora::Sample2 u = sora::sample_2d(sora::kSamplerSobol, 1u, i, i, 0u);
    const sora::BrdfSample s = sora::sample_brdf(m, wo, u.x, u);
    const sora::Vec3 c = sora::tonemap_agx(s.weight * sora::roulette_survival(s.weight, 4u), 1.0f);
    return sora::luminance(c) * sora::mis_power(s.pdf, u.y);
}

__attribute__((device)) float use_cinema_headers(sora::Material m, sora::Fog fog, sora::Vec3 wo, sora::u32 i) {
    const sora::Vec3 n = sora::vec3(0.0f, 0.0f, 1.0f);
    const sora::GlassSample g = sora::sample_glass(n, n, wo, 1.0f / m.ior, 0.5f);
    const sora::BilinearTap t = sora::bilinear_tap(sora::equirect_uv(g.wi), 4u, 2u, true);
    const sora::DistanceSample s = sora::sample_equiangular(wo, g.wi, 1.0f, n, t.fx);
    const float hole = sora::hole_random(1u, i, i, sora::fog_segment(i, 0u), i, i) - sora::coverage(m, t.fy);
    return sora::fog_transmittance(fog, wo, g.wi, s.distance) * sora::phase_hg(fog.anisotropy_g, g.wi.z) * hole *
           sora::absorb(m.absorption, s.distance).x;
}

__attribute__((device)) sora::Vec3 use_shutter(sora::CameraBasis c, sora::Lens l, sora::CameraMotion m, float t) {
    return sora::camera_at(c, m, t).forward * sora::lens_at(l, m, t).focus_distance;
}

__attribute__((device)) float use_layers(sora::Material m, sora::Vec3 wo, sora::Vec2 uv, sora::u32 i) {
    const sora::Sample2 u = sora::sample_2d(sora::kSamplerSobol, 1u, i, i, 0u);
    const sora::Vec3 n = sora::vec3(0.0f, 0.0f, 1.0f);
    const sora::Tangents t = sora::surface_tangents(wo, n, uv, uv * 2.0f);
    const sora::Frame f = sora::surface_frame(sora::mapped_normal(n, n, wo, t, wo, m.normal_strength), t);
    const sora::BrdfSample s = sora::sample_surface(m, sora::to_local(f, wo), 1.0f / m.ior, u.x, u);
    const sora::PaneCrossing c = sora::cross_face(sora::begin_crossing(), m, 1.0f, u.y, sora::crosses(m));
    return s.pdf + sora::luminance(s.weight * sora::end_crossing(c));
}

__attribute__((device)) float use_layers(sora::LayeredPoint x, sora::LightTriangle light, sora::Sample2 u) {
    const sora::Vec3 wi = sora::sample_direction(sora::without_diffuse(x.brdf), u.x, u);
    return sora::light_contribution(x, light, u.x, u.y, 32.0f).target + sora::eval_brdf_terms(x.material, x.brdf, wi).pdf +
           sora::light_target(sora::target_point(x), light, u.x, u.y, 32.0f) + sora::layered_roughness(x.material, wi.z);
}

__attribute__((device)) float use_fast_headers(sora::ShadingPoint x, sora::LightTriangle light, sora::u32 i) {
    const sora::Sample2 u = sora::sample_2d_chain(1u, i, i, sora::regular_sample(i, 0u), 1u, 0u);
    const sora::LightContribution c = sora::light_contribution(x, light, u.x, u.y, 32.0f);
    const float target = sora::light_target(sora::target_point(x), light, u.x, u.y, 32.0f);
    const sora::Selection s = sora::select(sora::begin_selection(u.x), target);
    const sora::Vec3 n = sora::unpack_normal(sora::pack_normal(x.normal));
    const sora::Vec3 d = sora::film_grain(c.specular + n, 0.1f, 1u, i, i, 1080u);
    const float area = sora::crossing_area(sora::cross_row(u.x, 0.0f, u.y, 1.0f));
    return sora::contribution_weight(s.sum, target) * sora::chain_distance2(d, area);
}

__attribute__((device)) float use_lights(sora::SkyLights sky, sora::EmissionProfile p, sora::Vec3 n, sora::u32 i) {
    const sora::LightChoice c = sora::choose_light(sky, sora::sample_2d(sora::kSamplerSobol, 1u, i, i, 0u));
    const sora::Vec3 d = sora::sample_sun(sky, c.u);
    const sora::u32 texel = sora::texel_at(sora::texel_uv(i, i, c.u.x, c.u.y, 4u, 2u), 4u, 2u);
    const float pdf = sora::in_sun(sky, d) ? sora::sun_pdf(sky) : sora::map_pdf((float)texel, d);
    return pdf * sora::emission_shape(p, n, d, d) * sora::table_slot(c.share, 4u).fraction;
}

__attribute__((device)) float use_mirrors(sora::MirrorTriangle t, sora::MirrorNode n, sora::MirrorQuery q, sora::Sample2 u) {
    const sora::Sample2 slope = sora::sample_mirror_slope(u);
    if (!sora::may_reflect(n, q, t.shape.n0, slope.x) || !sora::faces_light(t.shape, q, t.shape.n0)) return 0.0f;
    const sora::MirrorPatch patch = sora::mirror_patch(t.shape, slope.x, slope.y);
    const sora::MirrorSolution s = sora::settle_mirror(patch, q, sora::next_mirror(patch, q, 1u));
    const sora::Vec3 density = sora::mirror_density(t.shape, s.b1, s.b2, q.from, q.light, t.width);
    return sora::mis_with_mirrors(0.5f, sora::mirror_density_at(density, 0.0f)) * sora::mirror_weight(u.x, 1.0f, 1.0f, u.y);
}

struct OneLight {
    sora::LightNode lamp;
    __attribute__((device)) sora::LightNode node(sora::u32) const { return lamp; }
};
__attribute__((device)) float use_light_tree(sora::LightNode n, sora::Vec3 p, sora::Vec3 d, float u) {
    const sora::LightPick pick = sora::sample_light_tree(OneLight{n}, sora::light_along_segment(p, d, 1.0f, 0.5f), u);
    return pick.pdf * sora::light_tree_pdf(OneLight{n}, sora::light_query(sora::light_vertex(p, d, d, sora::Material{}, false)), pick.light) +
           sora::light_importance(n, sora::light_at_point(p));
}

__attribute__((device)) sora::u32 use_adaptive(sora::Vec3 c, sora::u32 n) {
    const sora::RingSums r = sora::add_neighbour({0.0f, 0.0f}, sora::shown_sample(c, 1.0f));
    return sora::adaptive_samples(sora::ring_variance(r, n, 4u), 0.02f, 4u, 16u);
}

__attribute__((device)) sora::Vec3 use_temporal(sora::SeenSurface s, sora::GatheredGuides g, sora::Vec3 now, float x) {
    const sora::FilmPoint at = sora::film_position(sora::CameraBasis{}, sora::LensOptics{}, s.position, 8.0f, 8.0f);
    const sora::FilmCell cell = sora::film_cell(at.x);
    const sora::RegionLight r = sora::add_pixel(sora::no_region(), 0, 0, x, now.x);
    const float samples = sora::samples_after_change(r, 4.0f, x) * sora::same_guides(g.aov, g.aov) *
                          sora::catmull_rom(cell.past, 1) * sora::glossy_memory(x);
    return sora::shows_surface(s, s.position, s.surface, x) ? sora::clamp_to_region(sora::add_light(sora::no_range(), now, x), now, x) * samples : now;
}

struct OneTexel {
    sora::u32 width, height, levels;
    __attribute__((device)) sora::Texel texel(sora::u32, sora::u32, sora::u32) const { return {sora::vec3(1.0f), 1.0f}; }
    __attribute__((device)) float spread(sora::u32, sora::u32, sora::u32) const { return 0.0f; }
};
struct OneImage {
    __attribute__((device)) OneTexel image(sora::u32) const { return {1u, 1u, 1u}; }
};
__attribute__((device)) sora::Material use_textures(sora::Material m, sora::TriangleMap t, sora::Vec3 d, float width) {
    const sora::TextureFootprint f = sora::cone_footprint(t, d, width, true, -1.0f);
    m = sora::textured(OneImage{}, m, t.uv1, f, true);
    return sora::with_spread(m, sora::sample_normals(OneTexel{1u, 1u, 1u}, t.uv1, f).spread);
}
